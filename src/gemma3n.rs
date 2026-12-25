//! Google Gemma 3n (`gemma3n`, `E2B`/`E4B`) architecture recipe with `MatFormer` nested FFN
//! slicing, zero-copy `SparseRandom` Per-Layer Embeddings (`PLE`), `AltUp` multi-stream
//! predict/correct routing, `LAuReL` low-rank residual adapters, and Gaussian top-`k` activation
//! sparsity.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelMetadata, ModelWeights,
    QuantType, SafeTensorsFile, TensorDescriptor, TensorView,
};
use jero_kernels_rvv::{
    BaselineKernel, PreQuantizedInput, RopeType, VectorKernel, apply_rope_with_inv_freq_and_layout,
    dequantize_token_row, geglu_f32, logit_softcap_tanh_inplace, rmsnorm_unit_offset,
};

use crate::gemma4::{
    apply_scale_free_rmsnorm_heads_inplace, apply_scale_free_rmsnorm_vec,
    compute_projected_ple_inputs, parse_gguf_bool_array, parse_gguf_usize, parse_gguf_usize_array,
    parse_st_swa_pattern, parse_st_usize_allow_zero, parse_st_usize_array,
    precompute_layer_rope_inv_freq,
};
use crate::weights::{
    OUTPUT_HEAD_ALIASES, OUTPUT_NORM_ALIASES, PLE_EMBD_ALIASES, PLE_MODEL_PROJ_ALIASES,
    PLE_PROJ_NORM_ALIASES, TOKEN_EMBD_ALIASES, capability_err, decode_1d_f32_strict,
    embed_token_hidden_into, is_supported_gemma_quant, lookup_layer_tensor, lookup_tensor_aliases,
    matmul_prequant_any, matvec_any, missing_tensor_err, require_1d_f32, require_layer_1d_f32,
    require_layer_2d_matvec, tensor_bounds_err, try_lookup_layer_tensor, try_lookup_tensor_aliases,
    validate_2d_matvec_view,
};
use crate::{
    GemmaLayerConfig, HydratedCommon, PREFILL_CHUNK_TOKENS, RmsNormMode, TokenInput,
    collect_prefill_inputs, compute_layer_kv_attention_batched, find_desc_layer0,
    infer_other_2d_dim, infer_ple_row_width, load_attention_views, parse_gguf_attn_scale,
    parse_gguf_linear_rope_factor, parse_st_attn_scale, parse_st_f32, parse_st_linear_rope_factor,
    parse_st_usize, project_attention_qkv, validate_kv_capacity, validate_soft_prompt,
};

const GEMMA3N_ARCH: &str = "gemma3n";
const DEFAULT_ALTUP_COEF_CLIP: f32 = 120.0;
const DEFAULT_SPARSITY_STD_95: f32 = 1.644_853_6;

const ALTUP_PREDICT_COEF_HF: &[&str] =
    &["altup.prediction_coefs.weight", "altup.predict_coef.weight"];
const ALTUP_CORRECT_COEF_HF: &[&str] =
    &["altup.correction_coefs.weight", "altup.correct_coef.weight"];
const ALTUP_ROUTER_HF: &[&str] = &["altup.router.weight"];
const ALTUP_ROUTER_NORM_HF: &[&str] = &["altup.router_norm.weight"];
const ALTUP_CORRECT_SCALE_HF: &[&str] = &["altup.correct_output_scale.weight"];
const LAUREL_LEFT_HF: &[&str] = &["laurel.linear_left.weight", "laurel.left.weight"];
const LAUREL_RIGHT_HF: &[&str] = &["laurel.linear_right.weight", "laurel.right.weight"];
const LAUREL_WEIGHT_HF: &[&str] = &["laurel.weight", "laurel.residual_weight"];
const LAUREL_POST_NORM_HF: &[&str] = &["laurel.post_laurel_norm.weight"];
const PLE_EMBD_SUFFIXES: &[&str] = &[
    "per_layer_token_embd.weight",
    "per_layer_embed_tokens.weight",
    "embed_tokens_per_layer.weight",
];

/// Memory-access and paging classification for Gemma 3n weight tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleAccessClass {
    /// Dense matrix weights streamed sequentially across layer computations.
    SequentialDense,
    /// Large Per-Layer Embedding table accessed sparsely by token ID; suited for demand-paged
    /// `NVMe` lookup without materializing the full table in RAM.
    SparseRandom,
}

/// Byte-range descriptor for a single token row inside a quantized `PLE` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleTokenByteRange {
    /// Paging access classification (`PleAccessClass::SparseRandom` for PLE tables).
    pub access_class: PleAccessClass,
    /// Starting byte offset relative to the tensor's backing buffer (`view.offset() + row_offset`).
    pub byte_offset: usize,
    /// Exact encoded byte length of this single token row.
    pub byte_len: usize,
    /// Total encoded byte length of the full PLE table.
    pub table_byte_len: usize,
    /// Logical width of one token row in elements (`>= (layer_idx + 1) * ple_dim`).
    pub row_width: usize,
    /// Zero-based token row index within the table.
    pub token_idx: usize,
}

/// Configuration for `AltUp` (Alternating Updates) multi-stream residual routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AltUpConfig {
    /// Total number of parallel residual streams (`K >= 1`).
    pub num_inputs: usize,
    /// Active stream index updated by attention, `LAuReL`, FFN, and `PLE` (`0 <= active_idx < K`).
    pub active_idx: usize,
    /// Optional symmetric magnitude bound clamping predict/correct coefficients to `[-clip, clip]`.
    pub coef_clip: Option<f32>,
}

impl AltUpConfig {
    /// Validates that `num_inputs > 0`, `active_idx < num_inputs`, and `coef_clip` (if set) is
    /// finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.num_inputs == 0 || self.active_idx >= self.num_inputs {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "invalid AltUp config: active_idx ({}) must be < num_inputs ({})",
                    self.active_idx, self.num_inputs
                ),
            ));
        }
        if let Some(clip) = self.coef_clip
            && (!clip.is_finite() || clip <= 0.0)
        {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!("altup_coef_clip ({clip}) must be finite and > 0"),
            ));
        }
        Ok(())
    }
}

/// Zero-copy view over the active `0..active_ffn_dim` `MatFormer` slice of physical FFN matrices.
#[derive(Debug, Clone)]
pub struct MatFormerFfnSlice<'a> {
    /// Zero-copy active rows `0..active_ffn_dim` of `ffn_gate`.
    pub gate: TensorView<'a>,
    /// Zero-copy active rows `0..active_ffn_dim` of `ffn_up`.
    pub up: TensorView<'a>,
    /// Original uncopied `ffn_down` view spanning `[physical_ffn_dim, hidden_dim]` (or row-major
    /// `[hidden_dim, physical_ffn_dim]`).
    pub down: TensorView<'a>,
    /// Model hidden dimension.
    pub hidden_dim: usize,
    /// Full physical FFN width stored in the backing tensor.
    pub physical_ffn_dim: usize,
    /// Active nested `MatFormer` FFN width (`1..=physical_ffn_dim`).
    pub active_ffn_dim: usize,
}

impl<'a> MatFormerFfnSlice<'a> {
    /// Constructs a zero-copy `MatFormer` slice from GGUF-layout `[hidden_dim, physical_ffn_dim]`
    /// `gate`/`up` views and a `down` view spanning `physical_ffn_dim` columns per output row.
    ///
    /// Unused trailing rows of `gate`/`up` and trailing columns of `down` are never copied or
    /// repacked.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `active_ffn_dim == 0` or
    /// `active_ffn_dim > physical_ffn_dim`, or [`K3Error::TensorBoundsError`] if tensor shapes,
    /// bounds, or block alignment fail validation.
    pub fn from_views(
        gate: TensorView<'a>,
        up: TensorView<'a>,
        down: TensorView<'a>,
        hidden_dim: usize,
        physical_ffn_dim: usize,
        active_ffn_dim: usize,
    ) -> Result<Self, K3Error> {
        validate_matformer_dims(hidden_dim, physical_ffn_dim, active_ffn_dim)?;
        let gate = validate_2d_matvec_view(gate, GEMMA3N_ARCH, hidden_dim, physical_ffn_dim)?;
        let up = validate_2d_matvec_view(up, GEMMA3N_ARCH, hidden_dim, physical_ffn_dim)?;
        let down = validate_2d_matvec_view(down, GEMMA3N_ARCH, physical_ffn_dim, hidden_dim)?;

        if gate.shape() != [hidden_dim, physical_ffn_dim]
            || up.shape() != [hidden_dim, physical_ffn_dim]
        {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "MatFormerFfnSlice::from_views requires GGUF [hidden_dim, physical_ffn_dim] gate/up layout; got {:?} and {:?}",
                    gate.shape(),
                    up.shape()
                ),
            ));
        }

        let gate_slice = gate.slice_rows(0, active_ffn_dim)?;
        let up_slice = up.slice_rows(0, active_ffn_dim)?;
        Ok(Self {
            gate: gate_slice,
            up: up_slice,
            down,
            hidden_dim,
            physical_ffn_dim,
            active_ffn_dim,
        })
    }

    /// Returns `(byte_offset, byte_len, aligned_cols)` for the active prefix blocks of output
    /// row `row_idx` inside `self.down`, where `byte_offset` is relative to `self.down.offset()`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `row_idx >= self.hidden_dim`, row stride is not
    /// block-aligned, or byte arithmetic overflows.
    pub fn down_row_byte_range(&self, row_idx: usize) -> Result<(usize, usize, usize), K3Error> {
        down_prefix_row_range(
            &self.down,
            row_idx,
            self.hidden_dim,
            self.physical_ffn_dim,
            self.active_ffn_dim,
        )
    }
}

/// Google Gemma 3n (`gemma3n`, `E2B`/`E4B`) architecture recipe implementation.
#[derive(Debug, Clone)]
pub struct Gemma3nRecipe {
    /// Exact architecture identifier (`"gemma3n"`).
    pub architecture: &'static str,
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Physical feed-forward intermediate dimension stored in FFN tensors.
    pub ffn_dim: usize,
    /// Optional per-layer physical FFN intermediate dimensions.
    pub ffn_dim_per_layer: Vec<usize>,
    /// Optional global nested `MatFormer` active FFN width (`<= physical_ffn_dim`).
    pub matformer_ffn_dim: Option<usize>,
    /// Optional per-layer nested `MatFormer` active FFN widths (`<= layer_physical_ffn_dim`).
    pub matformer_ffn_dim_per_layer: Vec<usize>,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value attention head count (GQA/MQA).
    pub n_heads_kv: usize,
    /// Optional per-layer query attention head counts (for `MatFormer` nested heads).
    pub n_heads_q_per_layer: Vec<usize>,
    /// Optional per-layer key/value attention head counts.
    pub n_heads_kv_per_layer: Vec<usize>,
    /// Per-head attention dimension.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// Local sliding-window attention `RoPE` base frequency (`10_000.0`).
    pub rope_freq_base_local: f32,
    /// Global full-context attention `RoPE` base frequency (`1_000_000.0`).
    pub rope_freq_base_global: f32,
    /// Optional linear `RoPE` scaling factor applied on global layers.
    pub rope_scaling_factor_global: Option<f32>,
    /// Local sliding-window span in tokens (`512` on Gemma 3n `E2B`/`E4B`).
    pub sliding_window: usize,
    /// Optional per-layer `is_swa` flags (`true` = local sliding window, `false` = global).
    pub sliding_window_pattern: Vec<bool>,
    /// Number of trailing layers that reuse KV cache from the last matching non-shared layer.
    pub shared_kv_layers: usize,
    /// Number of `AltUp` parallel residual streams (`K >= 1`).
    pub altup_num_inputs: usize,
    /// Index of the active `AltUp` stream (`0 <= altup_active_idx < altup_num_inputs`).
    pub altup_active_idx: usize,
    /// Optional symmetric clamp bound for `AltUp` predict/correct coefficients.
    pub altup_coef_clip: Option<f32>,
    /// `LAuReL` low-rank adapter bottleneck rank (`0` disables the branch).
    pub laurel_rank: usize,
    /// Optional Gaussian top-`k` std multiplier `z` (`threshold = mu + z * sigma`; `None` disables).
    pub activation_sparsity_std: Option<f32>,
    /// Optional Per-Layer Embedding (`PLE`) width per layer.
    pub ple_dim: Option<usize>,
    /// Whether `RMSNorm` weights use `(1.0 + w)` unit-offset (`true` on `SafeTensors`, `false` on `GGUF`).
    pub use_unit_offset_norm: bool,
    /// Optional explicit attention score scale.
    pub attn_scale: Option<f32>,
    /// Optional final LM-head logit softcapping.
    pub final_logit_softcap: Option<f32>,
}

impl Default for Gemma3nRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma3nRecipe {
    /// Creates a minimal baseline `gemma3n` recipe suitable as a hydration base for metadata
    /// without imposing `E2B`/`E4B` layer counts or requiring optional feature tensors.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: GEMMA3N_ARCH,
            num_layers: 30,
            hidden_dim: 2048,
            ffn_dim: 8192,
            ffn_dim_per_layer: Vec::new(),
            matformer_ffn_dim: None,
            matformer_ffn_dim_per_layer: Vec::new(),
            n_heads_q: 8,
            n_heads_kv: 2,
            n_heads_q_per_layer: Vec::new(),
            n_heads_kv_per_layer: Vec::new(),
            head_dim: 256,
            vocab_size: 262_144,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 1_000_000.0,
            rope_scaling_factor_global: None,
            sliding_window: 512,
            sliding_window_pattern: Vec::new(),
            shared_kv_layers: 0,
            altup_num_inputs: 1,
            altup_active_idx: 0,
            altup_coef_clip: Some(DEFAULT_ALTUP_COEF_CLIP),
            laurel_rank: 0,
            activation_sparsity_std: None,
            ple_dim: None,
            use_unit_offset_norm: true,
            attn_scale: Some(1.0),
            final_logit_softcap: None,
        }
    }

    /// Creates a default Gemma 3n `E2B` recipe (`30` layers, `20` KV-shared, `AltUp` `K=4`,
    /// `LAuReL` rank `64`, `PLE` width `256`, 95% Gaussian activation sparsity).
    #[must_use]
    pub const fn new_e2b() -> Self {
        let mut r = Self::new();
        r.shared_kv_layers = 20;
        r.altup_num_inputs = 4;
        r.altup_active_idx = 0;
        r.altup_coef_clip = Some(DEFAULT_ALTUP_COEF_CLIP);
        r.laurel_rank = 64;
        r.activation_sparsity_std = Some(DEFAULT_SPARSITY_STD_95);
        r.ple_dim = Some(256);
        r
    }

    /// Creates a default Gemma 3n `E4B` recipe (`35` layers, `16384` FFN, `20` KV-shared,
    /// `AltUp` `K=4`, `LAuReL` rank `64`, `PLE` width `256`, 95% Gaussian activation sparsity).
    #[must_use]
    pub const fn new_e4b() -> Self {
        let mut r = Self::new_e2b();
        r.num_layers = 35;
        r.ffn_dim = 16_384;
        r
    }

    /// Hydrates a [`Gemma3nRecipe`] from parsed [`ModelMetadata`] across both `GGUF` and
    /// `SafeTensors` naming conventions.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `metadata.architecture()` is not `"gemma3n"`
    /// or `"gemma3n_text"`, or if derived hyperparameters fail validation.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        if !matches!(metadata.architecture(), "gemma3n" | "gemma3n_text") {
            return Err(capability_err(
                metadata.architecture(),
                format!(
                    "Gemma3nRecipe supports 'gemma3n', got '{}'",
                    metadata.architecture()
                ),
            ));
        }

        let mut recipe = Self::new();
        let hydrated = HydratedCommon::from_metadata(metadata);
        if hydrated.num_layers > 0 {
            recipe.num_layers = hydrated.num_layers;
        }
        if hydrated.hidden_dim > 0 {
            recipe.hidden_dim = hydrated.hidden_dim;
        }
        if hydrated.ffn_dim > 0 {
            recipe.ffn_dim = hydrated.ffn_dim;
        }
        if hydrated.n_heads_q > 0 {
            recipe.n_heads_q = hydrated.n_heads_q;
        }
        if !metadata.head_count_kv_per_layer().is_empty() {
            let per_layer = metadata.head_count_kv_per_layer().to_vec();
            if let Some(&max_kv) = per_layer.iter().max()
                && max_kv > 0
            {
                recipe.n_heads_kv = max_kv;
            }
            recipe.n_heads_kv_per_layer = per_layer;
        } else if hydrated.n_heads_kv > 0 {
            recipe.n_heads_kv = hydrated.n_heads_kv;
        }
        if hydrated.head_dim >= 2 {
            recipe.head_dim = hydrated.head_dim;
        } else if recipe.n_heads_q > 0 && recipe.hidden_dim >= recipe.n_heads_q {
            recipe.head_dim = recipe.hidden_dim / recipe.n_heads_q;
        }
        if hydrated.vocab_size > 0 {
            recipe.vocab_size = hydrated.vocab_size;
        }
        if let Some(eps) = hydrated.rms_eps {
            recipe.rms_eps = eps;
        }
        if let Some(freq) = hydrated.rope_freq_base {
            recipe.rope_freq_base_global = freq;
        }
        if let Some(sw) = hydrated.sliding_window {
            recipe.sliding_window = sw;
        }
        if let Some(cap) = hydrated.final_logit_softcap {
            recipe.final_logit_softcap = Some(cap);
        }
        if let Some(ple_gate) = find_desc_layer0(
            metadata.tensors(),
            "per_layer_inp_gate.weight",
            &["inp_gate.weight", "per_layer_input_gate.weight"],
        ) && let Some(ple_dim) = infer_other_2d_dim(ple_gate, recipe.hidden_dim)
        {
            recipe.ple_dim = Some(ple_dim);
        }
        infer_shared_kv_layers_from_tensors(metadata.tensors(), &mut recipe);
        Ok(recipe)
    }

    /// Hydrates a [`Gemma3nRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture is unsupported or if any
    /// `gemma3n.*` hyperparameter fails fail-closed validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        recipe.use_unit_offset_norm = false;
        hydrate_gemma3n_from_gguf(gguf, &mut recipe);
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Gemma3nRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture is unsupported or if any
    /// `gemma3n` hyperparameter fails fail-closed validation.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(st.metadata())?;
        recipe.use_unit_offset_norm = true;
        hydrate_gemma3n_from_safetensors(st, &mut recipe);
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Validates all `Gemma3nRecipe` structural, `MatFormer`, `AltUp`, and sparsity invariants.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on invalid layer dimensions,
    /// `matformer_ffn_dim > physical_ffn_dim`, `altup_active_idx >= altup_num_inputs`, mismatched
    /// per-layer array lengths, or non-finite/out-of-range hyperparameters.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        let cfg = self.layer_config_unchecked();
        cfg.validate()?;
        self.altup_config().validate()?;

        if let Some(z) = self.activation_sparsity_std
            && (!z.is_finite() || z < 0.0)
        {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!("activation_sparsity_std ({z}) must be finite and >= 0"),
            ));
        }
        if !self.ffn_dim_per_layer.is_empty() && self.ffn_dim_per_layer.len() != self.num_layers {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "ffn_dim_per_layer len ({}) must equal num_layers ({})",
                    self.ffn_dim_per_layer.len(),
                    self.num_layers
                ),
            ));
        }
        if !self.matformer_ffn_dim_per_layer.is_empty()
            && self.matformer_ffn_dim_per_layer.len() != self.num_layers
        {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "matformer_ffn_dim_per_layer len ({}) must equal num_layers ({})",
                    self.matformer_ffn_dim_per_layer.len(),
                    self.num_layers
                ),
            ));
        }
        if let Some(active) = self.matformer_ffn_dim
            && active == 0
        {
            return Err(capability_err(
                GEMMA3N_ARCH,
                "matformer_ffn_dim must be > 0",
            ));
        }
        for layer in 0..self.num_layers {
            let phys = self.layer_physical_ffn_dim(layer);
            let active = self.layer_matformer_ffn_dim(layer);
            validate_matformer_dims(self.hidden_dim, phys, active)?;
        }
        Ok(())
    }

    /// Returns the `AltUp` routing configuration for this recipe.
    #[must_use]
    pub const fn altup_config(&self) -> AltUpConfig {
        AltUpConfig {
            num_inputs: self.altup_num_inputs,
            active_idx: self.altup_active_idx,
            coef_clip: self.altup_coef_clip,
        }
    }

    /// Returns `true` when `layer_idx` uses global full-context attention.
    #[must_use]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        if self.sliding_window_pattern.is_empty() {
            (layer_idx + 1) % 6 == 0
        } else {
            !self.sliding_window_pattern[layer_idx % self.sliding_window_pattern.len()]
        }
    }

    /// Returns `true` when `layer_idx` uses local sliding-window attention (`SWA`).
    #[must_use]
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        !self.is_global_layer(layer_idx)
    }

    /// Returns the full physical FFN intermediate dimension for `layer_idx`.
    #[must_use]
    pub fn layer_physical_ffn_dim(&self, layer_idx: usize) -> usize {
        self.ffn_dim_per_layer
            .get(layer_idx)
            .copied()
            .unwrap_or(self.ffn_dim)
    }

    /// Returns the active nested `MatFormer` FFN width for `layer_idx`.
    #[must_use]
    pub fn layer_matformer_ffn_dim(&self, layer_idx: usize) -> usize {
        if let Some(&w) = self.matformer_ffn_dim_per_layer.get(layer_idx) {
            return w;
        }
        self.matformer_ffn_dim
            .unwrap_or_else(|| self.layer_physical_ffn_dim(layer_idx))
    }

    /// Returns the query head count for `layer_idx`.
    #[must_use]
    pub fn layer_n_heads_q(&self, layer_idx: usize) -> usize {
        self.n_heads_q_per_layer
            .get(layer_idx)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.n_heads_q)
    }

    /// Returns the key/value head count for `layer_idx`.
    #[must_use]
    pub fn layer_n_heads_kv(&self, layer_idx: usize) -> usize {
        self.n_heads_kv_per_layer
            .get(layer_idx)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.n_heads_kv)
    }

    /// Returns the number of leading layers owning independent KV caches.
    #[must_use]
    pub const fn n_layer_kv_from_start(&self) -> usize {
        self.num_layers.saturating_sub(self.shared_kv_layers)
    }

    /// Returns `true` when `layer_idx` computes and writes its own KV cache.
    #[must_use]
    pub const fn has_kv(&self, layer_idx: usize) -> bool {
        layer_idx < self.n_layer_kv_from_start()
    }

    /// Returns the source layer whose KV cache `layer_idx` reuses, or `None` if it owns KV.
    #[must_use]
    pub fn kv_source_layer(&self, layer_idx: usize) -> Option<usize> {
        let kv_from_start = self.n_layer_kv_from_start();
        if layer_idx < kv_from_start || layer_idx >= self.num_layers {
            return None;
        }
        let target_swa = self.is_swa_layer(layer_idx);
        (0..kv_from_start)
            .rev()
            .find(|&src| self.is_swa_layer(src) == target_swa)
    }

    /// Returns the layer-appropriate `RoPE` base frequency.
    #[must_use]
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_global_layer(layer_idx) {
            self.rope_freq_base_global
        } else {
            self.rope_freq_base_local
        }
    }

    fn layer_config_unchecked(&self) -> GemmaLayerConfig<'_> {
        GemmaLayerConfig {
            architecture: self.architecture,
            is_gemma4: false,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            expert_ffn_dim: None,
            ffn_dim_per_layer: &self.ffn_dim_per_layer,
            use_double_wide_mlp: false,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            n_heads_q_per_layer: &self.n_heads_q_per_layer,
            n_heads_kv_per_layer: &self.n_heads_kv_per_layer,
            head_dim: self.head_dim,
            head_dim_swa: None,
            rotary_dim: None,
            rotary_dim_swa: None,
            sliding_window_pattern: &self.sliding_window_pattern,
            shared_kv_layers: self.shared_kv_layers,
            rms_eps: self.rms_eps,
            rope_freq_base_local: self.rope_freq_base_local,
            rope_freq_base_global: self.rope_freq_base_global,
            rope_scaling_factor_global: self.rope_scaling_factor_global,
            sliding_window: self.sliding_window,
            attn_scale: self.attn_scale,
            attn_logit_softcap: None,
            final_logit_softcap: self.final_logit_softcap,
            use_qk_norm: true,
            norm_mode: RmsNormMode::from_unit_offset(self.use_unit_offset_norm),
            ple_dim: self.ple_dim,
            num_experts: None,
            num_experts_per_tok: None,
        }
    }
}

/// Classifies a tensor name for demand-paged `NVMe` placement vs sequential dense streaming.
#[must_use]
pub fn classify_ple_tensor_access(tensor_name: &str) -> PleAccessClass {
    if PLE_EMBD_ALIASES.contains(&tensor_name)
        || PLE_EMBD_SUFFIXES
            .iter()
            .any(|suffix| tensor_name.ends_with(suffix))
    {
        PleAccessClass::SparseRandom
    } else {
        PleAccessClass::SequentialDense
    }
}

/// Computes the exact byte range and `SparseRandom` access classification for a single token row
/// inside a quantized Gemma 3n `PLE` table without reading or dequantizing any tensor elements.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `ple_dim == 0` or the tensor quantization is
/// unsupported, or [`K3Error::TensorBoundsError`] if `token_id`, shape, alignment, or byte bounds
/// fail validation.
pub fn ple_token_byte_range(
    ple_embd: &TensorView<'_>,
    ple_dim: usize,
    layer_idx: usize,
    token_id: u32,
) -> Result<PleTokenByteRange, K3Error> {
    if ple_dim == 0 {
        return Err(capability_err(GEMMA3N_ARCH, "ple_dim must be > 0"));
    }
    if !is_supported_gemma_quant(ple_embd.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            GEMMA3N_ARCH,
            ple_embd.name(),
            ple_embd.quant(),
        ));
    }
    let token_idx = usize::try_from(token_id)
        .map_err(|_| tensor_bounds_err(ple_embd, "token_id exceeds usize range"))?;
    let row_width = infer_ple_row_width(ple_embd, ple_dim, layer_idx, token_idx)?;
    let blk = ple_embd.quant().block_elements().max(1);
    if row_width % blk != 0 {
        return Err(tensor_bounds_err(
            ple_embd,
            format!(
                "PLE row_width ({row_width}) is not divisible by {} block size {blk}",
                ple_embd.quant()
            ),
        ));
    }
    let row_bytes = (row_width / blk)
        .checked_mul(ple_embd.quant().block_bytes())
        .ok_or_else(|| tensor_bounds_err(ple_embd, "PLE row byte length overflowed usize"))?;
    let row_offset = token_idx
        .checked_mul(row_bytes)
        .ok_or_else(|| tensor_bounds_err(ple_embd, "PLE row byte offset overflowed usize"))?;
    let row_end = row_offset
        .checked_add(row_bytes)
        .ok_or_else(|| tensor_bounds_err(ple_embd, "PLE row end byte offset overflowed usize"))?;
    if row_end > ple_embd.as_bytes().len() {
        return Err(tensor_bounds_err(
            ple_embd,
            format!(
                "PLE row byte range [{row_offset}..{row_end}] exceeds buffer length {}",
                ple_embd.as_bytes().len()
            ),
        ));
    }
    let byte_offset = ple_embd
        .offset()
        .checked_add(row_offset)
        .ok_or_else(|| tensor_bounds_err(ple_embd, "PLE absolute byte offset overflowed usize"))?;
    Ok(PleTokenByteRange {
        access_class: PleAccessClass::SparseRandom,
        byte_offset,
        byte_len: row_bytes,
        table_byte_len: ple_embd.byte_len(),
        row_width,
        token_idx,
    })
}

/// Dequantizes strictly the single `token_id` row from `ple_embd` and writes `layer_idx`'s
/// `ple_dim` slice into `out` without materializing any other rows of the PLE table.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `out.len() != ple_dim`, quantization is unsupported,
/// or any dequantized element is non-finite. Returns [`K3Error::TensorBoundsError`] on shape or
/// bounds violations.
pub fn lookup_gemma3n_ple_token_layer(
    ple_embd: &TensorView<'_>,
    ple_dim: usize,
    layer_idx: usize,
    token_id: u32,
    out: &mut [f32],
) -> Result<PleTokenByteRange, K3Error> {
    if out.len() != ple_dim {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "PLE output len ({}) must equal ple_dim ({ple_dim})",
                out.len()
            ),
        ));
    }
    let range = ple_token_byte_range(ple_embd, ple_dim, layer_idx, token_id)?;
    let row_offset = range.byte_offset - ple_embd.offset();
    let row_bytes = &ple_embd.as_bytes()[row_offset..row_offset + range.byte_len];
    let row_shape = [range.row_width, 1];
    let row_view =
        TensorView::from_bytes(ple_embd.name(), ple_embd.quant(), &row_shape, 0, row_bytes)?;
    let mut row_buf = vec![0.0_f32; range.row_width];
    dequantize_token_row(&row_view, 0, &mut row_buf)?;
    let start = layer_idx * ple_dim;
    out.copy_from_slice(&row_buf[start..start + ple_dim]);
    ensure_finite(out, ple_embd.name())?;
    Ok(range)
}

/// Applies `AltUp` multi-stream prediction across `cfg.num_inputs` flattened streams
/// `[num_inputs, hidden_dim]`, clamping each coefficient to `[-clip, clip]` when `cfg.coef_clip`
/// is configured.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if configuration invariants fail, slice lengths mismatch,
/// or any input/coefficient/output value is non-finite.
pub fn apply_altup_predict(
    predicted: &mut [f32],
    streams: &[f32],
    coefs: &[f32],
    cfg: AltUpConfig,
) -> Result<(), K3Error> {
    cfg.validate()?;
    let k = cfg.num_inputs;
    if streams.is_empty()
        || streams.len() % k != 0
        || predicted.len() != streams.len()
        || coefs.len() != k.saturating_mul(k)
    {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "AltUp predict dimension mismatch: k={k}, streams={}, predicted={}, coefs={}",
                streams.len(),
                predicted.len(),
                coefs.len()
            ),
        ));
    }
    ensure_finite(streams, "altup_streams")?;
    ensure_finite(coefs, "altup_predict_coefs")?;

    let hidden_dim = streams.len() / k;
    predicted.fill(0.0_f32);
    for i in 0..k {
        let dst = &mut predicted[i * hidden_dim..(i + 1) * hidden_dim];
        for j in 0..k {
            let c = clip_altup_coef(coefs[i * k + j], cfg.coef_clip);
            let src = &streams[j * hidden_dim..(j + 1) * hidden_dim];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += c * s;
            }
        }
    }
    ensure_finite(predicted, "altup_predicted")
}

/// Applies `AltUp` multi-stream correction: sets stream `cfg.active_idx` to `activated` and
/// updates every inactive stream `i != cfg.active_idx` by
/// `predicted[i] + clamp(correct_coefs[i], -clip, clip) * (activated - predicted[active_idx]) * scale`.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if configuration invariants fail, slice lengths mismatch,
/// or any input/coefficient/scale/output value is non-finite.
pub fn apply_altup_correct(
    streams: &mut [f32],
    predicted: &[f32],
    activated: &[f32],
    correct_coefs: &[f32],
    correct_scale: Option<&[f32]>,
    cfg: AltUpConfig,
) -> Result<(), K3Error> {
    cfg.validate()?;
    let k = cfg.num_inputs;
    let hidden_dim = activated.len();
    let expected = k
        .checked_mul(hidden_dim)
        .ok_or_else(|| capability_err(GEMMA3N_ARCH, "AltUp stream size overflowed usize"))?;
    if hidden_dim == 0
        || streams.len() != expected
        || predicted.len() != expected
        || correct_coefs.len() != k
    {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "AltUp correct dimension mismatch: k={k}, hidden={hidden_dim}, streams={}, predicted={}, coefs={}",
                streams.len(),
                predicted.len(),
                correct_coefs.len()
            ),
        ));
    }
    if let Some(scale) = correct_scale {
        if scale.len() != hidden_dim {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "AltUp correct_scale len ({}) must equal hidden_dim ({hidden_dim})",
                    scale.len()
                ),
            ));
        }
        ensure_finite(scale, "altup_correct_scale")?;
    }
    ensure_finite(predicted, "altup_predicted")?;
    ensure_finite(activated, "altup_activated")?;
    ensure_finite(correct_coefs, "altup_correct_coefs")?;

    let pred_active = &predicted[cfg.active_idx * hidden_dim..(cfg.active_idx + 1) * hidden_dim];
    for i in 0..k {
        let dst = &mut streams[i * hidden_dim..(i + 1) * hidden_dim];
        if i == cfg.active_idx {
            dst.copy_from_slice(activated);
            continue;
        }
        let c = clip_altup_coef(correct_coefs[i], cfg.coef_clip);
        let pred_i = &predicted[i * hidden_dim..(i + 1) * hidden_dim];
        for d in 0..hidden_dim {
            let innovation = activated[d] - pred_active[d];
            let s = correct_scale.map_or(1.0_f32, |arr| arr[d]);
            dst[d] = pred_i[d] + c * innovation * s;
        }
    }
    ensure_finite(streams, "altup_corrected")
}

/// Applies a `LAuReL` low-rank residual adapter branch:
/// `out = input + residual_weight * optional_norm(right(left(input)))`.
///
/// `residual_weight` accepts either a scalar slice `[1]`, a per-dimension slice `[hidden_dim]`,
/// or `None` (defaulting to `1.0`). When `post_norm` is `Some((weight, eps, unit_offset))`,
/// `RMSNorm` is applied to `right(left(input))` before scaling and residual addition.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] on dimension mismatches, invalid `eps`, unsupported
/// quantizations, or non-finite values, and [`K3Error::TensorBoundsError`] on tensor bounds errors.
pub fn apply_laurel_residual(
    out: &mut [f32],
    input: &[f32],
    left: &TensorView<'_>,
    right: &TensorView<'_>,
    residual_weight: Option<&[f32]>,
    post_norm: Option<(&[f32], f32, bool)>,
) -> Result<(), K3Error> {
    let hidden_dim = input.len();
    if hidden_dim == 0 || out.len() != hidden_dim {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "LAuReL hidden_dim ({hidden_dim}) must be > 0 and match out len ({})",
                out.len()
            ),
        ));
    }
    ensure_finite(input, "laurel_input")?;

    let left_elems = left.num_elements();
    if left_elems == 0 || left_elems % hidden_dim != 0 {
        return Err(tensor_bounds_err(
            left,
            format!(
                "LAuReL left elements ({left_elems}) must be a positive multiple of hidden_dim ({hidden_dim})"
            ),
        ));
    }
    let rank = left_elems / hidden_dim;
    let left = validate_2d_matvec_view(*left, GEMMA3N_ARCH, hidden_dim, rank)?;
    let right = validate_2d_matvec_view(*right, GEMMA3N_ARCH, rank, hidden_dim)?;

    if let Some(w) = residual_weight {
        if w.len() != 1 && w.len() != hidden_dim {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "LAuReL residual_weight len ({}) must be 1 or hidden_dim ({hidden_dim})",
                    w.len()
                ),
            ));
        }
        ensure_finite(w, "laurel_residual_weight")?;
    }

    let mut low = vec![0.0_f32; rank];
    let mut proj = vec![0.0_f32; hidden_dim];
    matvec_any(&mut low, &left, input)?;
    ensure_finite(&low, "laurel_low")?;
    matvec_any(&mut proj, &right, &low)?;
    ensure_finite(&proj, "laurel_proj")?;

    if let Some((norm_w, eps, unit_offset)) = post_norm {
        if norm_w.len() != hidden_dim || !eps.is_finite() || eps < 0.0 {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "invalid LAuReL post_norm: len={}, hidden_dim={hidden_dim}, eps={eps}",
                    norm_w.len()
                ),
            ));
        }
        ensure_finite(norm_w, "laurel_post_norm")?;
        let mut normed = vec![0.0_f32; hidden_dim];
        apply_norm_with_mode(
            &mut normed,
            &proj,
            norm_w,
            eps,
            RmsNormMode::from_unit_offset(unit_offset),
        )?;
        proj = normed;
    }

    for (d, (dst, (&src, &p))) in out
        .iter_mut()
        .zip(input.iter().zip(proj.iter()))
        .enumerate()
    {
        let alpha = match residual_weight {
            None => 1.0_f32,
            Some([s]) => *s,
            Some(vec) => vec[d],
        };
        *dst = src + alpha * p;
    }
    ensure_finite(out, "laurel_out")
}

/// Applies Gaussian quantile-threshold activation sparsity in-place: entries strictly below
/// `mu + std_multiplier * sigma` are zeroed while surviving entries retain their exact values.
///
/// Uses population mean and standard deviation in `f64` for numerical stability. Returns the
/// number of zeroed entries.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `values` is empty, `std_multiplier` is non-finite
/// or negative, or any element of `values` is non-finite.
pub fn apply_gaussian_sparsity_inplace(
    values: &mut [f32],
    std_multiplier: f32,
) -> Result<usize, K3Error> {
    if values.is_empty() {
        return Err(capability_err(
            GEMMA3N_ARCH,
            "Gaussian sparsity input slice cannot be empty",
        ));
    }
    if !std_multiplier.is_finite() || std_multiplier < 0.0 {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!("activation_sparsity_std ({std_multiplier}) must be finite and >= 0"),
        ));
    }
    ensure_finite(values, "gaussian_sparsity_input")?;

    #[expect(clippy::cast_precision_loss, reason = "vector length fits in f64")]
    let inv_n = 1.0_f64 / (values.len() as f64);
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_n;
    let var = values
        .iter()
        .map(|&v| {
            let diff = f64::from(v) - mean;
            diff * diff
        })
        .sum::<f64>()
        * inv_n;
    let threshold = mean + f64::from(std_multiplier) * var.sqrt();

    let mut zeroed = 0usize;
    for v in values.iter_mut() {
        if f64::from(*v) < threshold {
            *v = 0.0_f32;
            zeroed += 1;
        }
    }
    Ok(zeroed)
}

/// Evaluates a Gemma 3n `MatFormer` nested `GeGLU` FFN batch across `m` tokens using zero-copy
/// row slicing on `gate`/`up` (`0..active_ffn_dim`) and zero-copy prefix column slicing on each
/// output row of `down`.
///
/// When `activation_sparsity_std` is `Some(z)`, Gaussian quantile thresholding is applied to each
/// token's `gate` slice prior to `geglu_f32`. Supports both GGUF `[in_dim, out_dim]` and
/// `SafeTensors` row-major `[out_dim, in_dim]` layouts.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `active_ffn_dim == 0`,
/// `active_ffn_dim > physical_ffn_dim`, dimensions mismatch, or values are non-finite. Returns
/// [`K3Error::TensorBoundsError`] on tensor layout, alignment, or bounds violations.
#[expect(
    clippy::too_many_arguments,
    reason = "public MatFormer FFN entrypoint carries physical/active widths and sparsity setting"
)]
pub fn compute_matformer_ffn_batch(
    out: &mut [f32],
    inputs: &[f32],
    m: usize,
    gate: &TensorView<'_>,
    up: &TensorView<'_>,
    down: &TensorView<'_>,
    hidden_dim: usize,
    physical_ffn_dim: usize,
    active_ffn_dim: usize,
    activation_sparsity_std: Option<f32>,
) -> Result<(), K3Error> {
    validate_matformer_dims(hidden_dim, physical_ffn_dim, active_ffn_dim)?;
    let expected = m
        .checked_mul(hidden_dim)
        .ok_or_else(|| capability_err(GEMMA3N_ARCH, "MatFormer batch length overflowed usize"))?;
    if m == 0 || inputs.len() != expected || out.len() != expected {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "MatFormer batch mismatch: m={m}, hidden={hidden_dim}, in={}, out={}",
                inputs.len(),
                out.len()
            ),
        ));
    }
    ensure_finite(inputs, "matformer_input")?;

    let gate = validate_2d_matvec_view(*gate, GEMMA3N_ARCH, hidden_dim, physical_ffn_dim)?;
    let up = validate_2d_matvec_view(*up, GEMMA3N_ARCH, hidden_dim, physical_ffn_dim)?;
    let down = validate_2d_matvec_view(*down, GEMMA3N_ARCH, physical_ffn_dim, hidden_dim)?;

    let act_elems = m
        .checked_mul(active_ffn_dim)
        .ok_or_else(|| capability_err(GEMMA3N_ARCH, "MatFormer activation size overflowed"))?;
    let mut gate_buf = vec![0.0_f32; act_elems];
    let mut up_buf = vec![0.0_f32; act_elems];
    let mut act_buf = vec![0.0_f32; act_elems];
    let mut prequant = PreQuantizedInput::new();

    prequant.begin_batch(m, hidden_dim);
    matmul_prefix_rows(
        &mut gate_buf,
        &gate,
        inputs,
        hidden_dim,
        physical_ffn_dim,
        active_ffn_dim,
        &mut prequant,
        m,
    )?;
    matmul_prefix_rows(
        &mut up_buf,
        &up,
        inputs,
        hidden_dim,
        physical_ffn_dim,
        active_ffn_dim,
        &mut prequant,
        m,
    )?;
    ensure_finite(&gate_buf, "matformer_gate")?;
    ensure_finite(&up_buf, "matformer_up")?;

    if let Some(z) = activation_sparsity_std {
        for tok_gate in gate_buf.chunks_exact_mut(active_ffn_dim) {
            let _ = apply_gaussian_sparsity_inplace(tok_gate, z)?;
        }
    }
    geglu_f32(&mut act_buf, &gate_buf, &up_buf)?;
    ensure_finite(&act_buf, "matformer_act")?;

    matmul_prefix_cols(
        out,
        &down,
        &act_buf,
        hidden_dim,
        physical_ffn_dim,
        active_ffn_dim,
        &mut prequant,
        m,
    )?;
    ensure_finite(out, "matformer_out")
}

fn validate_matformer_dims(
    hidden_dim: usize,
    physical_ffn_dim: usize,
    active_ffn_dim: usize,
) -> Result<(), K3Error> {
    if hidden_dim == 0 || physical_ffn_dim == 0 || active_ffn_dim == 0 {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "hidden_dim ({hidden_dim}), physical_ffn_dim ({physical_ffn_dim}), and matformer_ffn_dim ({active_ffn_dim}) must be > 0"
            ),
        ));
    }
    if active_ffn_dim > physical_ffn_dim {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!(
                "matformer_ffn_dim ({active_ffn_dim}) exceeds physical_ffn_dim ({physical_ffn_dim})"
            ),
        ));
    }
    Ok(())
}

fn ensure_finite(values: &[f32], label: &str) -> Result<(), K3Error> {
    for (idx, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!("non-finite value ({val}) in '{label}' at index {idx}"),
            ));
        }
    }
    Ok(())
}

fn clip_altup_coef(val: f32, coef_clip: Option<f32>) -> f32 {
    match coef_clip {
        Some(clip) => val.clamp(-clip, clip),
        None => val,
    }
}

fn apply_norm_with_mode(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
    mode: RmsNormMode,
) -> Result<(), K3Error> {
    if mode.is_unit_offset() {
        rmsnorm_unit_offset(out, input, weight, eps)
    } else {
        BaselineKernel::new().rmsnorm(out, input, weight, eps)
    }
}

fn norm_batch_with_mode(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    width: usize,
    eps: f32,
    mode: RmsNormMode,
) -> Result<(), K3Error> {
    for (dst, src) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
        apply_norm_with_mode(dst, src, weight, eps, mode)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy prefix row slice dispatch handles both GGUF and SafeTensors 2D layouts"
)]
fn matmul_prefix_rows(
    out: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    in_dim: usize,
    physical_out_dim: usize,
    active_out_dim: usize,
    prequant: &mut PreQuantizedInput,
    m: usize,
) -> Result<(), K3Error> {
    if active_out_dim == physical_out_dim {
        return matmul_prequant_any(out, weights, inputs, prequant, m);
    }
    if weights.shape() == [in_dim, physical_out_dim] {
        let sliced = weights.slice_rows(0, active_out_dim)?;
        return matmul_prequant_any(out, &sliced, inputs, prequant, m);
    }
    let blk = weights.quant().block_elements().max(1);
    if in_dim % blk != 0 {
        return Err(tensor_bounds_err(
            weights,
            format!(
                "in_dim ({in_dim}) is not divisible by {} block size {blk}",
                weights.quant()
            ),
        ));
    }
    let row_bytes = (in_dim / blk)
        .checked_mul(weights.quant().block_bytes())
        .ok_or_else(|| tensor_bounds_err(weights, "row byte stride overflowed usize"))?;
    let slice_bytes = active_out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| tensor_bounds_err(weights, "sliced row bytes overflowed usize"))?;
    let raw = weights.as_bytes();
    if slice_bytes > raw.len() {
        return Err(tensor_bounds_err(
            weights,
            format!(
                "sliced row byte length ({slice_bytes}) exceeds buffer length {}",
                raw.len()
            ),
        ));
    }
    let active_dims = [active_out_dim, in_dim];
    let sliced = TensorView::from_bytes(
        weights.name(),
        weights.quant(),
        &active_dims,
        0,
        &raw[..slice_bytes],
    )?;
    matmul_prequant_any(out, &sliced, inputs, prequant, m)
}

fn down_prefix_row_range(
    down: &TensorView<'_>,
    row_idx: usize,
    hidden_dim: usize,
    physical_ffn_dim: usize,
    active_ffn_dim: usize,
) -> Result<(usize, usize, usize), K3Error> {
    if row_idx >= hidden_dim {
        return Err(tensor_bounds_err(
            down,
            format!("down row index {row_idx} out of bounds for hidden_dim={hidden_dim}"),
        ));
    }
    let blk = down.quant().block_elements().max(1);
    if physical_ffn_dim % blk != 0 {
        return Err(tensor_bounds_err(
            down,
            format!(
                "physical_ffn_dim ({physical_ffn_dim}) is not divisible by {} block size {blk}",
                down.quant()
            ),
        ));
    }
    let aligned_cols = active_ffn_dim.div_ceil(blk) * blk;
    if aligned_cols > physical_ffn_dim {
        return Err(tensor_bounds_err(
            down,
            format!(
                "block-aligned active width ({aligned_cols}) exceeds physical_ffn_dim ({physical_ffn_dim})"
            ),
        ));
    }
    let block_bytes = down.quant().block_bytes();
    let full_row_bytes = (physical_ffn_dim / blk)
        .checked_mul(block_bytes)
        .ok_or_else(|| tensor_bounds_err(down, "down row stride overflowed usize"))?;
    let prefix_bytes = (aligned_cols / blk)
        .checked_mul(block_bytes)
        .ok_or_else(|| tensor_bounds_err(down, "down prefix byte length overflowed usize"))?;
    let row_start = row_idx
        .checked_mul(full_row_bytes)
        .ok_or_else(|| tensor_bounds_err(down, "down row start offset overflowed usize"))?;
    let row_end = row_start
        .checked_add(prefix_bytes)
        .ok_or_else(|| tensor_bounds_err(down, "down row end offset overflowed usize"))?;
    if row_end > down.as_bytes().len() {
        return Err(tensor_bounds_err(
            down,
            format!(
                "down prefix range [{row_start}..{row_end}] exceeds buffer length {}",
                down.as_bytes().len()
            ),
        ));
    }
    Ok((row_start, prefix_bytes, aligned_cols))
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy prefix column slicing operates on physical down matrix without repacking"
)]
fn matmul_prefix_cols(
    out: &mut [f32],
    down: &TensorView<'_>,
    act: &[f32],
    hidden_dim: usize,
    physical_ffn_dim: usize,
    active_ffn_dim: usize,
    prequant: &mut PreQuantizedInput,
    m: usize,
) -> Result<(), K3Error> {
    if active_ffn_dim == physical_ffn_dim {
        prequant.begin_batch(m, active_ffn_dim);
        return matmul_prequant_any(out, down, act, prequant, m);
    }
    let (_, _, aligned_cols) =
        down_prefix_row_range(down, 0, hidden_dim, physical_ffn_dim, active_ffn_dim)?;
    let padded_storage;
    let effective_act: &[f32] = if aligned_cols == active_ffn_dim {
        act
    } else {
        let mut padded = vec![0.0_f32; m * aligned_cols];
        for t in 0..m {
            padded[t * aligned_cols..t * aligned_cols + active_ffn_dim]
                .copy_from_slice(&act[t * active_ffn_dim..(t + 1) * active_ffn_dim]);
        }
        padded_storage = padded;
        &padded_storage
    };
    let raw = down.as_bytes();
    let row_dims = [aligned_cols, 1];
    let mut row_out = vec![0.0_f32; m];
    prequant.begin_batch(m, aligned_cols);
    for r in 0..hidden_dim {
        let (row_start, prefix_bytes, _) =
            down_prefix_row_range(down, r, hidden_dim, physical_ffn_dim, active_ffn_dim)?;
        let row_view = TensorView::from_bytes(
            down.name(),
            down.quant(),
            &row_dims,
            0,
            &raw[row_start..row_start + prefix_bytes],
        )?;
        matmul_prequant_any(&mut row_out, &row_view, effective_act, prequant, m)?;
        for t in 0..m {
            out[t * hidden_dim + r] = row_out[t];
        }
    }
    Ok(())
}

fn parse_gguf_f32_raw(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<f32> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key).and_then(GgufValue::as_f32) {
            return Some(val);
        }
    }
    None
}

fn parse_st_f32_raw(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<f32> {
    for &key in keys {
        if let Some(val) = st
            .metadata_value(key)
            .and_then(|s| s.trim().parse::<f32>().ok())
        {
            return Some(val);
        }
    }
    None
}

fn parse_st_gemma3n_swa_pattern(st: &SafeTensorsFile<'_>) -> Option<Vec<bool>> {
    if let Some(pattern) = parse_st_swa_pattern(st) {
        return Some(pattern);
    }
    let raw = st.metadata_value("gemma3n.attention.sliding_window_pattern")?;
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for item in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let unquoted = item.trim_matches('"').trim_matches('\'');
        if unquoted.eq_ignore_ascii_case("true") || unquoted == "1" {
            out.push(true);
        } else if unquoted.eq_ignore_ascii_case("false") || unquoted == "0" {
            out.push(false);
        } else {
            return None;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn infer_shared_kv_layers_from_tensors(tensors: &[TensorDescriptor], recipe: &mut Gemma3nRecipe) {
    if recipe.shared_kv_layers != 0 || tensors.is_empty() || recipe.num_layers == 0 {
        return;
    }
    let has_layer_tensor = |layer: usize, gguf: &str, hf: &str| {
        let g = format!("blk.{layer}.{gguf}");
        if tensors.iter().any(|t| t.name() == g) {
            return true;
        }
        [
            "model.layers.",
            "language_model.model.layers.",
            "model.language_model.layers.",
            "layers.",
        ]
        .iter()
        .any(|p| {
            tensors
                .iter()
                .any(|t| t.name() == format!("{p}{layer}.{hf}"))
        })
    };
    if !has_layer_tensor(0, "attn_k.weight", "self_attn.k_proj.weight") {
        return;
    }
    let mut trailing_no_kv = 0usize;
    for l in (0..recipe.num_layers).rev() {
        let has_q = has_layer_tensor(l, "attn_q.weight", "self_attn.q_proj.weight");
        let has_k = has_layer_tensor(l, "attn_k.weight", "self_attn.k_proj.weight");
        if has_q && !has_k {
            trailing_no_kv += 1;
        } else {
            break;
        }
    }
    if trailing_no_kv > 0 && trailing_no_kv < recipe.num_layers {
        recipe.shared_kv_layers = trailing_no_kv;
    }
}

fn hydrate_gemma3n_from_gguf(gguf: &GgufFile<'_>, recipe: &mut Gemma3nRecipe) {
    let arch = gguf.architecture();
    let ffn_arr_key = format!("{arch}.feed_forward_length");
    if let Some(ff_arr) = parse_gguf_usize_array(gguf, &[&ffn_arr_key]) {
        if let Some(&max_ff) = ff_arr.iter().max()
            && max_ff > 0
        {
            recipe.ffn_dim = max_ff;
        }
        recipe.ffn_dim_per_layer = ff_arr;
    }
    let mf_key = format!("{arch}.matformer.feed_forward_length");
    let mf_dim_key = format!("{arch}.matformer_ffn_dim");
    let mf_active_key = format!("{arch}.feed_forward_length_active");
    if let Some(arr) = parse_gguf_usize_array(
        gguf,
        &[&mf_key, &mf_dim_key, &mf_active_key, "matformer_ffn_dim"],
    ) {
        recipe.matformer_ffn_dim_per_layer = arr;
    } else if let Some(val) = parse_gguf_usize(
        gguf,
        &[&mf_key, &mf_dim_key, &mf_active_key, "matformer_ffn_dim"],
    ) {
        recipe.matformer_ffn_dim = Some(val);
    }

    let hq_key = format!("{arch}.attention.head_count");
    if let Some(hq_arr) = parse_gguf_usize_array(gguf, &[&hq_key]) {
        if let Some(&max_q) = hq_arr.iter().max()
            && max_q > 0
        {
            recipe.n_heads_q = max_q;
        }
        recipe.n_heads_q_per_layer = hq_arr;
    }
    let swa_key = format!("{arch}.attention.sliding_window_pattern");
    if let Some(pattern) =
        parse_gguf_bool_array(gguf, &[&swa_key, "attention.sliding_window_pattern"])
    {
        recipe.sliding_window_pattern = pattern;
    }
    let shared_key = format!("{arch}.attention.shared_kv_layers");
    let kv_shared_key = format!("{arch}.attention.kv_shared_layers");
    let kv_from_start_key = format!("{arch}.attention.n_layer_kv_from_start");
    if let Some(shared) = parse_gguf_usize(
        gguf,
        &[
            &shared_key,
            &kv_shared_key,
            "attention.shared_kv_layers",
            "kv_shared_layers",
        ],
    ) {
        recipe.shared_kv_layers = shared;
    } else if let Some(from_start) = parse_gguf_usize(
        gguf,
        &[&kv_from_start_key, "attention.n_layer_kv_from_start"],
    ) {
        recipe.shared_kv_layers = recipe.num_layers.saturating_sub(from_start);
    }

    hydrate_gemma3n_gguf_extensions(gguf, recipe);
    infer_shared_kv_layers_from_tensors(gguf.metadata().tensors(), recipe);
}

fn hydrate_gemma3n_gguf_extensions(gguf: &GgufFile<'_>, recipe: &mut Gemma3nRecipe) {
    let arch = gguf.architecture();
    let swa_rope = format!("{arch}.rope.freq_base_swa");
    let local_rope = format!("{arch}.rope.freq_base_local");
    if let Some(theta) = parse_gguf_f32_raw(
        gguf,
        &[
            &swa_rope,
            "rope.freq_base_swa",
            &local_rope,
            "rope.freq_base_local",
        ],
    ) && theta.is_finite()
        && theta > 0.0
    {
        recipe.rope_freq_base_local = theta;
    }
    if let Some(factor) = parse_gguf_linear_rope_factor(gguf) {
        recipe.rope_scaling_factor_global = Some(factor);
    }
    if let Some(scale) = parse_gguf_attn_scale(gguf) {
        recipe.attn_scale = Some(scale);
    }

    let altup_num_key = format!("{arch}.altup.num_inputs");
    let altup_num_flat = format!("{arch}.altup_num_inputs");
    if let Some(k) = parse_gguf_usize(gguf, &[&altup_num_key, &altup_num_flat, "altup_num_inputs"])
    {
        recipe.altup_num_inputs = k;
    }
    let altup_idx_key = format!("{arch}.altup.active_idx");
    let altup_idx_flat = format!("{arch}.altup_active_idx");
    if let Some(idx) =
        parse_gguf_usize(gguf, &[&altup_idx_key, &altup_idx_flat, "altup_active_idx"])
    {
        recipe.altup_active_idx = idx;
    }
    let altup_clip_key = format!("{arch}.altup.coef_clip");
    let altup_clip_flat = format!("{arch}.altup_coef_clip");
    if let Some(clip) = parse_gguf_f32_raw(
        gguf,
        &[&altup_clip_key, &altup_clip_flat, "altup_coef_clip"],
    ) {
        recipe.altup_coef_clip = Some(clip);
    }
    let laurel_r = format!("{arch}.laurel.rank");
    let laurel_r_flat = format!("{arch}.laurel_rank");
    if let Some(rank) = parse_gguf_usize(gguf, &[&laurel_r, &laurel_r_flat, "laurel_rank"]) {
        recipe.laurel_rank = rank;
    }
    let sp_key = format!("{arch}.activation_sparsity_std");
    let sp_nested = format!("{arch}.activation_sparsity.std_multiplier");
    if let Some(z) = parse_gguf_f32_raw(gguf, &[&sp_key, &sp_nested, "activation_sparsity_std"]) {
        recipe.activation_sparsity_std = Some(z);
    }
    let ple_in = format!("{arch}.embedding_length_per_layer_input");
    let ple_len = format!("{arch}.per_layer_embedding_length");
    let ple_dim_key = format!("{arch}.ple_dim");
    if let Some(pd) = parse_gguf_usize(
        gguf,
        &[
            &ple_in,
            "embedding_length_per_layer_input",
            &ple_len,
            "per_layer_embedding_length",
            &ple_dim_key,
            "ple_dim",
        ],
    ) {
        recipe.ple_dim = Some(pd);
    }
}

fn hydrate_gemma3n_from_safetensors(st: &SafeTensorsFile<'_>, recipe: &mut Gemma3nRecipe) {
    if let Some(ff_arr) = parse_st_usize_array(st, &["intermediate_size", "feed_forward_length"]) {
        if let Some(&max_ff) = ff_arr.iter().max()
            && max_ff > 0
        {
            recipe.ffn_dim = max_ff;
        }
        recipe.ffn_dim_per_layer = ff_arr;
    } else if let Some(ff) = parse_st_usize_allow_zero(
        st,
        &[
            "intermediate_size",
            "gemma3n.feed_forward_length",
            "feed_forward_length",
        ],
    ) {
        recipe.ffn_dim = ff;
    }

    if let Some(mf_arr) = parse_st_usize_array(
        st,
        &[
            "matformer_ffn_dim",
            "gemma3n.matformer_ffn_dim",
            "gemma3n.matformer.feed_forward_length",
            "intermediate_size_active",
        ],
    ) {
        recipe.matformer_ffn_dim_per_layer = mf_arr;
    } else if let Some(mf) = parse_st_usize_allow_zero(
        st,
        &[
            "matformer_ffn_dim",
            "gemma3n.matformer_ffn_dim",
            "gemma3n.matformer.feed_forward_length",
            "intermediate_size_active",
        ],
    ) {
        recipe.matformer_ffn_dim = Some(mf);
    }

    if let Some(pattern) = parse_st_gemma3n_swa_pattern(st) {
        recipe.sliding_window_pattern = pattern;
    }
    if let Some(shared) = parse_st_usize_allow_zero(
        st,
        &[
            "kv_shared_layers",
            "num_kv_shared_layers",
            "shared_kv_layers",
            "gemma3n.attention.shared_kv_layers",
            "attention.shared_kv_layers",
        ],
    ) {
        recipe.shared_kv_layers = shared;
    } else if let Some(from_start) = parse_st_usize_allow_zero(
        st,
        &["n_layer_kv_from_start", "attention.n_layer_kv_from_start"],
    ) {
        recipe.shared_kv_layers = recipe.num_layers.saturating_sub(from_start);
    }

    hydrate_gemma3n_st_extensions(st, recipe);
    infer_shared_kv_layers_from_tensors(st.metadata().tensors(), recipe);
}

fn hydrate_gemma3n_st_extensions(st: &SafeTensorsFile<'_>, recipe: &mut Gemma3nRecipe) {
    let arch = st.architecture();
    let arch_swa = format!("{arch}.rope.freq_base_swa");
    let arch_local = format!("{arch}.rope.freq_base_local");
    if let Some(theta) = parse_st_f32(
        st,
        &[
            "rope_local_base_freq",
            &arch_swa,
            "rope.freq_base_swa",
            &arch_local,
            "rope.freq_base_local",
        ],
    ) {
        recipe.rope_freq_base_local = theta;
    }
    if let Some(factor) = parse_st_linear_rope_factor(st) {
        recipe.rope_scaling_factor_global = Some(factor);
    }
    if let Some(scale) = parse_st_attn_scale(st) {
        recipe.attn_scale = Some(scale);
    }
    if let Some(cap) = parse_st_f32(st, &["final_logit_softcapping"]) {
        recipe.final_logit_softcap = Some(cap);
    }
    if let Some(k) = parse_st_usize_allow_zero(
        st,
        &[
            "altup_num_inputs",
            "gemma3n.altup_num_inputs",
            "gemma3n.altup.num_inputs",
        ],
    ) {
        recipe.altup_num_inputs = k;
    }
    if let Some(idx) = parse_st_usize_allow_zero(
        st,
        &[
            "altup_active_idx",
            "gemma3n.altup_active_idx",
            "gemma3n.altup.active_idx",
        ],
    ) {
        recipe.altup_active_idx = idx;
    }
    if let Some(clip) = parse_st_f32_raw(
        st,
        &[
            "altup_coef_clip",
            "gemma3n.altup_coef_clip",
            "gemma3n.altup.coef_clip",
        ],
    ) {
        recipe.altup_coef_clip = Some(clip);
    }
    if let Some(rank) = parse_st_usize_allow_zero(
        st,
        &["laurel_rank", "gemma3n.laurel_rank", "gemma3n.laurel.rank"],
    ) {
        recipe.laurel_rank = rank;
    }
    if let Some(z) = parse_st_f32_raw(
        st,
        &[
            "activation_sparsity_std",
            "gemma3n.activation_sparsity_std",
            "gemma3n.activation_sparsity.std_multiplier",
        ],
    ) {
        recipe.activation_sparsity_std = Some(z);
    }
    if let Some(pd) = parse_st_usize(
        st,
        &[
            "ple_dim",
            "hidden_size_per_layer_input",
            "embedding_length_per_layer_input",
            "per_layer_embedding_length",
            "gemma3n.ple_dim",
            "gemma3n.embedding_length_per_layer_input",
        ],
    ) {
        recipe.ple_dim = Some(pd);
    }
}

fn decode_matrix_f32_strict(
    view: &TensorView<'_>,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, K3Error> {
    if rows == 0 || cols == 0 {
        return Err(tensor_bounds_err(view, "matrix dimensions must be > 0"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| tensor_bounds_err(view, "matrix element count overflowed usize"))?;
    if view.num_elements() != expected {
        return Err(tensor_bounds_err(
            view,
            format!(
                "matrix element count {} != {rows} * {cols}",
                view.num_elements()
            ),
        ));
    }
    let mut out = vec![0.0_f32; expected];
    let blk = view.quant().block_elements().max(1);
    if cols % blk != 0 {
        return Err(tensor_bounds_err(
            view,
            format!("matrix col width ({cols}) not divisible by block size {blk}"),
        ));
    }
    for r in 0..rows {
        dequantize_token_row(view, r, &mut out[r * cols..(r + 1) * cols])?;
    }
    ensure_finite(&out, view.name())?;
    Ok(out)
}

struct AltUpLayerParams {
    predict_coefs: Vec<f32>,
    correct_coefs: Vec<f32>,
    correct_scale: Option<Vec<f32>>,
}

fn compute_altup_layer_params(
    layer: usize,
    active_tok: &[f32],
    altup: AltUpConfig,
    rms_eps: f32,
    norm_mode: RmsNormMode,
    weights: &dyn ModelWeights,
) -> Result<AltUpLayerParams, K3Error> {
    let k = altup.num_inputs;
    let hidden_dim = active_tok.len();
    let predict_view = lookup_layer_tensor(
        weights,
        layer,
        "altup_predict_coef.weight",
        ALTUP_PREDICT_COEF_HF,
    )?;
    let correct_view = lookup_layer_tensor(
        weights,
        layer,
        "altup_correct_coef.weight",
        ALTUP_CORRECT_COEF_HF,
    )?;
    let router_opt =
        try_lookup_layer_tensor(weights, layer, "altup_router.weight", ALTUP_ROUTER_HF)?;

    let modalities = if let Some(router_view) = router_opt {
        let router_view = validate_2d_matvec_view(router_view, GEMMA3N_ARCH, hidden_dim, k)?;
        let mut normed = vec![0.0_f32; hidden_dim];
        if let Some(rn) = try_lookup_layer_tensor(
            weights,
            layer,
            "altup_router_norm.weight",
            ALTUP_ROUTER_NORM_HF,
        )? {
            let rn_w = decode_1d_f32_strict(&rn, GEMMA3N_ARCH, hidden_dim)?;
            apply_norm_with_mode(&mut normed, active_tok, &rn_w, rms_eps, norm_mode)?;
        } else {
            apply_scale_free_rmsnorm_vec(&mut normed, active_tok, rms_eps)?;
        }
        let mut m = vec![0.0_f32; k];
        matvec_any(&mut m, &router_view, &normed)?;
        for v in &mut m {
            *v = v.tanh();
        }
        ensure_finite(&m, "altup_modalities")?;
        Some(m)
    } else {
        None
    };

    let predict_coefs = if predict_view.num_elements() == k * k {
        decode_matrix_f32_strict(&predict_view, k, k)?
    } else if let Some(ref mods) = modalities {
        let p_view = validate_2d_matvec_view(predict_view, GEMMA3N_ARCH, k, k * k)?;
        let mut out = vec![0.0_f32; k * k];
        matvec_any(&mut out, &p_view, mods)?;
        ensure_finite(&out, "altup_predict_coefs")?;
        out
    } else {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!("layer {layer} dynamic altup_predict_coef requires altup_router.weight"),
        ));
    };

    let correct_coefs = if correct_view.num_elements() == k {
        decode_1d_f32_strict(&correct_view, GEMMA3N_ARCH, k)?
    } else if let Some(ref mods) = modalities {
        let c_view = validate_2d_matvec_view(correct_view, GEMMA3N_ARCH, k, k)?;
        let mut out = vec![0.0_f32; k];
        matvec_any(&mut out, &c_view, mods)?;
        ensure_finite(&out, "altup_correct_coefs")?;
        out
    } else {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!("layer {layer} dynamic altup_correct_coef requires altup_router.weight"),
        ));
    };

    let correct_scale = match try_lookup_layer_tensor(
        weights,
        layer,
        "altup_correct_scale.weight",
        ALTUP_CORRECT_SCALE_HF,
    )? {
        Some(view) => Some(decode_1d_f32_strict(&view, GEMMA3N_ARCH, hidden_dim)?),
        None => None,
    };

    Ok(AltUpLayerParams {
        predict_coefs,
        correct_coefs,
        correct_scale,
    })
}

fn validate_altup_layer_weights(
    layer: usize,
    hidden_dim: usize,
    altup: AltUpConfig,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let k = altup.num_inputs;
    if k <= 1 {
        return Ok(());
    }
    let predict_view = lookup_layer_tensor(
        weights,
        layer,
        "altup_predict_coef.weight",
        ALTUP_PREDICT_COEF_HF,
    )?;
    let correct_view = lookup_layer_tensor(
        weights,
        layer,
        "altup_correct_coef.weight",
        ALTUP_CORRECT_COEF_HF,
    )?;
    let has_router =
        match try_lookup_layer_tensor(weights, layer, "altup_router.weight", ALTUP_ROUTER_HF)? {
            Some(router) => {
                let _ = validate_2d_matvec_view(router, GEMMA3N_ARCH, hidden_dim, k)?;
                true
            }
            None => false,
        };
    if let Some(rn) = try_lookup_layer_tensor(
        weights,
        layer,
        "altup_router_norm.weight",
        ALTUP_ROUTER_NORM_HF,
    )? {
        let _ = decode_1d_f32_strict(&rn, GEMMA3N_ARCH, hidden_dim)?;
    }
    if predict_view.num_elements() == k * k {
        let _ = decode_matrix_f32_strict(&predict_view, k, k)?;
    } else if has_router {
        let _ = validate_2d_matvec_view(predict_view, GEMMA3N_ARCH, k, k * k)?;
    } else {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!("layer {layer} altup_predict_coef shape mismatch without router"),
        ));
    }
    if correct_view.num_elements() == k {
        let _ = decode_1d_f32_strict(&correct_view, GEMMA3N_ARCH, k)?;
    } else if has_router {
        let _ = validate_2d_matvec_view(correct_view, GEMMA3N_ARCH, k, k)?;
    } else {
        return Err(capability_err(
            GEMMA3N_ARCH,
            format!("layer {layer} altup_correct_coef shape mismatch without router"),
        ));
    }
    if let Some(scale) = try_lookup_layer_tensor(
        weights,
        layer,
        "altup_correct_scale.weight",
        ALTUP_CORRECT_SCALE_HF,
    )? {
        let _ = decode_1d_f32_strict(&scale, GEMMA3N_ARCH, hidden_dim)?;
    }
    Ok(())
}

fn validate_laurel_layer_weights(
    layer: usize,
    hidden_dim: usize,
    laurel_rank: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if laurel_rank == 0 {
        return Ok(());
    }
    let left = lookup_layer_tensor(weights, layer, "laurel_left.weight", LAUREL_LEFT_HF)?;
    let right = lookup_layer_tensor(weights, layer, "laurel_right.weight", LAUREL_RIGHT_HF)?;
    let _ = validate_2d_matvec_view(left, GEMMA3N_ARCH, hidden_dim, laurel_rank)?;
    let _ = validate_2d_matvec_view(right, GEMMA3N_ARCH, laurel_rank, hidden_dim)?;
    if let Some(w_view) =
        try_lookup_layer_tensor(weights, layer, "laurel_weight.weight", LAUREL_WEIGHT_HF)?
    {
        if w_view.num_elements() != 1 && w_view.num_elements() != hidden_dim {
            return Err(capability_err(
                GEMMA3N_ARCH,
                format!(
                    "layer {layer} laurel_weight len ({}) must be 1 or hidden_dim ({hidden_dim})",
                    w_view.num_elements()
                ),
            ));
        }
        let _ = decode_1d_f32_strict(&w_view, GEMMA3N_ARCH, w_view.num_elements())?;
    }
    if let Some(pn_view) = try_lookup_layer_tensor(
        weights,
        layer,
        "laurel_post_norm.weight",
        LAUREL_POST_NORM_HF,
    )? {
        let _ = decode_1d_f32_strict(&pn_view, GEMMA3N_ARCH, hidden_dim)?;
    }
    Ok(())
}

fn validate_gemma3n_layer_weights(
    recipe: &Gemma3nRecipe,
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let phys_ffn = recipe.layer_physical_ffn_dim(layer);
    let _ = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "attn_norm.weight",
        &["input_layernorm.weight"],
        cfg.hidden_dim,
    )?;
    let _ = load_attention_views(cfg, layer, weights)?;
    let _ = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "attn_q_norm.weight",
        &["self_attn.q_norm.weight"],
        head_dim,
    )?;
    if cfg.has_kv(layer) {
        let _ = require_layer_1d_f32(
            weights,
            GEMMA3N_ARCH,
            layer,
            "attn_k_norm.weight",
            &["self_attn.k_norm.weight"],
            head_dim,
        )?;
    }
    let _ = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_norm.weight",
        &["pre_feedforward_layernorm.weight"],
        cfg.hidden_dim,
    )?;
    let _ = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_gate.weight",
        &["mlp.gate_proj.weight"],
        cfg.hidden_dim,
        phys_ffn,
    )?;
    let _ = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_up.weight",
        &["mlp.up_proj.weight"],
        cfg.hidden_dim,
        phys_ffn,
    )?;
    let _ = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_down.weight",
        &["mlp.down_proj.weight"],
        phys_ffn,
        cfg.hidden_dim,
    )?;
    validate_altup_layer_weights(layer, cfg.hidden_dim, recipe.altup_config(), weights)?;
    validate_laurel_layer_weights(layer, cfg.hidden_dim, recipe.laurel_rank, weights)?;
    if let Some(ple_dim) = cfg.ple_dim {
        let ple_embd = lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?;
        let _ = ple_token_byte_range(&ple_embd, ple_dim, layer, 0)?;
        let _ = require_layer_2d_matvec(
            weights,
            GEMMA3N_ARCH,
            layer,
            "per_layer_inp_gate.weight",
            &["inp_gate.weight", "per_layer_input_gate.weight"],
            cfg.hidden_dim,
            ple_dim,
        )?;
        let _ = require_layer_2d_matvec(
            weights,
            GEMMA3N_ARCH,
            layer,
            "per_layer_proj.weight",
            &["proj.weight", "per_layer_projection.weight"],
            ple_dim,
            cfg.hidden_dim,
        )?;
        let _ = require_layer_1d_f32(
            weights,
            GEMMA3N_ARCH,
            layer,
            "per_layer_post_norm.weight",
            &["post_norm.weight", "post_per_layer_input_norm.weight"],
            cfg.hidden_dim,
        )?;
    }
    Ok(())
}

fn validate_gemma3n_model_weights(
    recipe: &Gemma3nRecipe,
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    recipe.validate_config()?;
    for desc in metadata.tensors() {
        if !recipe.supports_quant(desc.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                metadata.architecture(),
                desc.name(),
                desc.quant(),
            ));
        }
    }
    if weights.tensor_count() == 0 {
        return Ok(());
    }
    let cfg = recipe.layer_config_unchecked();
    let embd = lookup_tensor_aliases(weights, TOKEN_EMBD_ALIASES)?;
    let _ = validate_2d_matvec_view(embd, GEMMA3N_ARCH, cfg.hidden_dim, recipe.vocab_size.max(1))?;
    let _ = require_1d_f32(weights, GEMMA3N_ARCH, OUTPUT_NORM_ALIASES, cfg.hidden_dim)?;
    if let Some(head) = try_lookup_tensor_aliases(weights, OUTPUT_HEAD_ALIASES)? {
        let _ =
            validate_2d_matvec_view(head, GEMMA3N_ARCH, cfg.hidden_dim, recipe.vocab_size.max(1))?;
    }
    if let Some(ple_dim) = cfg.ple_dim
        && let Some(mp) = try_lookup_tensor_aliases(weights, PLE_MODEL_PROJ_ALIASES)?
    {
        let _ =
            validate_2d_matvec_view(mp, GEMMA3N_ARCH, cfg.hidden_dim, ple_dim * cfg.num_layers)?;
        let pn = lookup_tensor_aliases(weights, PLE_PROJ_NORM_ALIASES)?;
        let _ = decode_1d_f32_strict(&pn, GEMMA3N_ARCH, ple_dim)?;
    }
    for layer in 0..cfg.num_layers {
        validate_gemma3n_layer_weights(recipe, &cfg, layer, weights)?;
    }
    Ok(())
}

fn apply_qk_norm_and_rope(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    start_pos: usize,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let n_heads_q = cfg.layer_n_heads_q(layer);
    let n_heads_kv = cfg.layer_n_heads_kv(layer);
    let (rotary_dim, inv_freq) = precompute_layer_rope_inv_freq(cfg, layer, None)?;
    let q_norm_w = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "attn_q_norm.weight",
        &["self_attn.q_norm.weight"],
        head_dim,
    )?;
    let mut head_tmp = vec![0.0_f32; head_dim];
    for head in q.chunks_exact_mut(head_dim) {
        apply_norm_with_mode(&mut head_tmp, head, &q_norm_w, cfg.rms_eps, cfg.norm_mode)?;
        head.copy_from_slice(&head_tmp);
    }
    if cfg.has_kv(layer) {
        let k_norm_w = require_layer_1d_f32(
            weights,
            GEMMA3N_ARCH,
            layer,
            "attn_k_norm.weight",
            &["self_attn.k_norm.weight"],
            head_dim,
        )?;
        for head in k.chunks_exact_mut(head_dim) {
            apply_norm_with_mode(&mut head_tmp, head, &k_norm_w, cfg.rms_eps, cfg.norm_mode)?;
            head.copy_from_slice(&head_tmp);
        }
        apply_scale_free_rmsnorm_heads_inplace(v, head_dim, cfg.rms_eps)?;
        for (offset, tok) in k.chunks_exact_mut(n_heads_kv * head_dim).enumerate() {
            apply_rope_with_inv_freq_and_layout(
                tok,
                head_dim,
                rotary_dim,
                RopeType::NeoX,
                start_pos + offset,
                &inv_freq,
            )?;
        }
    }
    for (offset, tok) in q.chunks_exact_mut(n_heads_q * head_dim).enumerate() {
        apply_rope_with_inv_freq_and_layout(
            tok,
            head_dim,
            rotary_dim,
            RopeType::NeoX,
            start_pos + offset,
            &inv_freq,
        )?;
    }
    Ok(())
}

fn add_optional_post_norm_mode(
    hidden: &mut [f32],
    delta: &[f32],
    post_norm: Option<&[f32]>,
    hidden_dim: usize,
    eps: f32,
    mode: RmsNormMode,
) -> Result<(), K3Error> {
    if let Some(w) = post_norm {
        let mut tmp = vec![0.0_f32; hidden_dim];
        for (h_tok, d_tok) in hidden
            .chunks_exact_mut(hidden_dim)
            .zip(delta.chunks_exact(hidden_dim))
        {
            apply_norm_with_mode(&mut tmp, d_tok, w, eps, mode)?;
            for (h, &r) in h_tok.iter_mut().zip(tmp.iter()) {
                *h += r;
            }
        }
    } else {
        for (h, &r) in hidden.iter_mut().zip(delta.iter()) {
            *h += r;
        }
    }
    Ok(())
}

fn run_gemma3n_laurel_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    laurel_rank: usize,
    attn_norm: &[f32],
    active_hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if laurel_rank == 0 {
        return Ok(());
    }
    let hidden_dim = cfg.hidden_dim;
    let left = lookup_layer_tensor(weights, layer, "laurel_left.weight", LAUREL_LEFT_HF)?;
    let right = lookup_layer_tensor(weights, layer, "laurel_right.weight", LAUREL_RIGHT_HF)?;
    let res_w =
        match try_lookup_layer_tensor(weights, layer, "laurel_weight.weight", LAUREL_WEIGHT_HF)? {
            Some(v) => Some(decode_1d_f32_strict(&v, GEMMA3N_ARCH, v.num_elements())?),
            None => None,
        };
    let post_norm = match try_lookup_layer_tensor(
        weights,
        layer,
        "laurel_post_norm.weight",
        LAUREL_POST_NORM_HF,
    )? {
        Some(v) => Some(decode_1d_f32_strict(&v, GEMMA3N_ARCH, hidden_dim)?),
        None => None,
    };
    let mut laurel_out = vec![0.0_f32; hidden_dim];
    let pn_arg = post_norm
        .as_deref()
        .map(|w| (w, cfg.rms_eps, cfg.norm_mode.is_unit_offset()));
    for (h_tok, x_tok) in active_hidden
        .chunks_exact_mut(hidden_dim)
        .zip(attn_norm.chunks_exact(hidden_dim))
    {
        apply_laurel_residual(
            &mut laurel_out,
            x_tok,
            &left,
            &right,
            res_w.as_deref(),
            pn_arg,
        )?;
        for ((h, &l_out), &x) in h_tok.iter_mut().zip(laurel_out.iter()).zip(x_tok.iter()) {
            *h += l_out - x;
        }
    }
    Ok(())
}

fn run_gemma3n_ple_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    ple_dim: usize,
    inputs: &[TokenInput<'_>],
    projected_layer_ple: Option<&[f32]>,
    active_hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let inp_gate = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "per_layer_inp_gate.weight",
        &["inp_gate.weight", "per_layer_input_gate.weight"],
        hidden_dim,
        ple_dim,
    )?;
    let proj = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "per_layer_proj.weight",
        &["proj.weight", "per_layer_projection.weight"],
        ple_dim,
        hidden_dim,
    )?;
    let post_norm = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "per_layer_post_norm.weight",
        &["post_norm.weight", "post_per_layer_input_norm.weight"],
        hidden_dim,
    )?;

    let mut prequant = PreQuantizedInput::new();
    let mut gate_out = vec![0.0_f32; m * ple_dim];
    let mut gated = vec![0.0_f32; m * ple_dim];
    let mut proj_out = vec![0.0_f32; m * hidden_dim];

    if let Some(ple_in) = projected_layer_ple {
        prequant.begin_batch(m, hidden_dim);
        matmul_prequant_any(&mut gate_out, &inp_gate, active_hidden, &mut prequant, m)?;
        geglu_f32(&mut gated, &gate_out, ple_in)?;
        prequant.begin_batch(m, ple_dim);
        matmul_prequant_any(&mut proj_out, &proj, &gated, &mut prequant, m)?;
        return add_optional_post_norm_mode(
            active_hidden,
            &proj_out,
            Some(&post_norm),
            hidden_dim,
            cfg.rms_eps,
            cfg.norm_mode,
        );
    }

    let ple_embd = lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?;
    let mut layer_ple = vec![0.0_f32; ple_dim];
    let mut normed = vec![0.0_f32; hidden_dim];
    for (t, &inp) in inputs.iter().enumerate() {
        let TokenInput::TokenId(tid) = inp else {
            continue;
        };
        let _ = lookup_gemma3n_ple_token_layer(&ple_embd, ple_dim, layer, tid, &mut layer_ple)?;
        let h_tok = &mut active_hidden[t * hidden_dim..(t + 1) * hidden_dim];
        prequant.begin_batch(1, hidden_dim);
        matmul_prequant_any(&mut gate_out[..ple_dim], &inp_gate, h_tok, &mut prequant, 1)?;
        geglu_f32(&mut gated[..ple_dim], &gate_out[..ple_dim], &layer_ple)?;
        prequant.begin_batch(1, ple_dim);
        matmul_prequant_any(
            &mut proj_out[..hidden_dim],
            &proj,
            &gated[..ple_dim],
            &mut prequant,
            1,
        )?;
        apply_norm_with_mode(
            &mut normed,
            &proj_out[..hidden_dim],
            &post_norm,
            cfg.rms_eps,
            cfg.norm_mode,
        )?;
        for (h, &delta) in h_tok.iter_mut().zip(normed.iter()) {
            *h += delta;
        }
    }
    Ok(())
}

fn predict_altup_batch(
    layer: usize,
    altup: AltUpConfig,
    cfg: &GemmaLayerConfig<'_>,
    streams: &[f32],
    predicted: &mut [f32],
    active_hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<Vec<AltUpLayerParams>, K3Error> {
    let k = altup.num_inputs;
    let hidden_dim = cfg.hidden_dim;
    let m = active_hidden.len() / hidden_dim;
    if k <= 1 {
        active_hidden.copy_from_slice(streams);
        return Ok(Vec::new());
    }
    let mut tok_params = Vec::with_capacity(m);
    for t in 0..m {
        let off = t * k * hidden_dim;
        let tok_streams = &streams[off..off + k * hidden_dim];
        let active_tok =
            &tok_streams[altup.active_idx * hidden_dim..(altup.active_idx + 1) * hidden_dim];
        let params = compute_altup_layer_params(
            layer,
            active_tok,
            altup,
            cfg.rms_eps,
            cfg.norm_mode,
            weights,
        )?;
        apply_altup_predict(
            &mut predicted[off..off + k * hidden_dim],
            tok_streams,
            &params.predict_coefs,
            altup,
        )?;
        active_hidden[t * hidden_dim..(t + 1) * hidden_dim].copy_from_slice(
            &predicted
                [off + altup.active_idx * hidden_dim..off + (altup.active_idx + 1) * hidden_dim],
        );
        tok_params.push(params);
    }
    Ok(tok_params)
}

fn run_gemma3n_attn_block(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    start_pos: usize,
    attn_norm: &[f32],
    proj_out: &mut [f32],
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    let m = attn_norm.len() / hidden_dim;
    let head_dim = cfg.layer_head_dim(layer);
    let q_dim = cfg.layer_n_heads_q(layer) * head_dim;
    let kv_dim = cfg.layer_n_heads_kv(layer) * head_dim;
    let views = load_attention_views(cfg, layer, weights)?;
    let mut q = vec![0.0_f32; m * q_dim];
    let mut k_buf = vec![0.0_f32; m * kv_dim];
    let mut v_buf = vec![0.0_f32; m * kv_dim];
    let mut attn_out = vec![0.0_f32; m * q_dim];
    let mut scores_scratch = Vec::new();
    let mut prequant = PreQuantizedInput::new();

    prequant.begin_batch(m, hidden_dim);
    project_attention_qkv(
        &views,
        attn_norm,
        m,
        q_dim,
        kv_dim,
        &mut q,
        &mut k_buf,
        &mut v_buf,
        &mut prequant,
    )?;
    apply_qk_norm_and_rope(
        cfg, layer, start_pos, &mut q, &mut k_buf, &mut v_buf, weights,
    )?;
    compute_layer_kv_attention_batched(
        cfg,
        layer,
        start_pos,
        m,
        &q,
        &k_buf,
        &v_buf,
        &mut attn_out,
        kv_cache,
        &mut scores_scratch,
    )?;
    prequant.begin_batch(m, q_dim);
    matmul_prequant_any(proj_out, &views.o, &attn_out, &mut prequant, m)
}

fn run_gemma3n_ffn_block(
    recipe: &Gemma3nRecipe,
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    m: usize,
    active_hidden: &mut [f32],
    proj_out: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    let ffn_norm_w = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_norm.weight",
        &["pre_feedforward_layernorm.weight"],
        hidden_dim,
    )?;
    let mut ffn_norm = vec![0.0_f32; m * hidden_dim];
    norm_batch_with_mode(
        &mut ffn_norm,
        active_hidden,
        &ffn_norm_w,
        hidden_dim,
        cfg.rms_eps,
        cfg.norm_mode,
    )?;
    let phys_ffn = recipe.layer_physical_ffn_dim(layer);
    let active_ffn = recipe.layer_matformer_ffn_dim(layer);
    let ffn_gate = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_gate.weight",
        &["mlp.gate_proj.weight"],
        hidden_dim,
        phys_ffn,
    )?;
    let ffn_up = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_up.weight",
        &["mlp.up_proj.weight"],
        hidden_dim,
        phys_ffn,
    )?;
    let ffn_down = require_layer_2d_matvec(
        weights,
        GEMMA3N_ARCH,
        layer,
        "ffn_down.weight",
        &["mlp.down_proj.weight"],
        phys_ffn,
        hidden_dim,
    )?;
    compute_matformer_ffn_batch(
        proj_out,
        &ffn_norm,
        m,
        &ffn_gate,
        &ffn_up,
        &ffn_down,
        hidden_dim,
        phys_ffn,
        active_ffn,
        recipe.activation_sparsity_std,
    )?;
    let post_ffw_w = try_lookup_layer_tensor(
        weights,
        layer,
        "post_ffw_norm.weight",
        &["post_feedforward_layernorm.weight"],
    )?
    .map(|v| decode_1d_f32_strict(&v, GEMMA3N_ARCH, hidden_dim))
    .transpose()?;
    add_optional_post_norm_mode(
        active_hidden,
        proj_out,
        post_ffw_w.as_deref(),
        hidden_dim,
        cfg.rms_eps,
        cfg.norm_mode,
    )
}

fn correct_altup_batch(
    altup: AltUpConfig,
    hidden_dim: usize,
    tok_params: &[AltUpLayerParams],
    predicted: &[f32],
    active_hidden: &[f32],
    streams: &mut [f32],
) -> Result<(), K3Error> {
    let k = altup.num_inputs;
    if k <= 1 {
        streams.copy_from_slice(active_hidden);
        return Ok(());
    }
    for (t, params) in tok_params.iter().enumerate() {
        let off = t * k * hidden_dim;
        apply_altup_correct(
            &mut streams[off..off + k * hidden_dim],
            &predicted[off..off + k * hidden_dim],
            &active_hidden[t * hidden_dim..(t + 1) * hidden_dim],
            &params.correct_coefs,
            params.correct_scale.as_deref(),
            altup,
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "single Gemma 3n transformer block coordinates AltUp, attention, LAuReL, MatFormer FFN, and PLE"
)]
fn run_gemma3n_layer_batch(
    recipe: &Gemma3nRecipe,
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    inputs: &[TokenInput<'_>],
    start_pos: usize,
    projected_layer_ple: Option<&[f32]>,
    streams: &mut [f32],
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let altup = recipe.altup_config();
    let mut predicted = vec![0.0_f32; streams.len()];
    let mut active_hidden = vec![0.0_f32; m * hidden_dim];
    let tok_params = predict_altup_batch(
        layer,
        altup,
        cfg,
        streams,
        &mut predicted,
        &mut active_hidden,
        weights,
    )?;
    let attn_norm_w = require_layer_1d_f32(
        weights,
        GEMMA3N_ARCH,
        layer,
        "attn_norm.weight",
        &["input_layernorm.weight"],
        hidden_dim,
    )?;
    let mut attn_norm = vec![0.0_f32; m * hidden_dim];
    norm_batch_with_mode(
        &mut attn_norm,
        &active_hidden,
        &attn_norm_w,
        hidden_dim,
        cfg.rms_eps,
        cfg.norm_mode,
    )?;
    let mut proj_out = vec![0.0_f32; m * hidden_dim];
    run_gemma3n_attn_block(
        cfg,
        layer,
        start_pos,
        &attn_norm,
        &mut proj_out,
        kv_cache,
        weights,
    )?;
    let post_attn_w = try_lookup_layer_tensor(
        weights,
        layer,
        "post_attention_norm.weight",
        &["post_attention_layernorm.weight"],
    )?
    .map(|v| decode_1d_f32_strict(&v, GEMMA3N_ARCH, hidden_dim))
    .transpose()?;
    add_optional_post_norm_mode(
        &mut active_hidden,
        &proj_out,
        post_attn_w.as_deref(),
        hidden_dim,
        cfg.rms_eps,
        cfg.norm_mode,
    )?;
    run_gemma3n_laurel_batch(
        cfg,
        layer,
        recipe.laurel_rank,
        &attn_norm,
        &mut active_hidden,
        weights,
    )?;
    run_gemma3n_ffn_block(
        recipe,
        cfg,
        layer,
        m,
        &mut active_hidden,
        &mut proj_out,
        weights,
    )?;
    if let Some(ple_dim) = cfg.ple_dim {
        run_gemma3n_ple_batch(
            cfg,
            layer,
            ple_dim,
            inputs,
            projected_layer_ple,
            &mut active_hidden,
            weights,
        )?;
    }
    correct_altup_batch(
        altup,
        hidden_dim,
        &tok_params,
        &predicted,
        &active_hidden,
        streams,
    )
}

fn prepare_gemma3n_inputs_and_ple(
    cfg: &GemmaLayerConfig<'_>,
    inputs: &[TokenInput<'_>],
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Vec<f32>, bool), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let mut embedded = vec![0.0_f32; m * hidden_dim];
    let mut ple_token_ids = Vec::with_capacity(m);
    for (t, &inp) in inputs.iter().enumerate() {
        let dst = &mut embedded[t * hidden_dim..(t + 1) * hidden_dim];
        match inp {
            TokenInput::TokenId(tid) => {
                embed_token_hidden_into(GEMMA3N_ARCH, tid, dst, None, weights)?;
                ple_token_ids.push(tid);
            }
            TokenInput::SoftEmbed(embed) => {
                if embed.len() != hidden_dim {
                    return Err(missing_tensor_err(
                        "soft_prompt_embeds",
                        format!(
                            "soft_prompt embed_dim ({}) != hidden_dim ({hidden_dim})",
                            embed.len()
                        ),
                    ));
                }
                ensure_finite(embed, "soft_prompt_embeds")?;
                dst.copy_from_slice(embed);
                ple_token_ids.push(0);
            }
        }
    }

    let mut ple_buf = vec![0.0_f32; m * cfg.ple_dim.unwrap_or(0) * cfg.num_layers];
    let has_projected_ple = if let Some(ple_dim) = cfg.ple_dim
        && try_lookup_tensor_aliases(weights, PLE_MODEL_PROJ_ALIASES)?.is_some()
    {
        let proj_norm = require_1d_f32(weights, GEMMA3N_ARCH, PLE_PROJ_NORM_ALIASES, ple_dim)?;
        let mut prequant = PreQuantizedInput::new();
        let mut proj_tmp = Vec::new();
        let mut row_tmp = Vec::new();
        let ok = compute_projected_ple_inputs(
            cfg,
            &ple_token_ids,
            &embedded,
            Some(&proj_norm),
            None,
            None,
            &mut prequant,
            &mut proj_tmp,
            &mut row_tmp,
            &mut ple_buf,
            weights,
        )?;
        if ok {
            ensure_finite(&ple_buf, "gemma3n_projected_ple")?;
        }
        ok
    } else {
        false
    };
    Ok((embedded, ple_buf, has_projected_ple))
}

fn execute_gemma3n_chunk(
    recipe: &Gemma3nRecipe,
    inputs: &[TokenInput<'_>],
    start_pos: usize,
    kv_cache: &mut [f32],
    logits_out: Option<&mut [f32]>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let cfg = recipe.layer_config_unchecked();
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let k = recipe.altup_num_inputs;
    let (embedded, ple_buf, has_projected_ple) =
        prepare_gemma3n_inputs_and_ple(&cfg, inputs, weights)?;

    let mut streams = vec![0.0_f32; m * k * hidden_dim];
    for t in 0..m {
        let src = &embedded[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..k {
            let off = (t * k + s) * hidden_dim;
            streams[off..off + hidden_dim].copy_from_slice(src);
        }
    }

    for layer in 0..cfg.num_layers {
        let proj_slice = (has_projected_ple && cfg.ple_dim.is_some()).then(|| {
            let ple_dim = cfg.ple_dim.unwrap_or(0);
            &ple_buf[layer * m * ple_dim..(layer + 1) * m * ple_dim]
        });
        run_gemma3n_layer_batch(
            recipe,
            &cfg,
            layer,
            inputs,
            start_pos,
            proj_slice,
            &mut streams,
            kv_cache,
            weights,
        )?;
    }

    let last_off = ((m - 1) * k + recipe.altup_active_idx) * hidden_dim;
    let last_hidden = &streams[last_off..last_off + hidden_dim];
    ensure_finite(last_hidden, "gemma3n_final_hidden")?;

    if let Some(logits) = logits_out
        && !logits.is_empty()
    {
        let out_norm_w = require_1d_f32(weights, GEMMA3N_ARCH, OUTPUT_NORM_ALIASES, hidden_dim)?;
        let mut normed = vec![0.0_f32; hidden_dim];
        apply_norm_with_mode(
            &mut normed,
            last_hidden,
            &out_norm_w,
            cfg.rms_eps,
            cfg.norm_mode,
        )?;
        let head = match try_lookup_tensor_aliases(weights, OUTPUT_HEAD_ALIASES)? {
            Some(explicit) => explicit,
            None => lookup_tensor_aliases(weights, TOKEN_EMBD_ALIASES)?,
        };
        let head = validate_2d_matvec_view(head, GEMMA3N_ARCH, hidden_dim, logits.len())?;
        matvec_any(logits, &head, &normed)?;
        if let Some(cap) = cfg.final_logit_softcap {
            logit_softcap_tanh_inplace(logits, cap);
        }
        ensure_finite(logits, "gemma3n_logits")?;
    }
    Ok(())
}

impl ArchRecipe for Gemma3nRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_gemma_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        validate_gemma3n_model_weights(self, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let cfg = self.layer_config_unchecked();
        let (discrete_tokens, soft_prompt) = if let Some(forced) = ctx.jump_forward_tokens() {
            (forced.to_vec(), None)
        } else {
            let soft = validate_soft_prompt(&cfg, ctx)?;
            (ctx.prompt_tokens().to_vec(), soft)
        };
        let total_tokens = soft_prompt
            .map_or(0, |(_, n)| n)
            .checked_add(discrete_tokens.len())
            .ok_or(K3Error::ContextLengthExceeded {
                requested_tokens: usize::MAX,
                max_context_tokens: ctx.n_ctx(),
            })?;
        if total_tokens == 0 {
            return Err(capability_err(
                GEMMA3N_ARCH,
                "prefill_step requires non-empty prompt_tokens or soft_prompt_embeds",
            ));
        }
        let start_pos = ctx.position();
        let end_pos =
            start_pos
                .checked_add(total_tokens)
                .ok_or(K3Error::ContextLengthExceeded {
                    requested_tokens: usize::MAX,
                    max_context_tokens: ctx.n_ctx(),
                })?;
        if end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: ctx.n_ctx(),
            });
        }
        let _ = validate_kv_capacity(&cfg, ctx.kv_cache().len(), end_pos)?;
        let inputs = collect_prefill_inputs(&cfg, &discrete_tokens, soft_prompt);
        let compute_logits = ctx.compute_logits();
        let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let mut final_logits = (compute_logits && !logits_buf.is_empty()).then_some(logits_buf);
        let mut offset = 0usize;
        while offset < total_tokens {
            let chunk_len = (total_tokens - offset).min(PREFILL_CHUNK_TOKENS);
            let is_last = offset + chunk_len == total_tokens;
            execute_gemma3n_chunk(
                self,
                &inputs[offset..offset + chunk_len],
                start_pos + offset,
                kv_cache,
                if is_last { final_logits.take() } else { None },
                weights,
            )?;
            offset += chunk_len;
        }
        ctx.advance_position(total_tokens)?;
        Ok(())
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let cfg = self.layer_config_unchecked();
        let tok = ctx.decode_token().ok_or_else(|| {
            capability_err(
                GEMMA3N_ARCH,
                "decode_step called without a staged decode token",
            )
        })?;
        let pos = ctx.position();
        let end_pos = pos.checked_add(1).ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: ctx.n_ctx(),
        })?;
        if end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: ctx.n_ctx(),
            });
        }
        let _ = validate_kv_capacity(&cfg, ctx.kv_cache().len(), end_pos)?;
        let compute_logits = ctx.compute_logits();
        let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let logits = (compute_logits && !logits_buf.is_empty()).then_some(logits_buf);
        execute_gemma3n_chunk(
            self,
            &[TokenInput::TokenId(tok)],
            pos,
            kv_cache,
            logits,
            weights,
        )?;
        ctx.advance_position(1)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use jero_core::gguf::test_helpers::write_gguf_value;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{
        ArchRecipe, ExecutionContext, GGUF_MAGIC, GGUF_VERSION_V3, GgufArray, GgufFile, GgufValue,
        K3Error, ModelWeights, QuantType, SafeTensorsFile, TensorView, align_up,
    };

    use super::{
        AltUpConfig, Gemma3nRecipe, MatFormerFfnSlice, PleAccessClass, apply_altup_correct,
        apply_altup_predict, apply_gaussian_sparsity_inplace, apply_laurel_residual,
        classify_ple_tensor_access, compute_matformer_ffn_batch, lookup_gemma3n_ple_token_layer,
        ple_token_byte_range,
    };

    struct OwnedTensor {
        quant: QuantType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct MapWeights {
        tensors: BTreeMap<String, OwnedTensor>,
    }

    impl MapWeights {
        fn new() -> Self {
            Self {
                tensors: BTreeMap::new(),
            }
        }

        fn insert_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.tensors.insert(
                name.to_owned(),
                OwnedTensor {
                    quant: QuantType::F32,
                    shape: shape.to_vec(),
                    bytes,
                },
            );
        }

        fn insert_raw(&mut self, name: &str, quant: QuantType, shape: &[usize], bytes: Vec<u8>) {
            self.tensors.insert(
                name.to_owned(),
                OwnedTensor {
                    quant,
                    shape: shape.to_vec(),
                    bytes,
                },
            );
        }
    }

    impl ModelWeights for MapWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let (stored, entry) =
                self.tensors
                    .get_key_value(name)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: 0,
                        reason: "tensor missing".to_owned(),
                    })?;
            TensorView::from_bytes(stored, entry.quant, &entry.shape, 0, &entry.bytes)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.tensors.contains_key(name)
        }

        fn tensor_count(&self) -> usize {
            self.tensors.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.tensors.values().map(|t| t.bytes.len()).sum()
        }
    }

    fn encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_q8_0(rows: &[Vec<i8>], scale_f16: u16) -> Vec<u8> {
        let mut out = Vec::new();
        for row in rows {
            assert_eq!(row.len() % 32, 0);
            for block in row.chunks_exact(32) {
                out.extend_from_slice(&scale_f16.to_le_bytes());
                for &q in block {
                    out.push(q.to_ne_bytes()[0]);
                }
            }
        }
        out
    }

    fn build_gguf_bytes(kv: &[(&str, GgufValue<'_>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());
        buf.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            write_gguf_value(&mut buf, v);
        }
        let aligned = align_up(buf.len(), 32);
        buf.resize(aligned, 0);
        buf
    }

    fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small test index")]
                let raw = (((i * 7 + seed * 13) % 19) as f32) - 9.0;
                raw * scale
            })
            .collect()
    }

    fn assert_close(lhs: &[f32], rhs: &[f32], tol: f32, label: &str) {
        assert_eq!(lhs.len(), rhs.len(), "{label}: len mismatch");
        for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{idx}]: {a} vs {b} (diff {})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn gemma3n_gguf_and_safetensors_hydration() {
        let gguf_bytes = build_gguf_bytes(&[
            ("general.architecture", GgufValue::String("gemma3n")),
            ("gemma3n.block_count", GgufValue::Uint32(6)),
            ("gemma3n.embedding_length", GgufValue::Uint32(64)),
            (
                "gemma3n.feed_forward_length",
                GgufValue::Array(GgufArray::Uint32(vec![128, 128, 128, 256, 256, 256])),
            ),
            (
                "gemma3n.matformer.feed_forward_length",
                GgufValue::Array(GgufArray::Uint32(vec![64, 64, 96, 128, 128, 192])),
            ),
            ("gemma3n.attention.head_count", GgufValue::Uint32(4)),
            ("gemma3n.attention.head_count_kv", GgufValue::Uint32(2)),
            ("gemma3n.attention.key_length", GgufValue::Uint32(16)),
            ("gemma3n.attention.sliding_window", GgufValue::Uint32(128)),
            (
                "gemma3n.attention.sliding_window_pattern",
                GgufValue::Array(GgufArray::Bool(vec![true, true, false])),
            ),
            ("gemma3n.attention.shared_kv_layers", GgufValue::Uint32(2)),
            ("gemma3n.altup.num_inputs", GgufValue::Uint32(4)),
            ("gemma3n.altup.active_idx", GgufValue::Uint32(1)),
            ("gemma3n.altup.coef_clip", GgufValue::Float32(64.0)),
            ("gemma3n.laurel.rank", GgufValue::Uint32(8)),
            ("gemma3n.activation_sparsity_std", GgufValue::Float32(1.25)),
            (
                "gemma3n.embedding_length_per_layer_input",
                GgufValue::Uint32(16),
            ),
            ("gemma3n.vocab_size", GgufValue::Uint32(512)),
        ]);
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse gemma3n gguf");
        let r = Gemma3nRecipe::from_gguf(&gguf).expect("hydrate gemma3n gguf");
        assert_eq!(r.architecture_id(), "gemma3n");
        assert_eq!(r.num_layers, 6);
        assert_eq!(r.hidden_dim, 64);
        assert_eq!(r.layer_physical_ffn_dim(0), 128);
        assert_eq!(r.layer_physical_ffn_dim(5), 256);
        assert_eq!(r.layer_matformer_ffn_dim(2), 96);
        assert_eq!(r.layer_matformer_ffn_dim(5), 192);
        assert_eq!(r.n_heads_q, 4);
        assert_eq!(r.n_heads_kv, 2);
        assert_eq!(r.head_dim, 16);
        assert_eq!(r.sliding_window, 128);
        assert!(r.is_swa_layer(0));
        assert!(r.is_global_layer(2));
        assert_eq!(r.shared_kv_layers, 2);
        assert_eq!(r.altup_num_inputs, 4);
        assert_eq!(r.altup_active_idx, 1);
        assert_eq!(r.altup_coef_clip, Some(64.0));
        assert_eq!(r.laurel_rank, 8);
        assert_eq!(r.activation_sparsity_std, Some(1.25));
        assert_eq!(r.ple_dim, Some(16));
        assert!(!r.use_unit_offset_norm);

        let st_meta = [
            ("model_type", "gemma3n"),
            ("hidden_size", "32"),
            ("num_hidden_layers", "4"),
            ("intermediate_size", "64"),
            ("matformer_ffn_dim", "48"),
            ("num_attention_heads", "4"),
            ("num_key_value_heads", "2"),
            ("head_dim", "8"),
            ("sliding_window", "64"),
            ("sliding_window_pattern", "[true, false]"),
            ("kv_shared_layers", "1"),
            ("altup_num_inputs", "3"),
            ("altup_active_idx", "2"),
            ("altup_coef_clip", "30.0"),
            ("laurel_rank", "4"),
            ("activation_sparsity_std", "0.5"),
            ("hidden_size_per_layer_input", "12"),
        ];
        let st_bytes = create_synthetic_safetensors(&st_meta, &[]);
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse gemma3n safetensors");
        let rs = Gemma3nRecipe::from_safetensors(&st).expect("hydrate gemma3n safetensors");
        assert_eq!(rs.architecture_id(), "gemma3n");
        assert_eq!(rs.num_layers, 4);
        assert_eq!(rs.hidden_dim, 32);
        assert_eq!(rs.layer_physical_ffn_dim(0), 64);
        assert_eq!(rs.layer_matformer_ffn_dim(3), 48);
        assert_eq!(rs.shared_kv_layers, 1);
        assert_eq!(rs.altup_num_inputs, 3);
        assert_eq!(rs.altup_active_idx, 2);
        assert_eq!(rs.altup_coef_clip, Some(30.0));
        assert_eq!(rs.laurel_rank, 4);
        assert_eq!(rs.activation_sparsity_std, Some(0.5));
        assert_eq!(rs.ple_dim, Some(12));
        assert!(rs.use_unit_offset_norm);
    }

    fn f32_view<'a>(name: &'a str, shape: &'a [usize], bytes: &'a [u8]) -> TensorView<'a> {
        TensorView::from_bytes(name, QuantType::F32, shape, 0, bytes).expect("f32 view")
    }

    fn q8_view<'a>(name: &'a str, shape: &'a [usize], bytes: &'a [u8]) -> TensorView<'a> {
        TensorView::from_bytes(name, QuantType::Q8_0, shape, 0, bytes).expect("q8 view")
    }

    #[test]
    fn matformer_slicing_f32_gguf_and_safetensors_parity() {
        let (hidden, phys, active, m) = (4, 6, 4, 2);
        let inputs = pattern(m * hidden, 1, 0.25);
        let gate_full = pattern(phys * hidden, 2, 0.1);
        let up_full = pattern(phys * hidden, 3, 0.1);
        let down_full = pattern(hidden * phys, 4, 0.1);
        let mut down_small = Vec::with_capacity(hidden * active);
        for r in 0..hidden {
            down_small.extend_from_slice(&down_full[r * phys..r * phys + active]);
        }
        let gate_full_bytes = encode_f32(&gate_full);
        let up_full_bytes = encode_f32(&up_full);
        let down_full_bytes = encode_f32(&down_full);
        let gate_small_bytes = encode_f32(&gate_full[..active * hidden]);
        let up_small_bytes = encode_f32(&up_full[..active * hidden]);
        let down_small_bytes = encode_f32(&down_small);
        let full_in_shape = [hidden, phys];
        let full_down_shape = [phys, hidden];
        let small_in_shape = [hidden, active];
        let small_down_shape = [active, hidden];
        let gate_view = f32_view("gate", &full_in_shape, &gate_full_bytes);
        let up_view = f32_view("up", &full_in_shape, &up_full_bytes);
        let down_view = f32_view("down", &full_down_shape, &down_full_bytes);
        let sliced =
            MatFormerFfnSlice::from_views(gate_view, up_view, down_view, hidden, phys, active)
                .expect("zero-copy slice");
        assert_eq!(sliced.gate.shape(), [hidden, active]);
        assert_eq!(
            sliced.gate.as_bytes().as_ptr(),
            gate_view.as_bytes().as_ptr()
        );
        assert_eq!(
            sliced.down_row_byte_range(1).expect("row range"),
            (phys * 4, active * 4, active)
        );
        let mut out_sliced = vec![0.0_f32; m * hidden];
        let mut out_reference = vec![0.0_f32; m * hidden];
        let mut out_safetensors = vec![0.0_f32; m * hidden];
        compute_matformer_ffn_batch(
            &mut out_sliced,
            &inputs,
            m,
            &gate_view,
            &up_view,
            &down_view,
            hidden,
            phys,
            active,
            Some(0.25),
        )
        .expect("sliced ffn");
        let small_gate = f32_view("gs", &small_in_shape, &gate_small_bytes);
        let small_up = f32_view("us", &small_in_shape, &up_small_bytes);
        let small_down = f32_view("ds", &small_down_shape, &down_small_bytes);
        compute_matformer_ffn_batch(
            &mut out_reference,
            &inputs,
            m,
            &small_gate,
            &small_up,
            &small_down,
            hidden,
            active,
            active,
            Some(0.25),
        )
        .expect("small ffn");
        assert_close(&out_sliced, &out_reference, 1e-6, "matformer f32 gguf");
        let st_gate_shape = [phys, hidden];
        let st_down_shape = [hidden, phys];
        let st_gate = f32_view("stg", &st_gate_shape, &gate_full_bytes);
        let st_up = f32_view("stu", &st_gate_shape, &up_full_bytes);
        let st_down = f32_view("std", &st_down_shape, &down_full_bytes);
        compute_matformer_ffn_batch(
            &mut out_safetensors,
            &inputs,
            m,
            &st_gate,
            &st_up,
            &st_down,
            hidden,
            phys,
            active,
            Some(0.25),
        )
        .expect("safetensors sliced ffn");
        assert_close(&out_safetensors, &out_reference, 1e-6, "matformer f32 st");
    }

    #[test]
    fn matformer_slicing_q8_0_parity() {
        let (hidden, phys, active, scale_half) = (32, 64, 32, 0x3800_u16);
        let q_in = pattern(hidden, 9, 0.05);
        let make_rows = |rows, cols, mul, modulus, bias| -> Vec<Vec<i8>> {
            (0..rows)
                .map(|r| {
                    (0..cols)
                        .map(|c| i8::try_from((r * mul + c) % modulus).expect("i8") - bias)
                        .collect()
                })
                .collect()
        };
        let rows_g = make_rows(phys, hidden, 3, 11, 5);
        let rows_u = make_rows(phys, hidden, 5, 9, 4);
        let rows_d = make_rows(hidden, phys, 1, 7, 3);
        let rows_d_sm: Vec<Vec<i8>> = rows_d.iter().map(|row| row[..active].to_vec()).collect();
        let gate_full_bytes = encode_q8_0(&rows_g, scale_half);
        let up_full_bytes = encode_q8_0(&rows_u, scale_half);
        let down_full_bytes = encode_q8_0(&rows_d, scale_half);
        let gate_small_bytes = encode_q8_0(&rows_g[..active], scale_half);
        let up_small_bytes = encode_q8_0(&rows_u[..active], scale_half);
        let down_small_bytes = encode_q8_0(&rows_d_sm, scale_half);
        let full_in_shape = [hidden, phys];
        let full_down_shape = [phys, hidden];
        let small_in_shape = [hidden, active];
        let small_down_shape = [active, hidden];
        let mut out_sliced = vec![0.0_f32; hidden];
        let mut out_reference = vec![0.0_f32; hidden];
        let gate_view = q8_view("qg", &full_in_shape, &gate_full_bytes);
        let up_view = q8_view("qu", &full_in_shape, &up_full_bytes);
        let down_view = q8_view("qd", &full_down_shape, &down_full_bytes);
        compute_matformer_ffn_batch(
            &mut out_sliced,
            &q_in,
            1,
            &gate_view,
            &up_view,
            &down_view,
            hidden,
            phys,
            active,
            None,
        )
        .expect("q8 sliced");
        let small_gate = q8_view("qgs", &small_in_shape, &gate_small_bytes);
        let small_up = q8_view("qus", &small_in_shape, &up_small_bytes);
        let small_down = q8_view("qds", &small_down_shape, &down_small_bytes);
        compute_matformer_ffn_batch(
            &mut out_reference,
            &q_in,
            1,
            &small_gate,
            &small_up,
            &small_down,
            hidden,
            active,
            active,
            None,
        )
        .expect("q8 small");
        assert_close(&out_sliced, &out_reference, 1e-5, "matformer q8 parity");
    }

    #[test]
    fn ple_sparse_random_classification_and_token_row_only_lookup() {
        assert_eq!(
            classify_ple_tensor_access("per_layer_token_embd.weight"),
            PleAccessClass::SparseRandom
        );
        assert_eq!(
            classify_ple_tensor_access("model.language_model.embed_tokens_per_layer.weight"),
            PleAccessClass::SparseRandom
        );
        assert_eq!(
            classify_ple_tensor_access("blk.0.attn_q.weight"),
            PleAccessClass::SequentialDense
        );

        let ple_dim = 4;
        let num_layers = 2;
        let vocab = 4;
        let row_width = ple_dim * num_layers;
        // Fill unused token rows with NaN so any accidental full-table read fails loudly.
        let mut table = vec![f32::NAN; vocab * row_width];
        let target_tok = 2_u32;
        let expected_row = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let start = (target_tok as usize) * row_width;
        table[start..start + row_width].copy_from_slice(&expected_row);
        let bytes = encode_f32(&table);
        let shape = [row_width, vocab];
        let view = TensorView::from_bytes(
            "per_layer_token_embd.weight",
            QuantType::F32,
            &shape,
            0,
            &bytes,
        )
        .expect("ple view");

        let range = ple_token_byte_range(&view, ple_dim, 1, target_tok).expect("range");
        assert_eq!(range.access_class, PleAccessClass::SparseRandom);
        assert_eq!(range.byte_offset, (target_tok as usize) * row_width * 4);
        assert_eq!(range.byte_len, row_width * 4);
        assert_eq!(range.table_byte_len, vocab * row_width * 4);

        let mut layer1 = vec![0.0_f32; ple_dim];
        let _ = lookup_gemma3n_ple_token_layer(&view, ple_dim, 1, target_tok, &mut layer1)
            .expect("row-only lookup ignores NaNs in other rows");
        assert_close(&layer1, &[5.0, 6.0, 7.0, 8.0], 0.0, "ple layer 1 slice");

        // Reading a poisoned token row must fail closed.
        let mut bad = vec![0.0_f32; ple_dim];
        assert!(lookup_gemma3n_ple_token_layer(&view, ple_dim, 0, 0, &mut bad).is_err());
    }

    #[test]
    fn altup_predict_correct_clipping_and_invariants() {
        let cfg = AltUpConfig {
            num_inputs: 3,
            active_idx: 1,
            coef_clip: Some(2.0),
        };
        let hidden = 4;
        let streams = [
            1.0_f32, 2.0, 3.0, 4.0, // stream 0
            0.5, -0.5, 1.5, -1.5, // stream 1 (active)
            2.0, 0.0, -1.0, 1.0, // stream 2
        ];
        // Include out-of-range coefficients (10.0, -5.0) to verify symmetric clipping to [-2.0, 2.0].
        let coefs = [10.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -5.0];
        let mut pred = vec![0.0_f32; streams.len()];
        apply_altup_predict(&mut pred, &streams, &coefs, cfg).expect("predict");
        assert_close(
            &pred[..hidden],
            &[2.0, 4.0, 6.0, 8.0],
            1e-6,
            "clipped stream 0",
        );
        assert_close(
            &pred[hidden..2 * hidden],
            &streams[hidden..2 * hidden],
            1e-6,
            "active identity",
        );
        assert_close(
            &pred[2 * hidden..],
            &[-4.0, 0.0, 2.0, -2.0],
            1e-6,
            "clipped stream 2",
        );

        // Zero innovation leaves inactive streams unchanged.
        let mut corrected = vec![0.0_f32; streams.len()];
        let active_pred = pred[hidden..2 * hidden].to_vec();
        apply_altup_correct(
            &mut corrected,
            &pred,
            &active_pred,
            &[99.0, 0.0, -99.0],
            None,
            cfg,
        )
        .expect("correct zero innovation");
        assert_close(&corrected, &pred, 1e-6, "zero innovation invariant");

        // Non-zero innovation updates inactive streams with clipped coefs.
        let activated = [1.5_f32, 0.5, 2.5, -0.5]; // innovation = +1.0 everywhere
        let scale = [1.0_f32, 2.0, 0.5, 1.0];
        apply_altup_correct(
            &mut corrected,
            &pred,
            &activated,
            &[10.0, 0.5, -10.0],
            Some(&scale),
            cfg,
        )
        .expect("correct innovation");
        assert_close(
            &corrected[hidden..2 * hidden],
            &activated,
            1e-6,
            "active replaced",
        );
        assert_close(
            &corrected[..hidden],
            &[4.0, 8.0, 7.0, 10.0],
            1e-6,
            "stream 0 corrected",
        );
        assert_close(
            &corrected[2 * hidden..],
            &[-6.0, -4.0, 1.0, -4.0],
            1e-6,
            "stream 2 corrected",
        );
    }

    #[test]
    fn laurel_residual_and_gaussian_sparsity_math() {
        let hidden = 4;
        let rank = 2;
        let input = [1.0_f32, -2.0, 0.5, 1.5];
        let left_b = encode_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]); // picks [x0, x1]
        let right_b = encode_f32(&[
            1.0, 0.0, // row 0 -> x0
            0.0, 1.0, // row 1 -> x1
            1.0, 1.0, // row 2 -> x0 + x1
            0.5, -0.5, // row 3 -> 0.5*(x0 - x1)
        ]);
        let l_shape = [hidden, rank];
        let r_shape = [rank, hidden];
        let left =
            TensorView::from_bytes("left", QuantType::F32, &l_shape, 0, &left_b).expect("left");
        let right =
            TensorView::from_bytes("right", QuantType::F32, &r_shape, 0, &right_b).expect("right");

        let mut out_zero = vec![0.0_f32; hidden];
        apply_laurel_residual(&mut out_zero, &input, &left, &right, Some(&[0.0]), None)
            .expect("zero weight laurel");
        assert_close(&out_zero, &input, 1e-6, "laurel zero weight identity");

        let mut out = vec![0.0_f32; hidden];
        apply_laurel_residual(&mut out, &input, &left, &right, Some(&[0.5]), None)
            .expect("weighted laurel");
        // low = [1.0, -2.0], proj = [1.0, -2.0, -1.0, 1.5]
        assert_close(
            &out,
            &[1.5, -3.0, 0.0, 2.25],
            1e-6,
            "laurel weighted residual",
        );

        let mut vals = [-2.0_f32, 0.0, 0.0, 2.0, 4.0];
        // mean = 0.8, var = ((7.84 + 0.64 + 0.64 + 1.44 + 10.24) / 5) = 4.16, std = 2.0396
        let zeroed = apply_gaussian_sparsity_inplace(&mut vals, 0.5).expect("sparsity");
        assert_eq!(zeroed, 3);
        assert_close(
            &vals,
            &[0.0, 0.0, 0.0, 2.0, 4.0],
            1e-6,
            "gaussian threshold mask",
        );

        // Constant vector (sigma == 0) is preserved because threshold == mu.
        let mut constant = [3.0_f32, 3.0, 3.0, 3.0];
        assert_eq!(
            apply_gaussian_sparsity_inplace(&mut constant, 2.0).expect("const"),
            0
        );
        assert_close(&constant, &[3.0, 3.0, 3.0, 3.0], 0.0, "constant preserved");
    }

    fn insert_tiny_layer_extras(recipe: &Gemma3nRecipe, layer: usize, weights: &mut MapWeights) {
        let hidden = recipe.hidden_dim;
        let ple_dim = recipe.ple_dim.expect("fixture sets ple_dim");
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        if recipe.altup_num_inputs > 1 {
            let streams_k = recipe.altup_num_inputs;
            let mut predict_coefs = vec![0.0_f32; streams_k * streams_k];
            for i in 0..streams_k {
                predict_coefs[i * streams_k + i] = 0.8;
                predict_coefs[i * streams_k + ((i + 1) % streams_k)] = 0.2;
            }
            weights.insert_f32(
                &name("altup_predict_coef.weight"),
                &[streams_k, streams_k],
                &predict_coefs,
            );
            weights.insert_f32(
                &name("altup_correct_coef.weight"),
                &[streams_k],
                &vec![0.25; streams_k],
            );
        }
        if recipe.laurel_rank > 0 {
            let rank = recipe.laurel_rank;
            weights.insert_f32(
                &name("laurel_left.weight"),
                &[hidden, rank],
                &pattern(rank * hidden, 80 + layer, 0.05),
            );
            weights.insert_f32(
                &name("laurel_right.weight"),
                &[rank, hidden],
                &pattern(hidden * rank, 90 + layer, 0.05),
            );
            weights.insert_f32(&name("laurel_weight.weight"), &[1], &[0.3]);
        }
        weights.insert_f32(
            &name("per_layer_inp_gate.weight"),
            &[hidden, ple_dim],
            &pattern(ple_dim * hidden, 100 + layer, 0.05),
        );
        weights.insert_f32(
            &name("per_layer_proj.weight"),
            &[ple_dim, hidden],
            &pattern(hidden * ple_dim, 110 + layer, 0.05),
        );
        weights.insert_f32(
            &name("per_layer_post_norm.weight"),
            &[hidden],
            &vec![0.05; hidden],
        );
    }

    fn insert_tiny_layer_weights(recipe: &Gemma3nRecipe, layer: usize, weights: &mut MapWeights) {
        let hidden = recipe.hidden_dim;
        let head_dim = recipe.head_dim;
        let q_dim = recipe.n_heads_q * head_dim;
        let kv_dim = recipe.n_heads_kv * head_dim;
        let phys = recipe.layer_physical_ffn_dim(layer);
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        weights.insert_f32(&name("attn_norm.weight"), &[hidden], &vec![0.05; hidden]);
        weights.insert_f32(
            &name("attn_q.weight"),
            &[hidden, q_dim],
            &pattern(q_dim * hidden, 10 + layer, 0.06),
        );
        weights.insert_f32(
            &name("attn_q_norm.weight"),
            &[head_dim],
            &vec![0.1; head_dim],
        );
        if recipe.has_kv(layer) {
            weights.insert_f32(
                &name("attn_k.weight"),
                &[hidden, kv_dim],
                &pattern(kv_dim * hidden, 20 + layer, 0.06),
            );
            weights.insert_f32(
                &name("attn_v.weight"),
                &[hidden, kv_dim],
                &pattern(kv_dim * hidden, 30 + layer, 0.06),
            );
            weights.insert_f32(
                &name("attn_k_norm.weight"),
                &[head_dim],
                &vec![0.1; head_dim],
            );
        }
        weights.insert_f32(
            &name("attn_output.weight"),
            &[q_dim, hidden],
            &pattern(hidden * q_dim, 40 + layer, 0.06),
        );
        weights.insert_f32(&name("ffn_norm.weight"), &[hidden], &vec![0.05; hidden]);
        weights.insert_f32(
            &name("ffn_gate.weight"),
            &[hidden, phys],
            &pattern(phys * hidden, 50 + layer, 0.05),
        );
        weights.insert_f32(
            &name("ffn_up.weight"),
            &[hidden, phys],
            &pattern(phys * hidden, 60 + layer, 0.05),
        );
        weights.insert_f32(
            &name("ffn_down.weight"),
            &[phys, hidden],
            &pattern(hidden * phys, 70 + layer, 0.05),
        );
        insert_tiny_layer_extras(recipe, layer, weights);
    }

    fn build_tiny_gemma3n_fixture(recipe: &Gemma3nRecipe) -> MapWeights {
        let mut weights = MapWeights::new();
        let hidden = recipe.hidden_dim;
        let vocab = recipe.vocab_size;
        let ple_dim = recipe.ple_dim.expect("fixture sets ple_dim");

        weights.insert_f32(
            "token_embd.weight",
            &[hidden, vocab],
            &pattern(vocab * hidden, 1, 0.08),
        );
        weights.insert_f32("output_norm.weight", &[hidden], &vec![0.1; hidden]);
        weights.insert_f32(
            "output.weight",
            &[hidden, vocab],
            &pattern(vocab * hidden, 2, 0.07),
        );
        weights.insert_f32(
            "per_layer_token_embd.weight",
            &[ple_dim * recipe.num_layers, vocab],
            &pattern(vocab * ple_dim * recipe.num_layers, 3, 0.05),
        );
        weights.insert_f32(
            "per_layer_model_proj.weight",
            &[hidden, ple_dim * recipe.num_layers],
            &pattern(ple_dim * recipe.num_layers * hidden, 4, 0.04),
        );
        weights.insert_f32(
            "per_layer_proj_norm.weight",
            &[ple_dim],
            &vec![0.2; ple_dim],
        );
        for layer in 0..recipe.num_layers {
            insert_tiny_layer_weights(recipe, layer, &mut weights);
        }
        weights
    }

    #[test]
    fn gemma3n_prefill_and_decode_end_to_end_parity() {
        let recipe = Gemma3nRecipe {
            architecture: "gemma3n",
            num_layers: 3,
            hidden_dim: 8,
            ffn_dim: 12,
            ffn_dim_per_layer: Vec::new(),
            matformer_ffn_dim: Some(8),
            matformer_ffn_dim_per_layer: Vec::new(),
            n_heads_q: 2,
            n_heads_kv: 1,
            n_heads_q_per_layer: Vec::new(),
            n_heads_kv_per_layer: Vec::new(),
            head_dim: 4,
            vocab_size: 16,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 1_000_000.0,
            rope_scaling_factor_global: None,
            sliding_window: 4,
            sliding_window_pattern: vec![true, false, true],
            shared_kv_layers: 1,
            altup_num_inputs: 2,
            altup_active_idx: 0,
            altup_coef_clip: Some(10.0),
            laurel_rank: 2,
            activation_sparsity_std: Some(0.25),
            ple_dim: Some(4),
            use_unit_offset_norm: true,
            attn_scale: None,
            final_logit_softcap: Some(30.0),
        };
        let weights = build_tiny_gemma3n_fixture(&recipe);
        let dummy_meta_bytes = build_gguf_bytes(&[
            ("general.architecture", GgufValue::String("gemma3n")),
            ("gemma3n.block_count", GgufValue::Uint32(3)),
            ("gemma3n.embedding_length", GgufValue::Uint32(8)),
        ]);
        let gguf = GgufFile::parse(&dummy_meta_bytes).expect("meta");
        recipe
            .validate_model(gguf.metadata(), &weights)
            .expect("validate tiny gemma3n");

        let prompt = [1_u32, 3, 2];
        let kv_dim = recipe.n_heads_kv * recipe.head_dim;
        let max_ctx = 8;
        let kv_len = recipe.num_layers * 2 * max_ctx * kv_dim;

        let mut pf_logits = vec![0.0_f32; recipe.vocab_size];
        let mut pf_kv = vec![0.0_f32; kv_len];
        let mut pf_ctx =
            ExecutionContext::new(&prompt, max_ctx, &mut pf_logits, &mut pf_kv).expect("pf ctx");
        recipe.prefill_step(&mut pf_ctx, &weights).expect("prefill");
        assert_eq!(pf_ctx.position(), prompt.len());

        let mut dec_logits = vec![0.0_f32; recipe.vocab_size];
        let mut dec_kv = vec![0.0_f32; kv_len];
        let mut dec_ctx =
            ExecutionContext::new(&prompt[..1], max_ctx, &mut dec_logits, &mut dec_kv)
                .expect("dec ctx");
        recipe
            .prefill_step(&mut dec_ctx, &weights)
            .expect("prefill first token");
        for &tok in &prompt[1..] {
            dec_ctx.prepare_decode(tok).expect("prepare decode");
            recipe.decode_step(&mut dec_ctx, &weights).expect("decode");
        }
        assert_eq!(dec_ctx.position(), prompt.len());
        assert_close(
            &pf_logits,
            &dec_logits,
            1e-5,
            "gemma3n prefill vs decode parity",
        );
    }

    #[test]
    fn gemma3n_negative_validation_cases_fail_closed() {
        let mut bad_mf = Gemma3nRecipe::new();
        bad_mf.ffn_dim = 16;
        bad_mf.matformer_ffn_dim = Some(20);
        assert!(bad_mf.validate_config().is_err());

        let mut bad_altup = Gemma3nRecipe::new();
        bad_altup.altup_num_inputs = 3;
        bad_altup.altup_active_idx = 3;
        assert!(bad_altup.validate_config().is_err());

        let bad_sparsity = {
            let mut r = Gemma3nRecipe::new();
            r.activation_sparsity_std = Some(f32::NAN);
            r
        };
        assert!(bad_sparsity.validate_config().is_err());

        let mut bad_clip = Gemma3nRecipe::new();
        bad_clip.altup_coef_clip = Some(-1.0);
        assert!(bad_clip.validate_config().is_err());

        let bad_safetensors = create_synthetic_safetensors(
            &[
                ("model_type", "gemma3n"),
                ("hidden_size", "8"),
                ("num_hidden_layers", "2"),
                ("intermediate_size", "16"),
                ("matformer_ffn_dim", "32"),
                ("num_attention_heads", "2"),
                ("num_key_value_heads", "1"),
                ("head_dim", "4"),
            ],
            &[],
        );
        let st = SafeTensorsFile::parse(&bad_safetensors).expect("parse st");
        assert!(Gemma3nRecipe::from_safetensors(&st).is_err());

        // Non-finite inputs fail closed in AltUp, LAuReL, sparsity, and MatFormer.
        let cfg = AltUpConfig {
            num_inputs: 2,
            active_idx: 0,
            coef_clip: Some(5.0),
        };
        let mut out = [0.0_f32; 4];
        assert!(
            apply_altup_predict(
                &mut out,
                &[f32::NAN, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0],
                cfg
            )
            .is_err()
        );
        assert!(
            apply_altup_correct(
                &mut out,
                &[0.0; 4],
                &[f32::INFINITY, 0.0],
                &[0.5, 0.5],
                None,
                cfg
            )
            .is_err()
        );
        assert!(apply_gaussian_sparsity_inplace(&mut [1.0, f32::NAN], 1.0).is_err());
        assert!(apply_gaussian_sparsity_inplace(&mut [1.0, 2.0], -0.5).is_err());

        let mut bad_weights = MapWeights::new();
        bad_weights.insert_raw(
            "blk.0.ffn_gate.weight",
            QuantType::F32,
            &[4, 8],
            encode_f32(&[0.0; 32]),
        );
        let gv = bad_weights.tensor("blk.0.ffn_gate.weight").expect("gv");
        assert!(MatFormerFfnSlice::from_views(gv, gv, gv, 4, 8, 9).is_err());
    }
}
