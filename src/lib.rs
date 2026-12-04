//! `jero-arch-gemma`: Google Gemma 2, Gemma 3, `FunctionGemma`, and Gemma 4 architecture recipes
//! for the `SpacemiT` K3 platform.
//!
//! Implements [`ArchRecipe`] for Gemma 2, Gemma 3, `FunctionGemma`, and Gemma 4 topologies,
//! integrating:
//! - Unit-offset `(1.0 + w)` `RMSNorm` and per-head QK-normalization,
//! - `GeGLU` FFN activations and attention/final logit softcapping (`gemma2`),
//! - Interleaved local sliding-window cyclic KV rings and global full-context attention
//!   with dual `RoPE` frequencies (`10_000.0` local vs `1_000_000.0` global),
//! - Zero-copy quantized Gemma 4 Edge (`E2B`/`E4B`) Per-Layer Embeddings (`PLE`),
//! - Gemma-4-26B-A4B top-`k` Sparse `MoE` deterministic softmax routing,
//! - Strict fail-closed `ModelWeights` lookup across `GGUF` and `SafeTensors` naming (ADR-045), and
//! - Layer 0 `ExecutionContext::soft_prompt_embeds()` prefix conditioning for VLM pipelines.

#![deny(unsafe_op_in_unsafe_fn)]

mod cache;
mod weights;

#[cfg(test)]
mod tests;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
    SafeTensorsFile, TensorDescriptor, TensorView,
};
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, RopeScalingConfig, VectorKernel, apply_rope_inplace,
    dequantize_token_row, geglu_f32, gqa_causal_attention_prefill_f32, logit_softcap_tanh_inplace,
    rmsnorm_unit_offset,
};

use cache::{GemmaDecodeScratch, GemmaModelCache, get_or_build_model_cache};
pub use weights::matvec_any;
use weights::{
    OUTPUT_HEAD_ALIASES, OUTPUT_NORM_ALIASES, PLE_EMBD_ALIASES, TOKEN_EMBD_ALIASES, capability_err,
    embed_token_hidden_into, is_supported_gemma_quant, lookup_layer_tensor, lookup_tensor_aliases,
    matmul_any, matvec_prequant_any, missing_tensor_err, prepare_prequant_for_views,
    require_1d_f32, require_layer_1d_f32, require_layer_2d_matvec, tensor_bounds_err,
    try_lookup_layer_tensor, try_lookup_tensor_aliases, validate_2d_matvec_view,
};

/// Canonical crate identifier for this architecture recipe package.
pub const CRATE_NAME: &str = env!("CARGO_PKG_NAME");

/// Canonical SPDX license identifier for this architecture recipe package.
pub const CRATE_LICENSE: &str = "LGPL-3.0-only WITH LGPL-3.0-linking-exception";

/// Returns the crate description configured in `Cargo.toml`.
#[must_use]
pub const fn crate_description() -> &'static str {
    env!("CARGO_PKG_DESCRIPTION")
}

/// Expert weight views for a single Gemma 4 sparse Mixture-of-Experts (`MoE`) expert block.
#[derive(Debug, Clone)]
pub struct ExpertWeights<'a> {
    /// Gate projection weights (`ffn_gate_exps`).
    pub gate: TensorView<'a>,
    /// Up projection weights (`ffn_up_exps`).
    pub up: TensorView<'a>,
    /// Down projection weights (`ffn_down_exps`).
    pub down: TensorView<'a>,
}

/// Writes `(k_in, v_in)` at cyclic ring slot `pos % window_size` into a local sliding-window
/// layer buffer `[k_ring (window_size * kv_dim), v_ring (window_size * kv_dim)]` and returns
/// `(k_slice, v_slice, active_len)` bounded to `min(pos + 1, window_size)`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `window_size == 0`, `kv_dim == 0`,
/// `k_in.len() != kv_dim`, `v_in.len() != kv_dim`, buffer dimensions overflow `usize`,
/// or `layer_kv.len() < 2 * window_size * kv_dim`.
pub fn write_and_slice_sliding_kv<'a>(
    layer_kv: &'a mut [f32],
    pos: usize,
    window_size: usize,
    kv_dim: usize,
    k_in: &[f32],
    v_in: &[f32],
) -> Result<(&'a [f32], &'a [f32], usize), K3Error> {
    if window_size == 0 || kv_dim == 0 {
        return Err(missing_tensor_err(
            "kv_cache",
            format!("sliding window ({window_size}) and kv_dim ({kv_dim}) must be > 0"),
        ));
    }
    if k_in.len() != kv_dim || v_in.len() != kv_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: size_of_val(k_in),
            buffer_len: size_of_val(v_in),
            reason: format!(
                "k_in len ({}) and v_in len ({}) must equal kv_dim ({kv_dim})",
                k_in.len(),
                v_in.len()
            ),
        });
    }
    let ring_elems = window_size.checked_mul(kv_dim).ok_or_else(|| {
        missing_tensor_err("kv_cache", "sliding-window ring elements overflowed usize")
    })?;
    let required_elems = ring_elems.checked_mul(2).ok_or_else(|| {
        missing_tensor_err(
            "kv_cache",
            "sliding-window K/V ring length overflowed usize",
        )
    })?;
    if layer_kv.len() < required_elems {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: required_elems.saturating_mul(size_of::<f32>()),
            buffer_len: size_of_val(layer_kv),
            reason: format!(
                "layer_kv len {} < required {required_elems}",
                layer_kv.len()
            ),
        });
    }

    let slot = pos % window_size;
    let active_len = pos.saturating_add(1).min(window_size);
    let slot_start = slot * kv_dim;
    let slot_end = slot_start + kv_dim;

    let (k_ring, rest) = layer_kv.split_at_mut(ring_elems);
    let v_ring = &mut rest[..ring_elems];

    k_ring[slot_start..slot_end].copy_from_slice(k_in);
    v_ring[slot_start..slot_end].copy_from_slice(v_in);

    let active_elems = active_len * kv_dim;
    Ok((&k_ring[..active_elems], &v_ring[..active_elems], active_len))
}

fn infer_ple_row_width(
    ple_embd: &TensorView<'_>,
    ple_dim: usize,
    layer_idx: usize,
    token_idx: usize,
) -> Result<usize, K3Error> {
    let min_cols = layer_idx
        .checked_add(1)
        .and_then(|n| n.checked_mul(ple_dim))
        .ok_or_else(|| tensor_bounds_err(ple_embd, "PLE layer column offset overflowed usize"))?;
    let blk = ple_embd.quant().block_elements().max(1);
    let shape = ple_embd.shape();

    if shape.len() == 2 {
        let (d0, d1) = (shape[0], shape[1]);
        let d0_valid = d0 >= min_cols && d0 % ple_dim == 0 && d0 % blk == 0 && token_idx < d1;
        let d1_valid = d1 >= min_cols && d1 % ple_dim == 0 && d1 % blk == 0 && token_idx < d0;
        if d0_valid {
            return Ok(d0);
        }
        if d1_valid {
            return Ok(d1);
        }
    }

    let total_elems = ple_embd.num_elements();
    let max_rows = token_idx + 1;
    if total_elems >= min_cols && min_cols % blk == 0 && total_elems % min_cols == 0 {
        let rows = total_elems / min_cols;
        if token_idx < rows {
            return Ok(min_cols);
        }
    }
    if max_rows > 0 && total_elems % max_rows == 0 {
        let cols = total_elems / max_rows;
        if cols >= min_cols && cols % ple_dim == 0 && cols % blk == 0 {
            return Ok(cols);
        }
    }

    Err(tensor_bounds_err(
        ple_embd,
        format!(
            "cannot infer block-aligned PLE row width for shape {shape:?}, ple_dim={ple_dim}, layer={layer_idx}, token={token_idx}",
        ),
    ))
}

/// Applies a Gemma 4 Edge (`E2B`/`E4B`) Per-Layer Embedding (`PLE`) quantized token lookup,
/// `GeGLU` gated projection, and unit-offset `RMSNorm` residual addition in-place onto `hidden`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if tensor shapes, buffer bounds, norm weights, or slice
/// dimensions fail validation, or [`K3Error::CapabilityMismatch`] if an unsupported quantization
/// format is used.
#[expect(
    clippy::too_many_arguments,
    reason = "contract matches explicit PLE tensor inputs across jero-engine callers"
)]
pub fn apply_gemma4_ple_residual(
    hidden: &mut [f32],
    token_id: u32,
    layer_idx: usize,
    ple_embd: &TensorView<'_>,
    ple_inp_gate: &TensorView<'_>,
    ple_proj: &TensorView<'_>,
    ple_norm_weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 || ple_norm_weight.len() != hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "per_layer_norm".to_owned(),
            offset: 0,
            byte_len: size_of_val(ple_norm_weight),
            buffer_len: size_of_val(hidden),
            reason: format!(
                "PLE hidden_dim ({hidden_dim}) must be > 0 and match ple_norm_weight len ({})",
                ple_norm_weight.len()
            ),
        });
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(missing_tensor_err(
            "per_layer_norm",
            format!("invalid PLE RMSNorm epsilon: {eps}"),
        ));
    }
    for (idx, &w) in ple_norm_weight.iter().enumerate() {
        if !w.is_finite() {
            return Err(missing_tensor_err(
                "per_layer_norm",
                format!("non-finite PLE norm weight ({w}) at index {idx}"),
            ));
        }
    }
    if !is_supported_gemma_quant(ple_embd.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "gemma4",
            ple_embd.name(),
            ple_embd.quant(),
        ));
    }

    let gate_elems = ple_inp_gate.num_elements();
    if gate_elems == 0 || gate_elems % hidden_dim != 0 {
        return Err(tensor_bounds_err(
            ple_inp_gate,
            format!(
                "ple_inp_gate elements ({gate_elems}) must be a positive multiple of hidden_dim ({hidden_dim})"
            ),
        ));
    }
    let ple_dim = gate_elems / hidden_dim;
    let _ = validate_2d_matvec_view(*ple_inp_gate, "gemma4", hidden_dim, ple_dim)?;
    let _ = validate_2d_matvec_view(*ple_proj, "gemma4", ple_dim, hidden_dim)?;

    let token_idx = usize::try_from(token_id)
        .map_err(|_| tensor_bounds_err(ple_embd, "token_id exceeds usize range"))?;
    let row_width = infer_ple_row_width(ple_embd, ple_dim, layer_idx, token_idx)?;
    let mut full_row = vec![0.0_f32; row_width];
    dequantize_token_row(ple_embd, token_idx, &mut full_row)?;

    let layer_start = layer_idx * ple_dim;
    let layer_ple = &full_row[layer_start..layer_start + ple_dim];

    let mut gate_out = vec![0.0_f32; ple_dim];
    matvec_any(&mut gate_out, ple_inp_gate, hidden)?;

    let mut gated = vec![0.0_f32; ple_dim];
    geglu_f32(&mut gated, &gate_out, layer_ple)?;

    let mut proj_out = vec![0.0_f32; hidden_dim];
    matvec_any(&mut proj_out, ple_proj, &gated)?;

    let mut normed = vec![0.0_f32; hidden_dim];
    rmsnorm_unit_offset(&mut normed, &proj_out, ple_norm_weight, eps)?;

    for (h, &delta) in hidden.iter_mut().zip(normed.iter()) {
        *h += delta;
    }
    Ok(())
}

/// Selects the top-`k` experts deterministically from `router_logits` with ascending index
/// tie-breaking, returning `(expert_idx, gating_weight)` pairs.
///
/// When `normalize` is `true`, the selected top-`k` weights are renormalized to sum to `1.0`.
/// When `normalize` is `false`, raw full-router softmax probabilities are returned.
#[must_use]
pub fn select_top_k_experts(
    router_logits: &[f32],
    top_k: usize,
    normalize: bool,
) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let max_logit = router_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs = Vec::with_capacity(router_logits.len());
    let mut sum_exp = 0.0_f32;
    for &logit in router_logits {
        let e = if logit.is_finite() && max_logit.is_finite() {
            (logit - max_logit).exp()
        } else {
            0.0_f32
        };
        probs.push(e);
        sum_exp += e;
    }

    if sum_exp > 0.0_f32 && sum_exp.is_finite() {
        for p in &mut probs {
            *p /= sum_exp;
        }
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "expert count fits comfortably in f32"
        )]
        let uniform = 1.0_f32 / (router_logits.len() as f32);
        probs.fill(uniform);
    }

    let mut ranked: Vec<(usize, f32, f32)> = router_logits
        .iter()
        .copied()
        .zip(probs)
        .enumerate()
        .map(|(idx, (logit, prob))| {
            let finite_logit = if logit.is_finite() {
                logit
            } else {
                f32::NEG_INFINITY
            };
            (idx, finite_logit, prob)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(ranked.len());
    let mut selected: Vec<(usize, f32)> = ranked
        .into_iter()
        .take(k)
        .map(|(idx, _, prob)| (idx, prob))
        .collect();

    if normalize {
        let selected_sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        if selected_sum > 0.0_f32 && selected_sum.is_finite() {
            for (_, w) in &mut selected {
                *w /= selected_sum;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "top_k fits comfortably in f32")]
            let uniform = 1.0_f32 / (k as f32);
            for (_, w) in &mut selected {
                *w = uniform;
            }
        }
    }

    selected
}

/// Evaluates a Gemma-4 sparse `MoE` layer by computing router logits, selecting top-`k`
/// experts deterministically with normalized softmax weights, and accumulating weighted
/// `GeGLU` expert outputs only for active experts.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `experts` is empty, `top_k == 0`, an unsupported
/// quantization is used, or router logits are non-finite. Returns [`K3Error::TensorBoundsError`]
/// on dimension or buffer errors.
pub fn dispatch_sparse_moe_layer(
    out: &mut [f32],
    hidden: &[f32],
    router_weight: &TensorView<'_>,
    experts: &[ExpertWeights<'_>],
    top_k: usize,
) -> Result<(), K3Error> {
    let mut scratch = MoEScratch::new(hidden.len());
    dispatch_sparse_moe_layer_with_scratch(out, hidden, router_weight, experts, top_k, &mut scratch)
}

struct MoEScratch {
    router_logits: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    q8k: jero_kernels_rvv::QuantizedInputQ8K,
    q8_0: jero_kernels_rvv::QuantizedInputQ8_0,
}

impl MoEScratch {
    fn new(hidden_dim: usize) -> Self {
        Self {
            router_logits: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            act: Vec::new(),
            expert_out: vec![0.0_f32; hidden_dim],
            q8k: jero_kernels_rvv::QuantizedInputQ8K::with_capacity_elements(hidden_dim),
            q8_0: jero_kernels_rvv::QuantizedInputQ8_0::with_capacity_elements(hidden_dim),
        }
    }
}

fn dispatch_sparse_moe_layer_with_scratch(
    out: &mut [f32],
    hidden: &[f32],
    router_weight: &TensorView<'_>,
    experts: &[ExpertWeights<'_>],
    top_k: usize,
    scratch: &mut MoEScratch,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 || out.len() != hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: router_weight.name().to_owned(),
            offset: router_weight.offset(),
            byte_len: size_of_val(out),
            buffer_len: size_of_val(hidden),
            reason: format!(
                "MoE hidden ({hidden_dim}) must be > 0 and match out len ({})",
                out.len()
            ),
        });
    }
    if experts.is_empty() || top_k == 0 || top_k > experts.len() {
        return Err(capability_err(
            "gemma4",
            format!(
                "invalid sparse MoE config: experts={}, top_k={top_k}",
                experts.len()
            ),
        ));
    }
    let _ = validate_2d_matvec_view(*router_weight, "gemma4", hidden_dim, experts.len())?;

    scratch.router_logits.resize(experts.len(), 0.0_f32);
    let mut prequant_views = Vec::with_capacity(1 + experts.len().min(top_k) * 2);
    prequant_views.push(router_weight);
    // Probe whether any expert needs Q8_K / Q8_0 so `hidden` is quantized at most once.
    if let Some(first) = experts.first() {
        prequant_views.push(&first.gate);
        prequant_views.push(&first.up);
    }
    let (has_q8k, has_q8_0) =
        prepare_prequant_for_views(hidden, &prequant_views, &mut scratch.q8k, &mut scratch.q8_0)?;
    matvec_prequant_any(
        &mut scratch.router_logits,
        router_weight,
        hidden,
        has_q8k.then_some(&scratch.q8k),
        has_q8_0.then_some(&scratch.q8_0),
    )?;
    for (idx, &val) in scratch.router_logits.iter().enumerate() {
        if !val.is_finite() {
            return Err(capability_err(
                "gemma4",
                format!("non-finite MoE router logit {val} at expert index {idx}"),
            ));
        }
    }

    let selected = select_top_k_experts(&scratch.router_logits, top_k, true);
    out.fill(0.0);
    scratch.expert_out.resize(hidden_dim, 0.0_f32);

    for (expert_idx, gate_weight) in selected {
        let exp = &experts[expert_idx];
        let gate_elems = exp.gate.num_elements();
        if gate_elems == 0 || gate_elems % hidden_dim != 0 {
            return Err(tensor_bounds_err(
                &exp.gate,
                format!(
                    "expert gate elements ({gate_elems}) not divisible by hidden_dim ({hidden_dim})"
                ),
            ));
        }
        let ffn_dim = gate_elems / hidden_dim;
        let _ = validate_2d_matvec_view(exp.gate, "gemma4", hidden_dim, ffn_dim)?;
        let _ = validate_2d_matvec_view(exp.up, "gemma4", hidden_dim, ffn_dim)?;
        let _ = validate_2d_matvec_view(exp.down, "gemma4", ffn_dim, hidden_dim)?;

        scratch.gate.resize(ffn_dim, 0.0_f32);
        scratch.up.resize(ffn_dim, 0.0_f32);
        scratch.act.resize(ffn_dim, 0.0_f32);
        let (exp_q8k, exp_q8_0) = if !has_q8k && !has_q8_0 {
            prepare_prequant_for_views(
                hidden,
                &[&exp.gate, &exp.up],
                &mut scratch.q8k,
                &mut scratch.q8_0,
            )?
        } else {
            (has_q8k, has_q8_0)
        };
        matvec_prequant_any(
            &mut scratch.gate,
            &exp.gate,
            hidden,
            exp_q8k.then_some(&scratch.q8k),
            exp_q8_0.then_some(&scratch.q8_0),
        )?;
        matvec_prequant_any(
            &mut scratch.up,
            &exp.up,
            hidden,
            exp_q8k.then_some(&scratch.q8k),
            exp_q8_0.then_some(&scratch.q8_0),
        )?;
        geglu_f32(&mut scratch.act, &scratch.gate, &scratch.up)?;
        matvec_any(&mut scratch.expert_out, &exp.down, &scratch.act)?;

        for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
            *dst += gate_weight * src;
        }
    }

    Ok(())
}

/// Google Gemma 2, Gemma 3, and `FunctionGemma` architecture recipe implementation.
#[derive(Debug, Clone)]
pub struct GemmaRecipe {
    /// Exact architecture identifier (`"gemma2"`, `"gemma3"`, or `"functiongemma"`).
    pub architecture: &'static str,
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value head count (GQA/MQA).
    pub n_heads_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Unit-offset `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// Local sliding-window attention `RoPE` base frequency (`10_000.0`).
    pub rope_freq_base_local: f32,
    /// Global full-context attention `RoPE` base frequency (`1_000_000.0` on Gemma 3).
    pub rope_freq_base_global: f32,
    /// Local attention sliding-window capacity in tokens (`4096` on Gemma 2, `1024` on Gemma 3).
    pub sliding_window: usize,
    /// Optional attention score softcapping (`50.0` on Gemma 2).
    pub attn_logit_softcap: Option<f32>,
    /// Optional final LM-head logit softcapping (`30.0` on Gemma 2).
    pub final_logit_softcap: Option<f32>,
    /// Enables per-head Q/K normalization (`true` on Gemma 3).
    pub use_qk_norm: bool,
    /// Whether `RMSNorm` / QK-norm weights use `(1.0 + w)` unit-offset (`true` on `SafeTensors`,
    /// `false` on `GGUF` where `convert_hf_to_gguf.py` pre-folds `+1.0`).
    pub use_unit_offset_norm: bool,
    /// Optional linear `RoPE` scaling factor applied on global layers (`8.0` on Gemma 3 4B+).
    pub rope_scaling_factor_global: Option<f32>,
    /// Optional explicit attention score scale (`1.0 / sqrt(query_pre_attn_scalar)`).
    pub attn_scale: Option<f32>,
}

impl Default for GemmaRecipe {
    fn default() -> Self {
        Self::new_gemma3()
    }
}

impl GemmaRecipe {
    /// Creates a default Gemma 2 recipe (1:1 local/global attention, `4096` SWA, softcapping).
    #[must_use]
    pub const fn new_gemma2() -> Self {
        Self {
            architecture: "gemma2",
            num_layers: 26,
            hidden_dim: 2304,
            ffn_dim: 9216,
            n_heads_q: 8,
            n_heads_kv: 4,
            head_dim: 256,
            vocab_size: 256_000,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 10_000.0,
            sliding_window: 4096,
            attn_logit_softcap: Some(50.0),
            final_logit_softcap: Some(30.0),
            use_qk_norm: false,
            use_unit_offset_norm: true,
            rope_scaling_factor_global: None,
            attn_scale: None,
        }
    }

    /// Creates a default Gemma 3 recipe (5:1 local/global attention, `1024` SWA, QK-norm, dual `RoPE`).
    #[must_use]
    pub const fn new_gemma3() -> Self {
        Self {
            architecture: "gemma3",
            num_layers: 34,
            hidden_dim: 2560,
            ffn_dim: 10_240,
            n_heads_q: 8,
            n_heads_kv: 4,
            head_dim: 256,
            vocab_size: 262_144,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 1_000_000.0,
            sliding_window: 1024,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            use_qk_norm: true,
            use_unit_offset_norm: true,
            rope_scaling_factor_global: None,
            attn_scale: None,
        }
    }

    /// Creates a default `FunctionGemma` recipe (Gemma 3 270M/2B specialized functional action SLM).
    #[must_use]
    pub const fn new_functiongemma() -> Self {
        Self {
            architecture: "functiongemma",
            num_layers: 18,
            hidden_dim: 640,
            ffn_dim: 2048,
            n_heads_q: 4,
            n_heads_kv: 1,
            head_dim: 256,
            vocab_size: 262_144,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 1_000_000.0,
            sliding_window: 512,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            use_qk_norm: true,
            use_unit_offset_norm: true,
            rope_scaling_factor_global: None,
            attn_scale: None,
        }
    }

    /// Hydrates a [`GemmaRecipe`] from parsed [`ModelMetadata`] across both `GGUF` and
    /// `SafeTensors` naming conventions.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `metadata.architecture()` is not `"gemma2"`,
    /// `"gemma3"`, `"gemma3_text"`, or `"functiongemma"`.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        let mut recipe = match metadata.architecture() {
            "gemma2" => Self::new_gemma2(),
            "gemma3" | "gemma3_text" => Self::new_gemma3(),
            "functiongemma" => Self::new_functiongemma(),
            other => {
                return Err(capability_err(
                    other,
                    format!(
                        "GemmaRecipe supports 'gemma2', 'gemma3', and 'functiongemma', got '{other}'"
                    ),
                ));
            }
        };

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
        if hydrated.n_heads_kv > 0 {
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
            if recipe.architecture == "gemma2" {
                recipe.rope_freq_base_local = freq;
            }
        }
        if let Some(sw) = hydrated.sliding_window {
            recipe.sliding_window = sw;
        }
        if let Some(cap) = hydrated.attn_logit_softcap {
            recipe.attn_logit_softcap = Some(cap);
        }
        if let Some(cap) = hydrated.final_logit_softcap {
            recipe.final_logit_softcap = Some(cap);
        }
        Ok(recipe)
    }

    /// Hydrates a [`GemmaRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the model architecture is unsupported.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        // llama.cpp `convert_hf_to_gguf.py` pre-folds `+1.0` into Gemma 2/3 norm tensors.
        recipe.use_unit_offset_norm = false;
        let local_key = format!("{}.rope.freq_base_local", gguf.architecture());
        if let Some(local_theta) = gguf
            .metadata_value(&local_key)
            .or_else(|| gguf.metadata_value("rope.freq_base_local"))
            .and_then(jero_core::GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rope_freq_base_local = local_theta;
        }
        if let Some(factor) = parse_gguf_linear_rope_factor(gguf) {
            recipe.rope_scaling_factor_global = Some(factor);
        }
        if let Some(scale) = parse_gguf_attn_scale(gguf) {
            recipe.attn_scale = Some(scale);
        }
        Ok(recipe)
    }

    /// Hydrates a [`GemmaRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the model architecture is unsupported.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(st.metadata())?;
        recipe.use_unit_offset_norm = true;
        let arch_local_key = format!("{}.rope.freq_base_local", st.architecture());
        if let Some(local_theta) = parse_st_f32(
            st,
            &[
                "rope_local_base_freq",
                &arch_local_key,
                "rope.freq_base_local",
            ],
        ) {
            recipe.rope_freq_base_local = local_theta;
        }
        if let Some(factor) = parse_st_linear_rope_factor(st) {
            recipe.rope_scaling_factor_global = Some(factor);
        }
        if let Some(scale) = parse_st_attn_scale(st) {
            recipe.attn_scale = Some(scale);
        }
        if let Some(cap) = parse_st_f32(st, &["attn_logit_softcapping"]) {
            recipe.attn_logit_softcap = Some(cap);
        }
        if let Some(cap) = parse_st_f32(st, &["final_logit_softcapping"]) {
            recipe.final_logit_softcap = Some(cap);
        }
        Ok(recipe)
    }

    /// Returns `true` when `layer_idx` uses global full-context attention.
    #[must_use]
    pub const fn is_global_layer(&self, layer_idx: usize) -> bool {
        if matches!(self.architecture.as_bytes(), b"gemma2") {
            layer_idx % 2 == 1
        } else {
            (layer_idx + 1) % 6 == 0
        }
    }

    /// Returns the layer-appropriate `RoPE` base frequency (`rope_freq_base_global` vs `rope_freq_base_local`).
    #[must_use]
    pub const fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_global_layer(layer_idx) {
            self.rope_freq_base_global
        } else {
            self.rope_freq_base_local
        }
    }

    fn layer_config(&self) -> Result<GemmaLayerConfig, K3Error> {
        GemmaLayerConfig::validated(GemmaLayerConfig {
            architecture: self.architecture,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_freq_base_local: self.rope_freq_base_local,
            rope_freq_base_global: self.rope_freq_base_global,
            rope_scaling_factor_global: self.rope_scaling_factor_global,
            sliding_window: self.sliding_window,
            attn_scale: self.attn_scale,
            attn_logit_softcap: self.attn_logit_softcap,
            final_logit_softcap: self.final_logit_softcap,
            use_qk_norm: self.use_qk_norm,
            use_unit_offset_norm: self.use_unit_offset_norm,
            ple_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
        })
    }
}

/// Google Gemma 4 architecture recipe supporting dense+PLE (`E2B`/`E4B`) and Sparse `MoE` (`26B-A4B`).
#[derive(Debug, Clone)]
pub struct Gemma4Recipe {
    /// Exact architecture identifier (`"gemma4"`).
    pub architecture: &'static str,
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value head count.
    pub n_heads_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Unit-offset `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// Local sliding-window attention `RoPE` base frequency (`10_000.0`).
    pub rope_freq_base_local: f32,
    /// Global full-context attention `RoPE` base frequency (`1_000_000.0`).
    pub rope_freq_base_global: f32,
    /// Local sliding-window span in tokens (`1024`).
    pub sliding_window: usize,
    /// Optional Per-Layer Embedding (`PLE`) width for Edge (`E2B`/`E4B`) models.
    pub ple_dim: Option<usize>,
    /// Optional Sparse `MoE` total routed expert count (`128` for `Gemma-4-26B-A4B`).
    pub num_experts: Option<usize>,
    /// Optional Sparse `MoE` active expert count per token (`8` for `Gemma-4-26B-A4B`).
    pub num_experts_per_tok: Option<usize>,
    /// Whether `RMSNorm` weights use `(1.0 + w)` unit-offset (`false` for `Gemma4RMSNorm`).
    pub use_unit_offset_norm: bool,
    /// Optional linear `RoPE` scaling factor applied on global layers.
    pub rope_scaling_factor_global: Option<f32>,
    /// Optional explicit attention score scale (`1.0 / sqrt(query_pre_attn_scalar)`).
    pub attn_scale: Option<f32>,
    /// Optional final LM-head logit softcapping (`30.0` when configured).
    pub final_logit_softcap: Option<f32>,
}

impl Default for Gemma4Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4Recipe {
    /// Creates a baseline `gemma4` architecture recipe with 5:1 hybrid local/global attention.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "gemma4",
            num_layers: 36,
            hidden_dim: 2560,
            ffn_dim: 10_240,
            n_heads_q: 8,
            n_heads_kv: 4,
            head_dim: 256,
            vocab_size: 262_144,
            rms_eps: 1e-6,
            rope_freq_base_local: 10_000.0,
            rope_freq_base_global: 1_000_000.0,
            sliding_window: 1024,
            ple_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
            use_unit_offset_norm: false,
            rope_scaling_factor_global: None,
            attn_scale: None,
            final_logit_softcap: None,
        }
    }

    /// Creates a `gemma4` Edge (`E2B`/`E4B`) recipe configured with Per-Layer Embeddings (`ple_dim`).
    #[must_use]
    pub const fn new_edge_ple(ple_dim: usize) -> Self {
        let mut r = Self::new();
        r.ple_dim = Some(ple_dim);
        r
    }

    /// Creates a `gemma4` `26B-A4B` Sparse `MoE` recipe (`128` experts, top-`8` active routing).
    #[must_use]
    pub const fn new_moe_26b_a4b() -> Self {
        let mut r = Self::new();
        r.hidden_dim = 3072;
        r.ffn_dim = 2048;
        r.num_experts = Some(128);
        r.num_experts_per_tok = Some(8);
        r
    }

    /// Hydrates a [`Gemma4Recipe`] from parsed [`ModelMetadata`] across both `GGUF` and
    /// `SafeTensors` naming conventions.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `metadata.architecture()` is not `"gemma4"` or
    /// `"gemma4_text"`.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        if !matches!(metadata.architecture(), "gemma4" | "gemma4_text") {
            return Err(capability_err(
                metadata.architecture(),
                format!(
                    "Gemma4Recipe supports 'gemma4', got '{}'",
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
        if hydrated.n_heads_kv > 0 {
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
        if let Some(n_exp) = metadata.expert_count().filter(|&v| v > 0) {
            recipe.num_experts = Some(n_exp);
        }
        if let Some(top_k) = metadata.expert_used_count().filter(|&v| v > 0) {
            recipe.num_experts_per_tok = Some(top_k);
        }
        if let Some(ple_gate) = find_desc_layer0(
            metadata.tensors(),
            "per_layer_inp_gate.weight",
            &["per_layer_input_gate.weight"],
        ) && let Some(ple_dim) = infer_other_2d_dim(ple_gate, recipe.hidden_dim)
        {
            recipe.ple_dim = Some(ple_dim);
        }
        Ok(recipe)
    }

    /// Hydrates a [`Gemma4Recipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the model architecture is unsupported.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        recipe.use_unit_offset_norm = false;
        let local_key = format!("{}.rope.freq_base_local", gguf.architecture());
        if let Some(local_theta) = gguf
            .metadata_value(&local_key)
            .or_else(|| gguf.metadata_value("rope.freq_base_local"))
            .and_then(jero_core::GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rope_freq_base_local = local_theta;
        }
        if let Some(factor) = parse_gguf_linear_rope_factor(gguf) {
            recipe.rope_scaling_factor_global = Some(factor);
        }
        if let Some(scale) = parse_gguf_attn_scale(gguf) {
            recipe.attn_scale = Some(scale);
        }
        if recipe.ple_dim.is_none()
            && let Some(ple_dim) = gguf
                .metadata_value("gemma4.per_layer_embedding_length")
                .or_else(|| gguf.metadata_value("gemma4.ple_dim"))
                .and_then(jero_core::GgufValue::as_usize)
                .filter(|&v| v > 0)
        {
            recipe.ple_dim = Some(ple_dim);
        }
        Ok(recipe)
    }

    /// Hydrates a [`Gemma4Recipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the model architecture is unsupported.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(st.metadata())?;
        recipe.use_unit_offset_norm = false;
        let arch_local_key = format!("{}.rope.freq_base_local", st.architecture());
        if let Some(local_theta) = parse_st_f32(
            st,
            &[
                "rope_local_base_freq",
                &arch_local_key,
                "rope.freq_base_local",
            ],
        ) {
            recipe.rope_freq_base_local = local_theta;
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
        if recipe.ple_dim.is_none()
            && let Some(ple_dim) = parse_st_usize(st, &["per_layer_embedding_length", "ple_dim"])
        {
            recipe.ple_dim = Some(ple_dim);
        }
        Ok(recipe)
    }

    /// Returns `true` when `layer_idx` uses global full-context attention (5:1 local-to-global ratio).
    #[must_use]
    pub const fn is_global_layer(&self, layer_idx: usize) -> bool {
        (layer_idx + 1) % 6 == 0
    }

    /// Returns the layer-appropriate `RoPE` base frequency (`1_000_000.0` global vs `10_000.0` local).
    #[must_use]
    pub const fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_global_layer(layer_idx) {
            self.rope_freq_base_global
        } else {
            self.rope_freq_base_local
        }
    }

    fn layer_config(&self) -> Result<GemmaLayerConfig, K3Error> {
        GemmaLayerConfig::validated(GemmaLayerConfig {
            architecture: self.architecture,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_freq_base_local: self.rope_freq_base_local,
            rope_freq_base_global: self.rope_freq_base_global,
            rope_scaling_factor_global: self.rope_scaling_factor_global,
            sliding_window: self.sliding_window,
            attn_scale: self.attn_scale,
            attn_logit_softcap: None,
            final_logit_softcap: self.final_logit_softcap,
            use_qk_norm: true,
            use_unit_offset_norm: self.use_unit_offset_norm,
            ple_dim: self.ple_dim,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
        })
    }
}

struct HydratedCommon {
    num_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_eps: Option<f32>,
    rope_freq_base: Option<f32>,
    sliding_window: Option<usize>,
    attn_logit_softcap: Option<f32>,
    final_logit_softcap: Option<f32>,
}

impl HydratedCommon {
    fn from_metadata(metadata: &ModelMetadata) -> Self {
        let tensors = metadata.tensors();
        let num_layers = if metadata.layer_count() > 0 {
            metadata.layer_count()
        } else {
            infer_layer_count_from_tensors(tensors)
        };
        let hidden_dim = if metadata.embedding_dim() > 0 {
            metadata.embedding_dim()
        } else {
            infer_hidden_dim_from_tensors(tensors)
        };
        let ffn_dim = metadata
            .feed_forward_length()
            .filter(|&v| v > 0)
            .or_else(|| infer_ffn_dim_from_tensors(tensors, hidden_dim))
            .unwrap_or(0);
        let mut n_heads_q = metadata.head_count();
        let mut n_heads_kv = metadata.head_count_kv();

        let head_dim = metadata
            .key_length()
            .filter(|&kl| kl >= 2)
            .or_else(|| {
                find_desc_layer0(tensors, "attn_q_norm.weight", &["self_attn.q_norm.weight"])
                    .filter(|d| d.shape().len() == 1 && d.shape()[0] >= 2)
                    .map(|d| d.shape()[0])
            })
            .or_else(|| {
                if n_heads_kv > 0
                    && let Some(k_desc) =
                        find_desc_layer0(tensors, "attn_k.weight", &["self_attn.k_proj.weight"])
                    && let Some(k_out) = infer_other_2d_dim(k_desc, hidden_dim)
                    && k_out % n_heads_kv == 0
                {
                    return Some(k_out / n_heads_kv);
                }
                if n_heads_q > 0
                    && let Some(q_desc) =
                        find_desc_layer0(tensors, "attn_q.weight", &["self_attn.q_proj.weight"])
                    && let Some(q_out) = infer_other_2d_dim(q_desc, hidden_dim)
                    && q_out % n_heads_q == 0
                {
                    return Some(q_out / n_heads_q);
                }
                None
            })
            .unwrap_or(0);

        if n_heads_q == 0
            && head_dim > 0
            && let Some(q_desc) =
                find_desc_layer0(tensors, "attn_q.weight", &["self_attn.q_proj.weight"])
            && let Some(q_out) = infer_other_2d_dim(q_desc, hidden_dim)
            && q_out % head_dim == 0
        {
            n_heads_q = q_out / head_dim;
        }
        if n_heads_kv == 0
            && head_dim > 0
            && let Some(k_desc) =
                find_desc_layer0(tensors, "attn_k.weight", &["self_attn.k_proj.weight"])
            && let Some(k_out) = infer_other_2d_dim(k_desc, hidden_dim)
            && k_out % head_dim == 0
        {
            n_heads_kv = k_out / head_dim;
        }

        let vocab_size = metadata
            .vocab_size()
            .filter(|&v| v > 0)
            .or_else(|| infer_vocab_from_tensors(tensors, hidden_dim))
            .unwrap_or(0);

        Self {
            num_layers,
            hidden_dim,
            ffn_dim,
            n_heads_q,
            n_heads_kv,
            head_dim,
            vocab_size,
            rms_eps: metadata
                .rms_norm_eps()
                .filter(|v| v.is_finite() && *v > 0.0),
            rope_freq_base: metadata
                .rope_freq_base()
                .filter(|v| v.is_finite() && *v > 0.0),
            sliding_window: metadata.sliding_window().filter(|&v| v > 0),
            attn_logit_softcap: metadata
                .attn_logit_softcapping()
                .filter(|v| v.is_finite() && *v > 0.0),
            final_logit_softcap: metadata
                .final_logit_softcapping()
                .filter(|v| v.is_finite() && *v > 0.0),
        }
    }
}

fn parse_st_f32(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<f32> {
    for &key in keys {
        if let Some(val) = st
            .metadata_value(key)
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            return Some(val);
        }
    }
    None
}

fn parse_st_usize(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Some(val) = st
            .metadata_value(key)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
        {
            return Some(val);
        }
    }
    None
}

fn parse_gguf_linear_rope_factor(gguf: &GgufFile<'_>) -> Option<f32> {
    let arch = gguf.architecture();
    let type_key = format!("{arch}.rope.scaling.type");
    let scaling_type = gguf
        .metadata_value(&type_key)
        .or_else(|| gguf.metadata_value("rope.scaling.type"))
        .and_then(jero_core::GgufValue::as_str);
    if let Some(ty) = scaling_type
        && !ty.eq_ignore_ascii_case("linear")
        && !ty.eq_ignore_ascii_case("none")
    {
        return None;
    }
    let factor_key = format!("{arch}.rope.scaling.factor");
    gguf.metadata_value(&factor_key)
        .or_else(|| gguf.metadata_value("rope.scaling.factor"))
        .and_then(jero_core::GgufValue::as_f32)
        .filter(|v| v.is_finite() && *v > 1.0)
}

fn parse_gguf_attn_scale(gguf: &GgufFile<'_>) -> Option<f32> {
    let arch = gguf.architecture();
    let scale_key = format!("{arch}.attention.scale");
    if let Some(scale) = gguf
        .metadata_value(&scale_key)
        .or_else(|| gguf.metadata_value("attention.scale"))
        .and_then(jero_core::GgufValue::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        return Some(scale);
    }
    let scalar_key = format!("{arch}.query_pre_attn_scalar");
    gguf.metadata_value(&scalar_key)
        .or_else(|| gguf.metadata_value("query_pre_attn_scalar"))
        .and_then(jero_core::GgufValue::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|scalar| 1.0_f32 / scalar.sqrt())
}

fn parse_st_linear_rope_factor(st: &SafeTensorsFile<'_>) -> Option<f32> {
    let arch = st.architecture();
    let type_key = format!("{arch}.rope.scaling.type");
    for &key in &[
        &type_key,
        "rope.scaling.type",
        "rope_scaling.rope_type",
        "rope_scaling.type",
    ] {
        if let Some(ty) = st.metadata_value(key)
            && !ty.trim().eq_ignore_ascii_case("linear")
            && !ty.trim().eq_ignore_ascii_case("none")
        {
            return None;
        }
    }
    let factor_key = format!("{arch}.rope.scaling.factor");
    parse_st_f32(
        st,
        &[
            &factor_key,
            "rope.scaling.factor",
            "rope_scaling.factor",
            "rope_scaling_factor",
        ],
    )
    .filter(|v| *v > 1.0)
}

fn parse_st_attn_scale(st: &SafeTensorsFile<'_>) -> Option<f32> {
    let arch = st.architecture();
    let scale_key = format!("{arch}.attention.scale");
    if let Some(scale) = parse_st_f32(st, &[&scale_key, "attention.scale"]) {
        return Some(scale);
    }
    let scalar_key = format!("{arch}.query_pre_attn_scalar");
    parse_st_f32(st, &[&scalar_key, "query_pre_attn_scalar"]).map(|scalar| 1.0_f32 / scalar.sqrt())
}

fn extract_layer_index(name: &str) -> Option<usize> {
    const PREFIXES: &[&str] = &[
        "blk.",
        "model.layers.",
        "language_model.model.layers.",
        "model.language_model.layers.",
        "layers.",
    ];
    for prefix in PREFIXES {
        if let Some(rest) = name.strip_prefix(prefix)
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

fn infer_layer_count_from_tensors(tensors: &[TensorDescriptor]) -> usize {
    tensors
        .iter()
        .filter_map(|d| extract_layer_index(d.name()))
        .max()
        .map_or(0, |idx| idx.saturating_add(1))
}

fn find_desc<'a>(tensors: &'a [TensorDescriptor], names: &[&str]) -> Option<&'a TensorDescriptor> {
    for &name in names {
        if let Some(desc) = tensors.iter().find(|t| t.name() == name) {
            return Some(desc);
        }
    }
    None
}

fn find_desc_layer0<'a>(
    tensors: &'a [TensorDescriptor],
    gguf_suffix: &str,
    hf_suffixes: &[&str],
) -> Option<&'a TensorDescriptor> {
    let gguf_name = format!("blk.0.{gguf_suffix}");
    if let Some(desc) = tensors.iter().find(|t| t.name() == gguf_name) {
        return Some(desc);
    }
    for prefix in [
        "model.layers.0.",
        "language_model.model.layers.0.",
        "model.language_model.layers.0.",
        "layers.0.",
    ] {
        for hf_suffix in hf_suffixes {
            let candidate = format!("{prefix}{hf_suffix}");
            if let Some(desc) = tensors.iter().find(|t| t.name() == candidate) {
                return Some(desc);
            }
        }
    }
    None
}

fn infer_other_2d_dim(desc: &TensorDescriptor, known_dim: usize) -> Option<usize> {
    if known_dim == 0 || desc.shape().len() != 2 {
        return None;
    }
    let (d0, d1) = (desc.shape()[0], desc.shape()[1]);
    if d0 == known_dim && d1 > 0 {
        Some(d1)
    } else if d1 == known_dim && d0 > 0 {
        Some(d0)
    } else {
        None
    }
}

fn infer_hidden_dim_from_tensors(tensors: &[TensorDescriptor]) -> usize {
    if let Some(desc) = find_desc(tensors, OUTPUT_NORM_ALIASES)
        && desc.shape().len() == 1
        && desc.shape()[0] > 0
    {
        return desc.shape()[0];
    }
    if let Some(desc) = find_desc_layer0(tensors, "attn_norm.weight", &["input_layernorm.weight"])
        && desc.shape().len() == 1
        && desc.shape()[0] > 0
    {
        return desc.shape()[0];
    }
    if let Some(desc) = find_desc(tensors, TOKEN_EMBD_ALIASES)
        && desc.shape().len() == 2
    {
        return if desc.name() == "token_embd.weight" {
            desc.shape()[0]
        } else {
            desc.shape()[1]
        };
    }
    0
}

fn infer_ffn_dim_from_tensors(tensors: &[TensorDescriptor], hidden_dim: usize) -> Option<usize> {
    for (gguf, hf) in [
        ("ffn_gate.weight", "mlp.gate_proj.weight"),
        ("ffn_up.weight", "mlp.up_proj.weight"),
        ("ffn_down.weight", "mlp.down_proj.weight"),
    ] {
        if let Some(desc) = find_desc_layer0(tensors, gguf, &[hf])
            && let Some(dim) = infer_other_2d_dim(desc, hidden_dim)
        {
            return Some(dim);
        }
    }
    None
}

fn infer_vocab_from_tensors(tensors: &[TensorDescriptor], hidden_dim: usize) -> Option<usize> {
    if let Some(desc) = find_desc(tensors, OUTPUT_HEAD_ALIASES)
        && let Some(rows) = infer_other_2d_dim(desc, hidden_dim)
    {
        return Some(rows);
    }
    if let Some(desc) = find_desc(tensors, TOKEN_EMBD_ALIASES)
        && let Some(rows) = infer_other_2d_dim(desc, hidden_dim)
    {
        return Some(rows);
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct GemmaLayerConfig {
    architecture: &'static str,
    num_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_freq_base_local: f32,
    rope_freq_base_global: f32,
    rope_scaling_factor_global: Option<f32>,
    sliding_window: usize,
    attn_scale: Option<f32>,
    attn_logit_softcap: Option<f32>,
    final_logit_softcap: Option<f32>,
    use_qk_norm: bool,
    use_unit_offset_norm: bool,
    ple_dim: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
}

impl GemmaLayerConfig {
    fn validated(self) -> Result<Self, K3Error> {
        let arch = self.architecture;
        if self.num_layers == 0 || self.hidden_dim == 0 || self.sliding_window == 0 {
            return Err(capability_err(
                arch,
                format!(
                    "num_layers ({}), hidden_dim ({}), and sliding_window ({}) must be > 0",
                    self.num_layers, self.hidden_dim, self.sliding_window
                ),
            ));
        }
        if self.num_experts.is_none() && self.ffn_dim == 0 {
            return Err(capability_err(arch, "dense Gemma ffn_dim must be > 0"));
        }
        if self.n_heads_q == 0 || self.n_heads_kv == 0 || self.n_heads_q % self.n_heads_kv != 0 {
            return Err(capability_err(
                arch,
                format!(
                    "invalid GQA head counts: n_heads_q={}, n_heads_kv={}",
                    self.n_heads_q, self.n_heads_kv
                ),
            ));
        }
        if self.head_dim < 2 || self.head_dim % 2 != 0 {
            return Err(capability_err(
                arch,
                format!("head_dim ({}) must be even and >= 2", self.head_dim),
            ));
        }
        if !self.rms_eps.is_finite()
            || self.rms_eps <= 0.0
            || !self.rope_freq_base_local.is_finite()
            || self.rope_freq_base_local <= 0.0
            || !self.rope_freq_base_global.is_finite()
            || self.rope_freq_base_global <= 0.0
        {
            return Err(capability_err(
                arch,
                "rms_eps and RoPE base frequencies must be finite and > 0",
            ));
        }
        if let Some(factor) = self.rope_scaling_factor_global
            && (!factor.is_finite() || factor <= 0.0)
        {
            return Err(capability_err(
                arch,
                format!("rope_scaling_factor_global ({factor}) must be finite and > 0"),
            ));
        }
        if let Some(scale) = self.attn_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(capability_err(
                arch,
                format!("attn_scale ({scale}) must be finite and > 0"),
            ));
        }
        if let Some(cap) = self.attn_logit_softcap
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(capability_err(
                arch,
                format!("attn_logit_softcap ({cap}) must be finite and > 0"),
            ));
        }
        if let Some(cap) = self.final_logit_softcap
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(capability_err(
                arch,
                format!("final_logit_softcap ({cap}) must be finite and > 0"),
            ));
        }
        if self.ple_dim == Some(0) {
            return Err(capability_err(arch, "ple_dim must be > 0 when enabled"));
        }
        match (self.num_experts, self.num_experts_per_tok) {
            (Some(n_exp), Some(top_k)) if n_exp > 0 && top_k > 0 && top_k <= n_exp => {}
            (None, None) => {}
            (n_exp, top_k) => {
                return Err(capability_err(
                    arch,
                    format!("invalid MoE expert config: num_experts={n_exp:?}, top_k={top_k:?}"),
                ));
            }
        }
        Ok(self)
    }

    const fn is_global_layer(self, layer: usize) -> bool {
        if matches!(self.architecture.as_bytes(), b"gemma2") {
            layer % 2 == 1
        } else {
            (layer + 1) % 6 == 0
        }
    }

    fn rope_theta_and_scaling(self, layer: usize) -> (f32, Option<RopeScalingConfig>) {
        if self.is_global_layer(layer) {
            let scaling = self
                .rope_scaling_factor_global
                .filter(|&f| f > 1.0)
                .map(|factor| RopeScalingConfig::Linear { factor });
            (self.rope_freq_base_global, scaling)
        } else {
            (self.rope_freq_base_local, None)
        }
    }

    fn effective_attn_scale(self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        self.attn_scale
            .unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt())
    }
}

#[derive(Clone, Copy)]
enum TokenInput<'a> {
    TokenId(u32),
    SoftEmbed(&'a [f32]),
}

#[derive(Clone, Copy)]
struct StepPosition {
    pos: usize,
    seq_len: usize,
}

const PREFILL_CHUNK_TOKENS: usize = 64;

fn validate_kv_capacity(
    cfg: GemmaLayerConfig,
    kv_cache_len: usize,
    end_pos: usize,
) -> Result<(usize, usize), K3Error> {
    let kv_dim = cfg.n_heads_kv * cfg.head_dim;
    let layer_stride = kv_cache_len / cfg.num_layers;
    let capacity_slots = layer_stride / (2 * kv_dim);
    if capacity_slots == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: cfg.num_layers * 2 * kv_dim * size_of::<f32>(),
            buffer_len: kv_cache_len * size_of::<f32>(),
            reason: format!(
                "kv_cache length {kv_cache_len} is too small for {} layers * 2 * kv_dim({kv_dim})",
                cfg.num_layers
            ),
        });
    }
    let has_global_layer = (0..cfg.num_layers).any(|l| cfg.is_global_layer(l));
    if has_global_layer && end_pos > capacity_slots {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: end_pos,
            max_context_tokens: capacity_slots,
        });
    }
    Ok((layer_stride, capacity_slots))
}

struct AttentionViews<'a> {
    q: TensorView<'a>,
    k: TensorView<'a>,
    v: TensorView<'a>,
    o: TensorView<'a>,
}

fn load_attention_views(
    cfg: GemmaLayerConfig,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<AttentionViews<'_>, K3Error> {
    let q_dim = cfg.n_heads_q * cfg.head_dim;
    let kv_dim = cfg.n_heads_kv * cfg.head_dim;
    Ok(AttentionViews {
        q: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_q.weight",
            &["self_attn.q_proj.weight"],
            cfg.hidden_dim,
            q_dim,
        )?,
        k: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_k.weight",
            &["self_attn.k_proj.weight"],
            cfg.hidden_dim,
            kv_dim,
        )?,
        v: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_v.weight",
            &["self_attn.v_proj.weight"],
            cfg.hidden_dim,
            kv_dim,
        )?,
        o: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_output.weight",
            &["self_attn.o_proj.weight"],
            q_dim,
            cfg.hidden_dim,
        )?,
    })
}

fn apply_norm(out: &mut [f32], input: &[f32], weight: &[f32], eps: f32) -> Result<(), K3Error> {
    BaselineKernel::new().rmsnorm(out, input, weight, eps)
}

fn apply_cached_qk_norm(
    cfg: GemmaLayerConfig,
    layer_norms: &cache::CachedLayerNorms,
    q: &mut [f32],
    k: &mut [f32],
    head_tmp: &mut [f32],
) -> Result<(), K3Error> {
    let (Some(q_w), Some(k_w)) = (&layer_norms.q, &layer_norms.k) else {
        return Ok(());
    };
    let kernel = BaselineKernel::new();
    for head in q.chunks_exact_mut(cfg.head_dim) {
        kernel.rmsnorm(head_tmp, head, q_w, cfg.rms_eps)?;
        head.copy_from_slice(head_tmp);
    }
    for head in k.chunks_exact_mut(cfg.head_dim) {
        kernel.rmsnorm(head_tmp, head, k_w, cfg.rms_eps)?;
        head.copy_from_slice(head_tmp);
    }
    Ok(())
}

fn apply_rope_tokens(
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    seq_len: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
) -> Result<(), K3Error> {
    let stride = n_heads * head_dim;
    for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
        apply_rope_inplace(tok, head_dim, start_pos + offset, seq_len, theta, scaling)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "attention kernel needs layer, geometry, QKV slices, KV cache, and scratch"
)]
fn compute_layer_kv_attention_batched(
    cfg: GemmaLayerConfig,
    layer: usize,
    start_pos: usize,
    m: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_out: &mut [f32],
    kv_cache: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) -> Result<(), K3Error> {
    let q_dim = cfg.n_heads_q * cfg.head_dim;
    let kv_dim = cfg.n_heads_kv * cfg.head_dim;
    let end_pos = start_pos + m;
    let scale = cfg.effective_attn_scale();
    let (layer_stride, capacity_slots) = validate_kv_capacity(cfg, kv_cache.len(), end_pos)?;
    let layer_start = layer * layer_stride;
    if scores_scratch.len() < end_pos {
        scores_scratch.resize(end_pos, 0.0_f32);
    }

    if cfg.is_global_layer(layer) {
        let ring_elems = capacity_slots * kv_dim;
        let (k_ring, v_ring) =
            kv_cache[layer_start..layer_start + 2 * ring_elems].split_at_mut(ring_elems);
        k_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(k);
        v_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(v);
        let mask_cfg = AttentionMaskConfig::causal(start_pos, scale)
            .with_logit_softcap(cfg.attn_logit_softcap);
        gqa_causal_attention_prefill_f32(
            attn_out,
            q,
            &k_ring[..end_pos * kv_dim],
            &v_ring[..end_pos * kv_dim],
            m,
            cfg.n_heads_q,
            cfg.n_heads_kv,
            cfg.head_dim,
            end_pos,
            mask_cfg,
            scores_scratch,
        )
    } else {
        let eff_win = cfg.sliding_window.min(capacity_slots);
        let ring_elems = eff_win * kv_dim;
        let layer_kv = &mut kv_cache[layer_start..layer_start + 2 * ring_elems];
        if end_pos <= eff_win {
            let (k_ring, v_ring) = layer_kv.split_at_mut(ring_elems);
            k_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(k);
            v_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(v);
            let mask_cfg = AttentionMaskConfig::causal(start_pos, scale)
                .with_sliding_window(Some(eff_win))
                .with_logit_softcap(cfg.attn_logit_softcap);
            gqa_causal_attention_prefill_f32(
                attn_out,
                q,
                &k_ring[..end_pos * kv_dim],
                &v_ring[..end_pos * kv_dim],
                m,
                cfg.n_heads_q,
                cfg.n_heads_kv,
                cfg.head_dim,
                end_pos,
                mask_cfg,
                scores_scratch,
            )
        } else {
            for t in 0..m {
                let (k_slice, v_slice, active_len) = write_and_slice_sliding_kv(
                    layer_kv,
                    start_pos + t,
                    eff_win,
                    kv_dim,
                    &k[t * kv_dim..(t + 1) * kv_dim],
                    &v[t * kv_dim..(t + 1) * kv_dim],
                )?;
                // All `active_len` entries inside the cyclic ring fall inside the active window.
                let mask_cfg = AttentionMaskConfig::causal(active_len - 1, scale)
                    .with_logit_softcap(cfg.attn_logit_softcap);
                gqa_causal_attention_prefill_f32(
                    &mut attn_out[t * q_dim..(t + 1) * q_dim],
                    &q[t * q_dim..(t + 1) * q_dim],
                    k_slice,
                    v_slice,
                    1,
                    cfg.n_heads_q,
                    cfg.n_heads_kv,
                    cfg.head_dim,
                    active_len,
                    mask_cfg,
                    scores_scratch,
                )?;
            }
            Ok(())
        }
    }
}

fn add_optional_post_norm_residual(
    hidden: &mut [f32],
    delta: &[f32],
    post_norm: Option<&[f32]>,
    norm_tmp: &mut [f32],
    hidden_dim: usize,
    rms_eps: f32,
) -> Result<(), K3Error> {
    if let Some(w) = post_norm {
        for (h_tok, (d_tok, n_tok)) in hidden.chunks_exact_mut(hidden_dim).zip(
            delta
                .chunks_exact(hidden_dim)
                .zip(norm_tmp.chunks_exact_mut(hidden_dim)),
        ) {
            apply_norm(n_tok, d_tok, w, rms_eps)?;
            for (h, &r) in h_tok.iter_mut().zip(n_tok.iter()) {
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

fn run_attention_sublayer_cached(
    cfg: GemmaLayerConfig,
    layer: usize,
    step: StepPosition,
    layer_norms: &cache::CachedLayerNorms,
    scratch: &mut GemmaDecodeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    apply_norm(
        &mut scratch.norm_hidden,
        &scratch.hidden,
        &layer_norms.attn,
        cfg.rms_eps,
    )?;

    let views = load_attention_views(cfg, layer, weights)?;
    let (has_q8k, has_q8_0) = prepare_prequant_for_views(
        &scratch.norm_hidden,
        &[&views.q, &views.k, &views.v],
        &mut scratch.q8k,
        &mut scratch.q8_0,
    )?;
    let q8k_ref = has_q8k.then_some(&scratch.q8k);
    let q8_0_ref = has_q8_0.then_some(&scratch.q8_0);
    matvec_prequant_any(
        &mut scratch.q,
        &views.q,
        &scratch.norm_hidden,
        q8k_ref,
        q8_0_ref,
    )?;
    matvec_prequant_any(
        &mut scratch.k,
        &views.k,
        &scratch.norm_hidden,
        q8k_ref,
        q8_0_ref,
    )?;
    matvec_prequant_any(
        &mut scratch.v,
        &views.v,
        &scratch.norm_hidden,
        q8k_ref,
        q8_0_ref,
    )?;

    apply_cached_qk_norm(
        cfg,
        layer_norms,
        &mut scratch.q,
        &mut scratch.k,
        &mut scratch.head_norm_tmp,
    )?;

    let (rope_theta, rope_scaling) = cfg.rope_theta_and_scaling(layer);
    let rope_seq = step.seq_len.max(step.pos + 1);
    apply_rope_tokens(
        &mut scratch.q,
        cfg.n_heads_q,
        cfg.head_dim,
        step.pos,
        rope_seq,
        rope_theta,
        rope_scaling.as_ref(),
    )?;
    apply_rope_tokens(
        &mut scratch.k,
        cfg.n_heads_kv,
        cfg.head_dim,
        step.pos,
        rope_seq,
        rope_theta,
        rope_scaling.as_ref(),
    )?;

    compute_layer_kv_attention_batched(
        cfg,
        layer,
        step.pos,
        1,
        &scratch.q,
        &scratch.k,
        &scratch.v,
        &mut scratch.attn_out,
        kv_cache,
        &mut scratch.scores_scratch,
    )?;

    matvec_any(&mut scratch.proj_attn, &views.o, &scratch.attn_out)?;
    add_optional_post_norm_residual(
        &mut scratch.hidden,
        &scratch.proj_attn,
        layer_norms.post_attn.as_deref(),
        &mut scratch.norm_tmp,
        hidden_dim,
        cfg.rms_eps,
    )
}

fn load_layer_sparse_moe_experts(
    cfg: GemmaLayerConfig,
    layer: usize,
    n_exp: usize,
    weights: &dyn ModelWeights,
) -> Result<Vec<ExpertWeights<'_>>, K3Error> {
    let has_split_experts = try_lookup_layer_tensor(
        weights,
        layer,
        "ffn_gate_exps.0.weight",
        &["mlp.experts.0.gate_proj.weight"],
    )?
    .is_some();

    let mut experts = Vec::with_capacity(n_exp);
    if has_split_experts {
        for e in 0..n_exp {
            let gguf_g = format!("ffn_gate_exps.{e}.weight");
            let gguf_u = format!("ffn_up_exps.{e}.weight");
            let gguf_d = format!("ffn_down_exps.{e}.weight");
            let hf_g = format!("mlp.experts.{e}.gate_proj.weight");
            let hf_u = format!("mlp.experts.{e}.up_proj.weight");
            let hf_d = format!("mlp.experts.{e}.down_proj.weight");
            let gate = lookup_layer_tensor(weights, layer, &gguf_g, &[&hf_g])?;
            let up = lookup_layer_tensor(weights, layer, &gguf_u, &[&hf_u])?;
            let down = lookup_layer_tensor(weights, layer, &gguf_d, &[&hf_d])?;
            experts.push(ExpertWeights { gate, up, down });
        }
        return Ok(experts);
    }

    let stacked_gate = lookup_layer_tensor(
        weights,
        layer,
        "ffn_gate_exps.weight",
        &["mlp.experts.gate_proj.weight"],
    )?;
    let stacked_up = lookup_layer_tensor(
        weights,
        layer,
        "ffn_up_exps.weight",
        &["mlp.experts.up_proj.weight"],
    )?;
    let stacked_down = lookup_layer_tensor(
        weights,
        layer,
        "ffn_down_exps.weight",
        &["mlp.experts.down_proj.weight"],
    )?;
    for e in 0..n_exp {
        let gate = stacked_gate.slice_expert(e, n_exp)?;
        let up = stacked_up.slice_expert(e, n_exp)?;
        let down = stacked_down.slice_expert(e, n_exp)?;
        if !is_supported_gemma_quant(gate.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                cfg.architecture,
                gate.name(),
                gate.quant(),
            ));
        }
        experts.push(ExpertWeights { gate, up, down });
    }
    Ok(experts)
}

struct DenseFfnViews<'a> {
    gate: TensorView<'a>,
    up: TensorView<'a>,
    down: TensorView<'a>,
}

fn load_dense_ffn_views(
    cfg: GemmaLayerConfig,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<DenseFfnViews<'_>, K3Error> {
    Ok(DenseFfnViews {
        gate: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "ffn_gate.weight",
            &["mlp.gate_proj.weight"],
            cfg.hidden_dim,
            cfg.ffn_dim,
        )?,
        up: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "ffn_up.weight",
            &["mlp.up_proj.weight"],
            cfg.hidden_dim,
            cfg.ffn_dim,
        )?,
        down: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "ffn_down.weight",
            &["mlp.down_proj.weight"],
            cfg.ffn_dim,
            cfg.hidden_dim,
        )?,
    })
}

struct PleLayerViews<'a> {
    embd: TensorView<'a>,
    inp_gate: TensorView<'a>,
    proj: TensorView<'a>,
}

fn load_ple_layer_views(
    cfg: GemmaLayerConfig,
    layer: usize,
    ple_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<PleLayerViews<'_>, K3Error> {
    Ok(PleLayerViews {
        embd: lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?,
        inp_gate: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "per_layer_inp_gate.weight",
            &["per_layer_input_gate.weight"],
            cfg.hidden_dim,
            ple_dim,
        )?,
        proj: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "per_layer_proj.weight",
            &["per_layer_projection.weight"],
            ple_dim,
            cfg.hidden_dim,
        )?,
    })
}

fn apply_ple_residual_cached(
    cfg: GemmaLayerConfig,
    layer: usize,
    ple_dim: usize,
    token_id: u32,
    hidden: &mut [f32],
    ple_post_norm: &[f32],
    views: &PleLayerViews<'_>,
) -> Result<(), K3Error> {
    let token_idx = usize::try_from(token_id)
        .map_err(|_| tensor_bounds_err(&views.embd, "token_id exceeds usize range"))?;
    let row_width = infer_ple_row_width(&views.embd, ple_dim, layer, token_idx)?;
    let mut full_row = vec![0.0_f32; row_width];
    dequantize_token_row(&views.embd, token_idx, &mut full_row)?;
    let layer_start = layer * ple_dim;
    let layer_ple = &full_row[layer_start..layer_start + ple_dim];

    let mut gate_out = vec![0.0_f32; ple_dim];
    matvec_any(&mut gate_out, &views.inp_gate, hidden)?;
    let mut gated = vec![0.0_f32; ple_dim];
    geglu_f32(&mut gated, &gate_out, layer_ple)?;
    let mut proj_out = vec![0.0_f32; cfg.hidden_dim];
    matvec_any(&mut proj_out, &views.proj, &gated)?;
    let mut normed = vec![0.0_f32; cfg.hidden_dim];
    apply_norm(&mut normed, &proj_out, ple_post_norm, cfg.rms_eps)?;
    for (h, &delta) in hidden.iter_mut().zip(normed.iter()) {
        *h += delta;
    }
    Ok(())
}

fn run_ffn_and_ple_sublayers_cached(
    cfg: GemmaLayerConfig,
    layer: usize,
    token_id: Option<u32>,
    layer_norms: &cache::CachedLayerNorms,
    scratch: &mut GemmaDecodeScratch,
    moe_scratch: &mut MoEScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    apply_norm(
        &mut scratch.norm_hidden,
        &scratch.hidden,
        &layer_norms.ffn,
        cfg.rms_eps,
    )?;

    if let (Some(n_exp), Some(top_k)) = (cfg.num_experts, cfg.num_experts_per_tok) {
        let router_view = lookup_layer_tensor(
            weights,
            layer,
            "ffn_gate_inp.weight",
            &["mlp.gate.weight", "mlp.router.weight", "router.weight"],
        )?;
        let router_view =
            validate_2d_matvec_view(router_view, cfg.architecture, hidden_dim, n_exp)?;
        let experts = load_layer_sparse_moe_experts(cfg, layer, n_exp, weights)?;
        dispatch_sparse_moe_layer_with_scratch(
            &mut scratch.ffn_out,
            &scratch.norm_hidden,
            &router_view,
            &experts,
            top_k,
            moe_scratch,
        )?;
    } else {
        let views = load_dense_ffn_views(cfg, layer, weights)?;
        let (has_q8k, has_q8_0) = prepare_prequant_for_views(
            &scratch.norm_hidden,
            &[&views.gate, &views.up],
            &mut scratch.q8k,
            &mut scratch.q8_0,
        )?;
        let q8k_ref = has_q8k.then_some(&scratch.q8k);
        let q8_0_ref = has_q8_0.then_some(&scratch.q8_0);
        matvec_prequant_any(
            &mut scratch.gate,
            &views.gate,
            &scratch.norm_hidden,
            q8k_ref,
            q8_0_ref,
        )?;
        matvec_prequant_any(
            &mut scratch.up,
            &views.up,
            &scratch.norm_hidden,
            q8k_ref,
            q8_0_ref,
        )?;
        geglu_f32(&mut scratch.geglu, &scratch.gate, &scratch.up)?;
        matvec_any(&mut scratch.ffn_out, &views.down, &scratch.geglu)?;
    }

    add_optional_post_norm_residual(
        &mut scratch.hidden,
        &scratch.ffn_out,
        layer_norms.post_ffw.as_deref(),
        &mut scratch.norm_tmp,
        hidden_dim,
        cfg.rms_eps,
    )?;

    if let Some(ple_dim) = cfg.ple_dim
        && let Some(tid) = token_id
    {
        let views = load_ple_layer_views(cfg, layer, ple_dim, weights)?;
        let post_norm = layer_norms.ple_post.as_deref().ok_or_else(|| {
            missing_tensor_err("per_layer_post_norm.weight", "missing cached PLE post norm")
        })?;
        apply_ple_residual_cached(
            cfg,
            layer,
            ple_dim,
            tid,
            &mut scratch.hidden,
            post_norm,
            &views,
        )?;
    }

    Ok(())
}

fn project_lm_head(
    cfg: GemmaLayerConfig,
    normed_final: &[f32],
    logits: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = normed_final.len();
    let head = if let Some(explicit_head) = try_lookup_tensor_aliases(weights, OUTPUT_HEAD_ALIASES)?
    {
        explicit_head
    } else {
        lookup_tensor_aliases(weights, TOKEN_EMBD_ALIASES)?
    };
    let head = validate_2d_matvec_view(head, cfg.architecture, hidden_dim, logits.len())?;
    matvec_any(logits, &head, normed_final)?;
    if let Some(cap) = cfg.final_logit_softcap {
        logit_softcap_tanh_inplace(logits, cap);
    }
    Ok(())
}

struct GemmaTokenRun<'a, 'b> {
    cache: &'a GemmaModelCache,
    scratch: &'a mut GemmaDecodeScratch,
    moe_scratch: &'a mut MoEScratch,
    kv_cache: &'a mut [f32],
    logits: Option<&'a mut [f32]>,
    weights: &'b dyn ModelWeights,
}

fn execute_gemma_token_cached(
    cfg: GemmaLayerConfig,
    input: TokenInput<'_>,
    step: StepPosition,
    run: GemmaTokenRun<'_, '_>,
) -> Result<(), K3Error> {
    let GemmaTokenRun {
        cache,
        scratch,
        moe_scratch,
        kv_cache,
        logits,
        weights,
    } = run;
    let token_id = match input {
        TokenInput::TokenId(tid) => {
            embed_token_hidden_into(cfg.architecture, tid, &mut scratch.hidden, weights)?;
            Some(tid)
        }
        TokenInput::SoftEmbed(embed) => {
            if embed.len() != cfg.hidden_dim {
                return Err(missing_tensor_err(
                    "soft_prompt_embeds",
                    format!(
                        "soft_prompt embed_dim ({}) does not match hidden_dim ({})",
                        embed.len(),
                        cfg.hidden_dim
                    ),
                ));
            }
            scratch.hidden.copy_from_slice(embed);
            None
        }
    };

    for (layer, layer_norms) in cache.layers.iter().enumerate().take(cfg.num_layers) {
        run_attention_sublayer_cached(cfg, layer, step, layer_norms, scratch, kv_cache, weights)?;
        run_ffn_and_ple_sublayers_cached(
            cfg,
            layer,
            token_id,
            layer_norms,
            scratch,
            moe_scratch,
            weights,
        )?;
    }

    if let Some(logits_out) = logits
        && !logits_out.is_empty()
    {
        apply_norm(
            &mut scratch.norm_hidden,
            &scratch.hidden,
            &cache.output_norm,
            cfg.rms_eps,
        )?;
        project_lm_head(cfg, &scratch.norm_hidden, logits_out, weights)?;
    }

    Ok(())
}

struct GemmaBatchScratch {
    hidden: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    norm_tmp: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    geglu: Vec<f32>,
    head_norm_tmp: Vec<f32>,
    scores_scratch: Vec<f32>,
    moe: MoEScratch,
}

impl GemmaBatchScratch {
    fn new(cfg: GemmaLayerConfig, max_m: usize) -> Self {
        let q_dim = cfg.n_heads_q * cfg.head_dim;
        let kv_dim = cfg.n_heads_kv * cfg.head_dim;
        let dense_ffn = if cfg.num_experts.is_none() {
            cfg.ffn_dim
        } else {
            0
        };
        Self {
            hidden: vec![0.0_f32; max_m * cfg.hidden_dim],
            norm: vec![0.0_f32; max_m * cfg.hidden_dim],
            q: vec![0.0_f32; max_m * q_dim],
            k: vec![0.0_f32; max_m * kv_dim],
            v: vec![0.0_f32; max_m * kv_dim],
            attn_out: vec![0.0_f32; max_m * q_dim],
            proj: vec![0.0_f32; max_m * cfg.hidden_dim],
            norm_tmp: vec![0.0_f32; max_m * cfg.hidden_dim],
            gate: vec![0.0_f32; max_m * dense_ffn],
            up: vec![0.0_f32; max_m * dense_ffn],
            geglu: vec![0.0_f32; max_m * dense_ffn],
            head_norm_tmp: vec![0.0_f32; cfg.head_dim],
            scores_scratch: Vec::new(),
            moe: MoEScratch::new(cfg.hidden_dim),
        }
    }
}

fn norm_batch_rows(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    width: usize,
    eps: f32,
) -> Result<(), K3Error> {
    for (dst, src) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
        apply_norm(dst, src, weight, eps)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched attention sublayer requires layer geometry, step range, scratch, and KV cache"
)]
fn run_prefill_layer_attention(
    cfg: GemmaLayerConfig,
    layer: usize,
    m: usize,
    chunk_start_pos: usize,
    total_seq_len: usize,
    layer_norms: &cache::CachedLayerNorms,
    bs: &mut GemmaBatchScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    let q_dim = cfg.n_heads_q * cfg.head_dim;
    let kv_dim = cfg.n_heads_kv * cfg.head_dim;
    let hidden = &mut bs.hidden[..m * hidden_dim];
    let norm = &mut bs.norm[..m * hidden_dim];
    let q = &mut bs.q[..m * q_dim];
    let k = &mut bs.k[..m * kv_dim];
    let v = &mut bs.v[..m * kv_dim];
    let attn_out = &mut bs.attn_out[..m * q_dim];
    let proj = &mut bs.proj[..m * hidden_dim];
    let norm_tmp = &mut bs.norm_tmp[..m * hidden_dim];

    norm_batch_rows(norm, hidden, &layer_norms.attn, hidden_dim, cfg.rms_eps)?;
    let attn_views = load_attention_views(cfg, layer, weights)?;
    matmul_any(q, &attn_views.q, norm, m)?;
    matmul_any(k, &attn_views.k, norm, m)?;
    matmul_any(v, &attn_views.v, norm, m)?;

    apply_cached_qk_norm(cfg, layer_norms, q, k, &mut bs.head_norm_tmp)?;

    let (rope_theta, rope_scaling) = cfg.rope_theta_and_scaling(layer);
    apply_rope_tokens(
        q,
        cfg.n_heads_q,
        cfg.head_dim,
        chunk_start_pos,
        total_seq_len,
        rope_theta,
        rope_scaling.as_ref(),
    )?;
    apply_rope_tokens(
        k,
        cfg.n_heads_kv,
        cfg.head_dim,
        chunk_start_pos,
        total_seq_len,
        rope_theta,
        rope_scaling.as_ref(),
    )?;

    compute_layer_kv_attention_batched(
        cfg,
        layer,
        chunk_start_pos,
        m,
        q,
        k,
        v,
        attn_out,
        kv_cache,
        &mut bs.scores_scratch,
    )?;
    matmul_any(proj, &attn_views.o, attn_out, m)?;
    add_optional_post_norm_residual(
        hidden,
        proj,
        layer_norms.post_attn.as_deref(),
        norm_tmp,
        hidden_dim,
        cfg.rms_eps,
    )
}

fn run_prefill_layer_ffn_and_ple(
    cfg: GemmaLayerConfig,
    layer: usize,
    inputs: &[TokenInput<'_>],
    layer_norms: &cache::CachedLayerNorms,
    bs: &mut GemmaBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let hidden = &mut bs.hidden[..m * hidden_dim];
    let norm = &mut bs.norm[..m * hidden_dim];
    let proj = &mut bs.proj[..m * hidden_dim];
    let norm_tmp = &mut bs.norm_tmp[..m * hidden_dim];

    norm_batch_rows(norm, hidden, &layer_norms.ffn, hidden_dim, cfg.rms_eps)?;
    if let (Some(n_exp), Some(top_k)) = (cfg.num_experts, cfg.num_experts_per_tok) {
        let router_view = lookup_layer_tensor(
            weights,
            layer,
            "ffn_gate_inp.weight",
            &["mlp.gate.weight", "mlp.router.weight", "router.weight"],
        )?;
        let router_view =
            validate_2d_matvec_view(router_view, cfg.architecture, hidden_dim, n_exp)?;
        let experts = load_layer_sparse_moe_experts(cfg, layer, n_exp, weights)?;
        for t in 0..m {
            dispatch_sparse_moe_layer_with_scratch(
                &mut proj[t * hidden_dim..(t + 1) * hidden_dim],
                &norm[t * hidden_dim..(t + 1) * hidden_dim],
                &router_view,
                &experts,
                top_k,
                &mut bs.moe,
            )?;
        }
    } else {
        let ffn_views = load_dense_ffn_views(cfg, layer, weights)?;
        let gate = &mut bs.gate[..m * cfg.ffn_dim];
        let up = &mut bs.up[..m * cfg.ffn_dim];
        let geglu = &mut bs.geglu[..m * cfg.ffn_dim];
        matmul_any(gate, &ffn_views.gate, norm, m)?;
        matmul_any(up, &ffn_views.up, norm, m)?;
        geglu_f32(geglu, gate, up)?;
        matmul_any(proj, &ffn_views.down, geglu, m)?;
    }

    add_optional_post_norm_residual(
        hidden,
        proj,
        layer_norms.post_ffw.as_deref(),
        norm_tmp,
        hidden_dim,
        cfg.rms_eps,
    )?;

    if let Some(ple_dim) = cfg.ple_dim {
        let views = load_ple_layer_views(cfg, layer, ple_dim, weights)?;
        let post_norm = layer_norms.ple_post.as_deref().ok_or_else(|| {
            missing_tensor_err("per_layer_post_norm.weight", "missing cached PLE post norm")
        })?;
        for (t, &inp) in inputs.iter().enumerate() {
            if let TokenInput::TokenId(tid) = inp {
                apply_ple_residual_cached(
                    cfg,
                    layer,
                    ple_dim,
                    tid,
                    &mut hidden[t * hidden_dim..(t + 1) * hidden_dim],
                    post_norm,
                    &views,
                )?;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched chunk execution carries prefill range, KV cache, and logits output"
)]
fn execute_gemma_prefill_chunk(
    cfg: GemmaLayerConfig,
    inputs: &[TokenInput<'_>],
    chunk_start_pos: usize,
    total_seq_len: usize,
    cache: &GemmaModelCache,
    bs: &mut GemmaBatchScratch,
    kv_cache: &mut [f32],
    logits_out: Option<&mut [f32]>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    for (t, &inp) in inputs.iter().enumerate() {
        let dst = &mut bs.hidden[t * hidden_dim..(t + 1) * hidden_dim];
        match inp {
            TokenInput::TokenId(tid) => {
                embed_token_hidden_into(cfg.architecture, tid, dst, weights)?;
            }
            TokenInput::SoftEmbed(embed) => dst.copy_from_slice(embed),
        }
    }

    for (layer, layer_norms) in cache.layers.iter().enumerate().take(cfg.num_layers) {
        run_prefill_layer_attention(
            cfg,
            layer,
            m,
            chunk_start_pos,
            total_seq_len,
            layer_norms,
            bs,
            kv_cache,
            weights,
        )?;
        run_prefill_layer_ffn_and_ple(cfg, layer, inputs, layer_norms, bs, weights)?;
    }

    if let Some(logits) = logits_out
        && !logits.is_empty()
    {
        let last_hidden = &bs.hidden[(m - 1) * hidden_dim..m * hidden_dim];
        let normed_last = &mut bs.norm[..hidden_dim];
        apply_norm(normed_last, last_hidden, &cache.output_norm, cfg.rms_eps)?;
        project_lm_head(cfg, normed_last, logits, weights)?;
    }

    Ok(())
}

fn validate_soft_prompt<'a>(
    cfg: GemmaLayerConfig,
    ctx: &ExecutionContext<'a>,
) -> Result<Option<(&'a [f32], usize)>, K3Error> {
    match (ctx.soft_prompt_embeds(), ctx.soft_prompt_dims()) {
        (None, None) => Ok(None),
        (Some(embeds), Some((num_soft, embed_dim))) => {
            if num_soft == 0 || embed_dim != cfg.hidden_dim {
                return Err(missing_tensor_err(
                    "soft_prompt_embeds",
                    format!(
                        "soft_prompt dims ({num_soft}, {embed_dim}) incompatible with hidden_dim={}",
                        cfg.hidden_dim
                    ),
                ));
            }
            let expected_len = num_soft.checked_mul(embed_dim).ok_or_else(|| {
                missing_tensor_err("soft_prompt_embeds", "soft_prompt dims overflowed usize")
            })?;
            if embeds.len() != expected_len {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "soft_prompt_embeds".to_owned(),
                    offset: 0,
                    byte_len: expected_len.saturating_mul(size_of::<f32>()),
                    buffer_len: size_of_val(embeds),
                    reason: format!(
                        "soft_prompt_embeds length {} != {num_soft} * {embed_dim}",
                        embeds.len()
                    ),
                });
            }
            for (idx, &val) in embeds.iter().enumerate() {
                if !val.is_finite() {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "soft_prompt_embeds".to_owned(),
                        offset: idx.saturating_mul(size_of::<f32>()),
                        byte_len: size_of::<f32>(),
                        buffer_len: size_of_val(embeds),
                        reason: format!("non-finite soft_prompt value ({val}) at index {idx}"),
                    });
                }
            }
            Ok(Some((embeds, num_soft)))
        }
        _ => Err(missing_tensor_err(
            "soft_prompt_embeds",
            "soft_prompt_embeds and soft_prompt_dims must both be present or both absent",
        )),
    }
}

fn collect_prefill_inputs<'a>(
    cfg: GemmaLayerConfig,
    discrete_tokens: &[u32],
    soft_prompt: Option<(&'a [f32], usize)>,
) -> Vec<TokenInput<'a>> {
    let total = soft_prompt.map_or(0, |(_, n)| n) + discrete_tokens.len();
    let mut inputs = Vec::with_capacity(total);
    if let Some((embeds, n_soft)) = soft_prompt {
        for s in 0..n_soft {
            inputs.push(TokenInput::SoftEmbed(
                &embeds[s * cfg.hidden_dim..(s + 1) * cfg.hidden_dim],
            ));
        }
    }
    for &tid in discrete_tokens {
        inputs.push(TokenInput::TokenId(tid));
    }
    inputs
}

fn execute_gemma_prefill(
    cfg: GemmaLayerConfig,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let (discrete_tokens, soft_prompt) = if let Some(forced) = ctx.jump_forward_tokens() {
        (forced.to_vec(), None)
    } else {
        let soft = validate_soft_prompt(cfg, ctx)?;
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
            cfg.architecture,
            "prefill_step requires non-empty prompt_tokens or soft_prompt_embeds",
        ));
    }

    let start_pos = ctx.position();
    let end_pos = start_pos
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
    let _ = validate_kv_capacity(cfg, ctx.kv_cache().len(), end_pos)?;

    let cache = get_or_build_model_cache(cfg, weights)?;
    let compute_logits = ctx.compute_logits();
    let mut final_logits = if compute_logits {
        vec![0.0_f32; ctx.logits().len()]
    } else {
        Vec::new()
    };

    if total_tokens == 1 {
        let input = if let Some((embeds, _)) = soft_prompt {
            TokenInput::SoftEmbed(&embeds[..cfg.hidden_dim])
        } else {
            TokenInput::TokenId(discrete_tokens[0])
        };
        let mut scratch = GemmaDecodeScratch::new(cfg);
        let mut moe_scratch = MoEScratch::new(cfg.hidden_dim);
        execute_gemma_token_cached(
            cfg,
            input,
            StepPosition {
                pos: start_pos,
                seq_len: end_pos,
            },
            GemmaTokenRun {
                cache: &cache,
                scratch: &mut scratch,
                moe_scratch: &mut moe_scratch,
                kv_cache: ctx.kv_cache_mut(),
                logits: compute_logits.then_some(&mut final_logits[..]),
                weights,
            },
        )?;
    } else {
        let inputs = collect_prefill_inputs(cfg, &discrete_tokens, soft_prompt);
        let mut batch_scratch = GemmaBatchScratch::new(cfg, total_tokens.min(PREFILL_CHUNK_TOKENS));
        let mut offset = 0usize;
        while offset < total_tokens {
            let chunk_len = (total_tokens - offset).min(PREFILL_CHUNK_TOKENS);
            let is_last = offset + chunk_len == total_tokens;
            execute_gemma_prefill_chunk(
                cfg,
                &inputs[offset..offset + chunk_len],
                start_pos + offset,
                end_pos,
                &cache,
                &mut batch_scratch,
                ctx.kv_cache_mut(),
                (is_last && compute_logits).then_some(&mut final_logits[..]),
                weights,
            )?;
            offset += chunk_len;
        }
    }

    if compute_logits && !final_logits.is_empty() {
        ctx.logits_mut().copy_from_slice(&final_logits);
    }
    ctx.advance_position(total_tokens)?;
    Ok(())
}

fn execute_gemma_decode(
    cfg: GemmaLayerConfig,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let tok = ctx.decode_token().ok_or_else(|| {
        capability_err(
            cfg.architecture,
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
    let _ = validate_kv_capacity(cfg, ctx.kv_cache().len(), end_pos)?;

    let cache = get_or_build_model_cache(cfg, weights)?;
    let mut scratch = GemmaDecodeScratch::new(cfg);
    let mut moe_scratch = MoEScratch::new(cfg.hidden_dim);
    let compute_logits = ctx.compute_logits();
    let mut step_logits = if compute_logits {
        vec![0.0_f32; ctx.logits().len()]
    } else {
        Vec::new()
    };
    execute_gemma_token_cached(
        cfg,
        TokenInput::TokenId(tok),
        StepPosition {
            pos,
            seq_len: end_pos,
        },
        GemmaTokenRun {
            cache: &cache,
            scratch: &mut scratch,
            moe_scratch: &mut moe_scratch,
            kv_cache: ctx.kv_cache_mut(),
            logits: compute_logits.then_some(&mut step_logits[..]),
            weights,
        },
    )?;
    if compute_logits && !step_logits.is_empty() {
        ctx.logits_mut().copy_from_slice(&step_logits);
    }
    ctx.advance_position(1)?;
    Ok(())
}

fn validate_gemma_layer_weights(
    cfg: GemmaLayerConfig,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let _ = require_layer_1d_f32(
        weights,
        cfg.architecture,
        layer,
        "attn_norm.weight",
        &["input_layernorm.weight"],
        cfg.hidden_dim,
    )?;
    let _ = load_attention_views(cfg, layer, weights)?;
    if cfg.use_qk_norm {
        let _ = require_layer_1d_f32(
            weights,
            cfg.architecture,
            layer,
            "attn_q_norm.weight",
            &["self_attn.q_norm.weight"],
            cfg.head_dim,
        )?;
        let _ = require_layer_1d_f32(
            weights,
            cfg.architecture,
            layer,
            "attn_k_norm.weight",
            &["self_attn.k_norm.weight"],
            cfg.head_dim,
        )?;
    }
    let _ = require_layer_1d_f32(
        weights,
        cfg.architecture,
        layer,
        "ffn_norm.weight",
        &["pre_feedforward_layernorm.weight"],
        cfg.hidden_dim,
    )?;
    if let Some(n_exp) = cfg.num_experts {
        let router = lookup_layer_tensor(
            weights,
            layer,
            "ffn_gate_inp.weight",
            &["mlp.gate.weight", "mlp.router.weight", "router.weight"],
        )?;
        let _ = validate_2d_matvec_view(router, cfg.architecture, cfg.hidden_dim, n_exp)?;
        let _ = load_layer_sparse_moe_experts(cfg, layer, n_exp, weights)?;
    } else {
        let _ = load_dense_ffn_views(cfg, layer, weights)?;
    }
    if let Some(ple_dim) = cfg.ple_dim {
        let _ = load_ple_layer_views(cfg, layer, ple_dim, weights)?;
        let _ = require_layer_1d_f32(
            weights,
            cfg.architecture,
            layer,
            "per_layer_post_norm.weight",
            &["post_per_layer_input_norm.weight"],
            cfg.hidden_dim,
        )?;
    }
    Ok(())
}

fn validate_gemma_model_weights(
    recipe: &dyn ArchRecipe,
    cfg: GemmaLayerConfig,
    vocab_size: usize,
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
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

    let embd = lookup_tensor_aliases(weights, TOKEN_EMBD_ALIASES)?;
    if !recipe.supports_quant(embd.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            cfg.architecture,
            embd.name(),
            embd.quant(),
        ));
    }
    let _ = validate_2d_matvec_view(embd, cfg.architecture, cfg.hidden_dim, vocab_size.max(1))?;
    let _ = require_1d_f32(
        weights,
        cfg.architecture,
        OUTPUT_NORM_ALIASES,
        cfg.hidden_dim,
    )?;
    if let Some(head) = try_lookup_tensor_aliases(weights, OUTPUT_HEAD_ALIASES)? {
        let _ = validate_2d_matvec_view(head, cfg.architecture, cfg.hidden_dim, vocab_size.max(1))?;
    }

    for layer in 0..cfg.num_layers {
        validate_gemma_layer_weights(cfg, layer, weights)?;
    }
    Ok(())
}

impl ArchRecipe for GemmaRecipe {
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
        let cfg = self.layer_config()?;
        validate_gemma_model_weights(self, cfg, self.vocab_size, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_prefill(cfg, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_decode(cfg, ctx, weights)
    }
}

impl ArchRecipe for Gemma4Recipe {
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
        let cfg = self.layer_config()?;
        validate_gemma_model_weights(self, cfg, self.vocab_size, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_prefill(cfg, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_decode(cfg, ctx, weights)
    }
}
