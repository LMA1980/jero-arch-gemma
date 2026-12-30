//! `jero-arch-gemma`: Google Gemma 2, Gemma 3, Gemma 3n, `FunctionGemma`, and Gemma 4 architecture
//! recipes for the `SpacemiT` K3 platform.
//!
//! Implements [`ArchRecipe`] for Gemma 2, Gemma 3, `FunctionGemma`, and Gemma 4 topologies,
//! integrating:
//! - Unit-offset `(1.0 + w)` `RMSNorm` (`gemma2`/`gemma3`) and direct `RMSNorm` (`gemma4`),
//! - Per-head QK-normalization and scale-free `V` `RMSNorm` (`gemma4`),
//! - `GeGLU` FFN activations and attention/final logit softcapping (`gemma2`/`gemma4`),
//! - Interleaved local sliding-window cyclic KV rings and global full-context attention
//!   with per-layer `sliding_window_pattern`, `key_length_swa`, KV-sharing layers, dual `RoPE`
//!   frequencies (`10_000.0` local vs `1_000_000.0` global), and proportional `RoPE`,
//! - Zero-copy quantized Gemma 4 Edge (`E2B`/`E4B`) Per-Layer Embeddings (`PLE`) with
//!   `per_layer_model_proj` and `per_layer_proj_norm`,
//! - Gemma-4-26B-A4B dual-branch Sparse `MoE` (shared dense `GeGLU` MLP + top-`k` routed experts
//!   with `ffn_gate_inp.scale`, `post_ffw_norm_{1,2}`, `pre_ffw_norm_2`, and `ffn_gate_up_exps`),
//! - Strict fail-closed `ModelWeights` lookup across `GGUF` and `SafeTensors` naming (ADR-045), and
//! - Layer 0 `ExecutionContext::soft_prompt_embeds()` prefix conditioning for VLM pipelines.

#![deny(unsafe_op_in_unsafe_fn)]

mod cache;
mod gemma3n;
mod gemma4;
mod weights;

#[cfg(test)]
mod tests;

use std::cell::RefCell;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
    SafeTensorsFile, TensorDescriptor, TensorView,
};
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, PreQuantizedInput, RopeScalingConfig, RopeType,
    VectorKernel, apply_rope_with_inv_freq_and_layout, dequantize_token_row, geglu_f32,
    gqa_causal_attention_prefill_f32, logit_softcap_tanh_inplace, rmsnorm_unit_offset,
};
#[cfg(not(miri))]
use jero_kernels_rvv::{
    gemv_prequant_group_q8_0, gemv_prequant_group_q8k, quantize_row_q8_0, quantize_row_q8_k,
};

use cache::{
    CachedExpertNames, CachedLayerTensors, GemmaDecodeScratch, GemmaModelCache,
    get_or_build_model_cache,
};
pub use gemma3n::{
    AltUpConfig, Gemma3nRecipe, MatFormerFfnSlice, PleAccessClass, PleTokenByteRange,
    apply_altup_correct, apply_altup_predict, apply_gaussian_sparsity_inplace,
    apply_laurel_residual, classify_ple_tensor_access, compute_matformer_ffn_batch,
    lookup_gemma3n_ple_token_layer, ple_token_byte_range,
};
use gemma4::{
    apply_scale_free_rmsnorm_heads_inplace, apply_scale_free_rmsnorm_vec,
    compute_projected_ple_inputs, hydrate_gemma4_from_gguf, hydrate_gemma4_from_safetensors,
    infer_gemma4_tensor_geometry,
};
pub use weights::matvec_any;
use weights::{
    OUTPUT_HEAD_ALIASES, OUTPUT_NORM_ALIASES, PLE_EMBD_ALIASES, PLE_MODEL_PROJ_ALIASES,
    PLE_PROJ_NORM_ALIASES, TOKEN_EMBD_ALIASES, capability_err, embed_token_hidden_into,
    is_supported_gemma_quant, lookup_layer_tensor, lookup_tensor_aliases, matmul_prequant_any,
    missing_tensor_err, require_1d_f32, require_layer_1d_f32, require_layer_2d_matvec,
    tensor_bounds_err, try_lookup_layer_tensor, try_lookup_tensor_aliases, validate_2d_matvec_view,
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

pub(crate) fn infer_ple_row_width(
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

    let mut prequant = PreQuantizedInput::new();
    let mut gate_out = vec![0.0_f32; ple_dim];
    prequant.begin_batch(1, hidden_dim);
    matmul_prequant_any(&mut gate_out, ple_inp_gate, hidden, &mut prequant, 1)?;

    let mut gated = vec![0.0_f32; ple_dim];
    geglu_f32(&mut gated, &gate_out, layer_ple)?;

    let mut proj_out = vec![0.0_f32; hidden_dim];
    prequant.begin_batch(1, ple_dim);
    matmul_prequant_any(&mut proj_out, ple_proj, &gated, &mut prequant, 1)?;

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
    dispatch_sparse_moe_dual_with_scratch(
        out,
        hidden,
        hidden,
        1,
        router_weight,
        experts,
        None,
        top_k,
        &mut scratch,
    )
}

struct MoEScratch {
    router_logits: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    batch_in: Vec<f32>,
    batch_out: Vec<f32>,
    expert_buckets: Vec<Vec<(usize, f32)>>,
    router_prequant: PreQuantizedInput,
    input_prequant: PreQuantizedInput,
    act_prequant: PreQuantizedInput,
}

impl MoEScratch {
    fn new(hidden_dim: usize) -> Self {
        Self {
            router_logits: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            act: Vec::new(),
            expert_out: vec![0.0_f32; hidden_dim],
            batch_in: Vec::new(),
            batch_out: Vec::new(),
            expert_buckets: Vec::new(),
            router_prequant: PreQuantizedInput::new(),
            input_prequant: PreQuantizedInput::new(),
            act_prequant: PreQuantizedInput::new(),
        }
    }

    fn ensure_capacity(&mut self, hidden_dim: usize) {
        if self.expert_out.len() != hidden_dim {
            self.expert_out.resize(hidden_dim, 0.0_f32);
        }
        self.router_prequant.begin_batch(0, 0);
        self.input_prequant.begin_batch(0, 0);
        self.act_prequant.begin_batch(0, 0);
    }
}

struct GemmaTlsDecode {
    decode: GemmaDecodeScratch,
    moe: MoEScratch,
}

thread_local! {
    static GEMMA_TLS_DECODE: RefCell<Option<GemmaTlsDecode>> = const { RefCell::new(None) };
}

fn with_tls_decode_scratch<R>(
    cfg: &GemmaLayerConfig<'_>,
    f: impl FnOnce(&mut GemmaDecodeScratch, &mut MoEScratch) -> R,
) -> R {
    GEMMA_TLS_DECODE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let state = guard.get_or_insert_with(|| GemmaTlsDecode {
                decode: GemmaDecodeScratch::new(cfg),
                moe: MoEScratch::new(cfg.hidden_dim),
            });
            state.decode.ensure_capacity(cfg);
            state.moe.ensure_capacity(cfg.hidden_dim);
            f(&mut state.decode, &mut state.moe)
        } else {
            let mut decode = GemmaDecodeScratch::new(cfg);
            let mut moe = MoEScratch::new(cfg.hidden_dim);
            f(&mut decode, &mut moe)
        }
    })
}

fn with_tls_moe_scratch<R>(hidden_dim: usize, f: impl FnOnce(&mut MoEScratch) -> R) -> R {
    GEMMA_TLS_DECODE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut()
            && let Some(state) = guard.as_mut()
        {
            state.moe.ensure_capacity(hidden_dim);
            f(&mut state.moe)
        } else {
            let mut moe = MoEScratch::new(hidden_dim);
            f(&mut moe)
        }
    })
}

fn validate_moe_dispatch_inputs(
    out: &[f32],
    router_inputs: &[f32],
    expert_inputs: &[f32],
    m: usize,
    router_weight: &TensorView<'_>,
    experts: &[ExpertWeights<'_>],
    top_k: usize,
) -> Result<usize, K3Error> {
    if m == 0
        || router_inputs.is_empty()
        || router_inputs.len() % m != 0
        || expert_inputs.len() != router_inputs.len()
        || out.len() != router_inputs.len()
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: router_weight.name().to_owned(),
            offset: router_weight.offset(),
            byte_len: size_of_val(out),
            buffer_len: size_of_val(expert_inputs),
            reason: format!(
                "MoE batch m={m} slice mismatch: out={}, router_in={}, expert_in={}",
                out.len(),
                router_inputs.len(),
                expert_inputs.len()
            ),
        });
    }
    let hidden_dim = router_inputs.len() / m;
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
    Ok(hidden_dim)
}

fn validate_expert_views(exp: &ExpertWeights<'_>, hidden_dim: usize) -> Result<usize, K3Error> {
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
    Ok(ffn_dim)
}

fn dispatch_sparse_moe_single_token(
    out: &mut [f32],
    expert_inputs: &[f32],
    hidden_dim: usize,
    experts: &[ExpertWeights<'_>],
    down_exps_scale: Option<&[f32]>,
    top_k: usize,
    scratch: &mut MoEScratch,
) -> Result<(), K3Error> {
    let selected = select_top_k_experts(&scratch.router_logits, top_k, true);
    scratch.expert_out.resize(hidden_dim, 0.0_f32);
    scratch.input_prequant.begin_batch(1, hidden_dim);
    for (expert_idx, gate_weight) in selected {
        let exp = &experts[expert_idx];
        let ffn_dim = validate_expert_views(exp, hidden_dim)?;
        scratch.gate.resize(ffn_dim, 0.0_f32);
        scratch.up.resize(ffn_dim, 0.0_f32);
        scratch.act.resize(ffn_dim, 0.0_f32);
        matmul_prequant_any(
            &mut scratch.gate,
            &exp.gate,
            expert_inputs,
            &mut scratch.input_prequant,
            1,
        )?;
        matmul_prequant_any(
            &mut scratch.up,
            &exp.up,
            expert_inputs,
            &mut scratch.input_prequant,
            1,
        )?;
        geglu_f32(&mut scratch.act, &scratch.gate, &scratch.up)?;
        scratch.act_prequant.begin_batch(1, ffn_dim);
        matmul_prequant_any(
            &mut scratch.expert_out,
            &exp.down,
            &scratch.act,
            &mut scratch.act_prequant,
            1,
        )?;
        let scale = down_exps_scale
            .and_then(|s| s.get(expert_idx).copied())
            .unwrap_or(1.0_f32);
        let weight = gate_weight * scale;
        for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
            *dst += weight * src;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MoE execution groups token rows by active expert for GEMM"
)]
fn dispatch_sparse_moe_batched(
    out: &mut [f32],
    expert_inputs: &[f32],
    m: usize,
    hidden_dim: usize,
    experts: &[ExpertWeights<'_>],
    down_exps_scale: Option<&[f32]>,
    top_k: usize,
    scratch: &mut MoEScratch,
) -> Result<(), K3Error> {
    let n_exp = experts.len();
    if scratch.expert_buckets.len() < n_exp {
        scratch.expert_buckets.resize_with(n_exp, Vec::new);
    }
    for bucket in &mut scratch.expert_buckets[..n_exp] {
        bucket.clear();
    }
    for t in 0..m {
        let logits_t = &scratch.router_logits[t * n_exp..(t + 1) * n_exp];
        for (expert_idx, gate_weight) in select_top_k_experts(logits_t, top_k, true) {
            scratch.expert_buckets[expert_idx].push((t, gate_weight));
        }
    }

    for (expert_idx, exp) in experts.iter().enumerate() {
        let count = scratch.expert_buckets[expert_idx].len();
        if count == 0 {
            continue;
        }
        let ffn_dim = validate_expert_views(exp, hidden_dim)?;
        scratch.batch_in.resize(count * hidden_dim, 0.0_f32);
        scratch.batch_out.resize(count * hidden_dim, 0.0_f32);
        scratch.gate.resize(count * ffn_dim, 0.0_f32);
        scratch.up.resize(count * ffn_dim, 0.0_f32);
        scratch.act.resize(count * ffn_dim, 0.0_f32);

        for (local_i, &(tok, _)) in scratch.expert_buckets[expert_idx].iter().enumerate() {
            scratch.batch_in[local_i * hidden_dim..(local_i + 1) * hidden_dim]
                .copy_from_slice(&expert_inputs[tok * hidden_dim..(tok + 1) * hidden_dim]);
        }

        scratch.input_prequant.begin_batch(count, hidden_dim);
        matmul_prequant_any(
            &mut scratch.gate[..count * ffn_dim],
            &exp.gate,
            &scratch.batch_in[..count * hidden_dim],
            &mut scratch.input_prequant,
            count,
        )?;
        matmul_prequant_any(
            &mut scratch.up[..count * ffn_dim],
            &exp.up,
            &scratch.batch_in[..count * hidden_dim],
            &mut scratch.input_prequant,
            count,
        )?;
        geglu_f32(
            &mut scratch.act[..count * ffn_dim],
            &scratch.gate[..count * ffn_dim],
            &scratch.up[..count * ffn_dim],
        )?;
        scratch.act_prequant.begin_batch(count, ffn_dim);
        matmul_prequant_any(
            &mut scratch.batch_out[..count * hidden_dim],
            &exp.down,
            &scratch.act[..count * ffn_dim],
            &mut scratch.act_prequant,
            count,
        )?;

        let exp_scale = down_exps_scale
            .and_then(|s| s.get(expert_idx).copied())
            .unwrap_or(1.0_f32);
        for (local_i, &(tok, gate_weight)) in scratch.expert_buckets[expert_idx].iter().enumerate()
        {
            let weight = gate_weight * exp_scale;
            let src = &scratch.batch_out[local_i * hidden_dim..(local_i + 1) * hidden_dim];
            let dst = &mut out[tok * hidden_dim..(tok + 1) * hidden_dim];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += weight * s;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "MoE dispatch takes separate router/expert activations for Gemma4 dual-branch routing"
)]
fn dispatch_sparse_moe_dual_with_scratch(
    out: &mut [f32],
    router_inputs: &[f32],
    expert_inputs: &[f32],
    m: usize,
    router_weight: &TensorView<'_>,
    experts: &[ExpertWeights<'_>],
    down_exps_scale: Option<&[f32]>,
    top_k: usize,
    scratch: &mut MoEScratch,
) -> Result<(), K3Error> {
    let hidden_dim = validate_moe_dispatch_inputs(
        out,
        router_inputs,
        expert_inputs,
        m,
        router_weight,
        experts,
        top_k,
    )?;
    let n_exp = experts.len();
    scratch.router_logits.resize(m * n_exp, 0.0_f32);
    scratch.router_prequant.begin_batch(m, hidden_dim);
    matmul_prequant_any(
        &mut scratch.router_logits,
        router_weight,
        router_inputs,
        &mut scratch.router_prequant,
        m,
    )?;
    for (idx, &val) in scratch.router_logits.iter().enumerate() {
        if !val.is_finite() {
            return Err(capability_err(
                "gemma4",
                format!("non-finite MoE router logit {val} at index {idx}"),
            ));
        }
    }

    out.fill(0.0);
    if m == 1 {
        dispatch_sparse_moe_single_token(
            out,
            expert_inputs,
            hidden_dim,
            experts,
            down_exps_scale,
            top_k,
            scratch,
        )
    } else {
        dispatch_sparse_moe_batched(
            out,
            expert_inputs,
            m,
            hidden_dim,
            experts,
            down_exps_scale,
            top_k,
            scratch,
        )
    }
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

    fn layer_config(&self) -> Result<GemmaLayerConfig<'_>, K3Error> {
        let cfg = GemmaLayerConfig {
            architecture: self.architecture,
            is_gemma4: false,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            expert_ffn_dim: None,
            ffn_dim_per_layer: &[],
            use_double_wide_mlp: false,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            n_heads_q_per_layer: &[],
            n_heads_kv_per_layer: &[],
            head_dim: self.head_dim,
            head_dim_swa: None,
            rotary_dim: None,
            rotary_dim_swa: None,
            sliding_window_pattern: &[],
            shared_kv_layers: 0,
            rms_eps: self.rms_eps,
            rope_freq_base_local: self.rope_freq_base_local,
            rope_freq_base_global: self.rope_freq_base_global,
            rope_scaling_factor_global: self.rope_scaling_factor_global,
            sliding_window: self.sliding_window,
            attn_scale: self.attn_scale,
            attn_logit_softcap: self.attn_logit_softcap,
            final_logit_softcap: self.final_logit_softcap,
            use_qk_norm: self.use_qk_norm,
            norm_mode: RmsNormMode::from_unit_offset(self.use_unit_offset_norm),
            ple_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Google Gemma 4 architecture recipe supporting dense+PLE (`E2B`/`E4B`), dense (`31B`),
/// and dual-branch Sparse `MoE` (`26B-A4B`).
#[derive(Debug, Clone)]
pub struct Gemma4Recipe {
    /// Exact architecture identifier (`"gemma4"`).
    pub architecture: &'static str,
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Shared dense feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Optional routed `MoE` expert feed-forward intermediate dimension (`expert_feed_forward_length`).
    pub expert_ffn_dim: Option<usize>,
    /// Optional per-layer dense `ffn_dim` overrides (e.g. `use_double_wide_mlp`).
    pub ffn_dim_per_layer: Vec<usize>,
    /// Enables doubled dense MLP width on KV-shared layers (`layer >= n_layer_kv_from_start`).
    pub use_double_wide_mlp: bool,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value head count (GQA/MQA).
    pub n_heads_kv: usize,
    /// Optional per-layer query attention head counts.
    pub n_heads_q_per_layer: Vec<usize>,
    /// Optional per-layer key/value attention head counts.
    pub n_heads_kv_per_layer: Vec<usize>,
    /// Global attention per-head dimension (`512` on Gemma 4).
    pub head_dim: usize,
    /// Optional sliding-window attention per-head dimension (`256` on Gemma 4; defaults to `head_dim`).
    pub head_dim_swa: Option<usize>,
    /// Optional rotary dimension count on global layers (`partial_rotary_factor * head_dim`).
    pub rotary_dim: Option<usize>,
    /// Optional rotary dimension count on `SWA` layers.
    pub rotary_dim_swa: Option<usize>,
    /// Optional per-layer `is_swa` flags (`true` = `SWA` local, `false` = global full attention).
    pub sliding_window_pattern: Vec<bool>,
    /// Number of trailing layers that reuse KV cache from the last matching non-shared layer.
    pub shared_kv_layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Direct `RMSNorm` epsilon.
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
    /// Optional explicit attention score scale (`1.0` for Gemma 4).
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
    /// Creates a baseline `gemma4` architecture recipe with 5:1 hybrid local/global attention
    /// and upstream `f_attention_scale = 1.0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "gemma4",
            num_layers: 36,
            hidden_dim: 2560,
            ffn_dim: 10_240,
            expert_ffn_dim: None,
            ffn_dim_per_layer: Vec::new(),
            use_double_wide_mlp: false,
            n_heads_q: 8,
            n_heads_kv: 4,
            n_heads_q_per_layer: Vec::new(),
            n_heads_kv_per_layer: Vec::new(),
            head_dim: 256,
            head_dim_swa: None,
            rotary_dim: None,
            rotary_dim_swa: None,
            sliding_window_pattern: Vec::new(),
            shared_kv_layers: 0,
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
            attn_scale: Some(1.0),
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
        if let Some(rot) = metadata
            .rope_dimension_count()
            .filter(|&d| d >= 2 && d % 2 == 0)
        {
            recipe.rotary_dim = Some(rot);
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
        if let Some(n_exp) = metadata.expert_count().filter(|&v| v > 0) {
            recipe.num_experts = Some(n_exp);
        }
        if let Some(top_k) = metadata.expert_used_count().filter(|&v| v > 0) {
            recipe.num_experts_per_tok = Some(top_k);
        }
        if let Some(exp_ff) = metadata.expert_feed_forward_length().filter(|&v| v > 0) {
            recipe.expert_ffn_dim = Some(exp_ff);
        }
        if let Some(ple_gate) = find_desc_layer0(
            metadata.tensors(),
            "per_layer_inp_gate.weight",
            &["inp_gate.weight", "per_layer_input_gate.weight"],
        ) && let Some(ple_dim) = infer_other_2d_dim(ple_gate, recipe.hidden_dim)
        {
            recipe.ple_dim = Some(ple_dim);
        }
        infer_gemma4_tensor_geometry(metadata.tensors(), &mut recipe);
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
        hydrate_gemma4_from_gguf(gguf, &mut recipe);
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
        hydrate_gemma4_from_safetensors(st, &mut recipe);
        Ok(recipe)
    }

    /// Returns `true` when `layer_idx` uses global full-context attention (`!is_swa_layer(layer_idx)`).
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

    /// Returns the per-head dimension for `layer_idx` (`head_dim_swa` on `SWA` layers, `head_dim` on global layers).
    #[must_use]
    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_swa_layer(layer_idx) {
            self.head_dim_swa.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    /// Returns the rotary dimension count for `layer_idx`.
    #[must_use]
    pub fn layer_rotary_dim(&self, layer_idx: usize) -> usize {
        let hd = self.layer_head_dim(layer_idx);
        if self.is_swa_layer(layer_idx) {
            self.rotary_dim_swa.unwrap_or(hd).min(hd)
        } else {
            self.rotary_dim.unwrap_or(hd).min(hd)
        }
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

    /// Returns the dense feed-forward intermediate dimension for `layer_idx`.
    #[must_use]
    pub fn layer_ffn_dim(&self, layer_idx: usize) -> usize {
        if let Some(&w) = self.ffn_dim_per_layer.get(layer_idx).filter(|&&v| v > 0) {
            return w;
        }
        if self.use_double_wide_mlp && !self.has_kv(layer_idx) {
            self.ffn_dim.saturating_mul(2)
        } else {
            self.ffn_dim
        }
    }

    /// Returns the number of leading layers that own independent KV projections/caches.
    #[must_use]
    pub const fn n_layer_kv_from_start(&self) -> usize {
        self.num_layers.saturating_sub(self.shared_kv_layers)
    }

    /// Returns `true` when `layer_idx` computes and writes its own KV cache.
    #[must_use]
    pub const fn has_kv(&self, layer_idx: usize) -> bool {
        layer_idx < self.n_layer_kv_from_start()
    }

    /// Returns the source layer whose KV cache `layer_idx` reuses, or `None` if `layer_idx` owns its KV.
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

    /// Returns the layer-appropriate `RoPE` base frequency (`1_000_000.0` global vs `10_000.0` local).
    #[must_use]
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_global_layer(layer_idx) {
            self.rope_freq_base_global
        } else {
            self.rope_freq_base_local
        }
    }

    fn layer_config(&self) -> Result<GemmaLayerConfig<'_>, K3Error> {
        let cfg = GemmaLayerConfig {
            architecture: self.architecture,
            is_gemma4: true,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            expert_ffn_dim: self.expert_ffn_dim,
            ffn_dim_per_layer: &self.ffn_dim_per_layer,
            use_double_wide_mlp: self.use_double_wide_mlp,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            n_heads_q_per_layer: &self.n_heads_q_per_layer,
            n_heads_kv_per_layer: &self.n_heads_kv_per_layer,
            head_dim: self.head_dim,
            head_dim_swa: self.head_dim_swa,
            rotary_dim: self.rotary_dim,
            rotary_dim_swa: self.rotary_dim_swa,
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
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

pub(crate) struct HydratedCommon {
    pub(crate) num_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab_size: usize,
    pub(crate) rms_eps: Option<f32>,
    pub(crate) rope_freq_base: Option<f32>,
    pub(crate) sliding_window: Option<usize>,
    pub(crate) attn_logit_softcap: Option<f32>,
    pub(crate) final_logit_softcap: Option<f32>,
}

impl HydratedCommon {
    pub(crate) fn from_metadata(metadata: &ModelMetadata) -> Self {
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

pub(crate) fn parse_st_f32(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<f32> {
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

pub(crate) fn parse_st_usize(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<usize> {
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

pub(crate) fn parse_gguf_linear_rope_factor(gguf: &GgufFile<'_>) -> Option<f32> {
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

pub(crate) fn parse_gguf_attn_scale(gguf: &GgufFile<'_>) -> Option<f32> {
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

pub(crate) fn parse_st_linear_rope_factor(st: &SafeTensorsFile<'_>) -> Option<f32> {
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

pub(crate) fn parse_st_attn_scale(st: &SafeTensorsFile<'_>) -> Option<f32> {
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

pub(crate) fn find_desc_layer0<'a>(
    tensors: &'a [TensorDescriptor],
    gguf_suffix: &str,
    hf_suffixes: &[&str],
) -> Option<&'a TensorDescriptor> {
    let gguf_name = format!("blk.0.{gguf_suffix}");
    if let Some(desc) = tensors.iter().find(|t| t.name() == gguf_name) {
        return Some(desc);
    }
    for alias_suffix in hf_suffixes {
        let alias_name = format!("blk.0.{alias_suffix}");
        if let Some(desc) = tensors.iter().find(|t| t.name() == alias_name) {
            return Some(desc);
        }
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

pub(crate) fn infer_other_2d_dim(desc: &TensorDescriptor, known_dim: usize) -> Option<usize> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RmsNormMode {
    Direct,
    UnitOffset,
}

impl RmsNormMode {
    pub(crate) const fn from_unit_offset(unit_offset: bool) -> Self {
        if unit_offset {
            Self::UnitOffset
        } else {
            Self::Direct
        }
    }

    pub(crate) const fn is_unit_offset(self) -> bool {
        matches!(self, Self::UnitOffset)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmaLayerConfig<'a> {
    pub(crate) architecture: &'static str,
    pub(crate) is_gemma4: bool,
    pub(crate) num_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) expert_ffn_dim: Option<usize>,
    pub(crate) ffn_dim_per_layer: &'a [usize],
    pub(crate) use_double_wide_mlp: bool,
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) n_heads_q_per_layer: &'a [usize],
    pub(crate) n_heads_kv_per_layer: &'a [usize],
    pub(crate) head_dim: usize,
    pub(crate) head_dim_swa: Option<usize>,
    pub(crate) rotary_dim: Option<usize>,
    pub(crate) rotary_dim_swa: Option<usize>,
    pub(crate) sliding_window_pattern: &'a [bool],
    pub(crate) shared_kv_layers: usize,
    pub(crate) rms_eps: f32,
    pub(crate) rope_freq_base_local: f32,
    pub(crate) rope_freq_base_global: f32,
    pub(crate) rope_scaling_factor_global: Option<f32>,
    pub(crate) sliding_window: usize,
    pub(crate) attn_scale: Option<f32>,
    pub(crate) attn_logit_softcap: Option<f32>,
    pub(crate) final_logit_softcap: Option<f32>,
    pub(crate) use_qk_norm: bool,
    pub(crate) norm_mode: RmsNormMode,
    pub(crate) ple_dim: Option<usize>,
    pub(crate) num_experts: Option<usize>,
    pub(crate) num_experts_per_tok: Option<usize>,
}

impl GemmaLayerConfig<'_> {
    fn validate_scalars(&self) -> Result<(), K3Error> {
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
        if self.expert_ffn_dim == Some(0) {
            return Err(capability_err(arch, "expert_ffn_dim must be > 0"));
        }
        if self.head_dim < 2 || self.head_dim % 2 != 0 {
            return Err(capability_err(
                arch,
                format!("head_dim ({}) must be even and >= 2", self.head_dim),
            ));
        }
        if let Some(hd_swa) = self.head_dim_swa
            && (hd_swa < 2 || hd_swa % 2 != 0)
        {
            return Err(capability_err(
                arch,
                format!("head_dim_swa ({hd_swa}) must be even and >= 2"),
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
        Ok(())
    }

    fn validate_optional_params(&self) -> Result<(), K3Error> {
        let arch = self.architecture;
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
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<(), K3Error> {
        let arch = self.architecture;
        self.validate_scalars()?;
        self.validate_optional_params()?;

        if self.shared_kv_layers >= self.num_layers {
            return Err(capability_err(
                arch,
                format!(
                    "shared_kv_layers ({}) must be < num_layers ({})",
                    self.shared_kv_layers, self.num_layers
                ),
            ));
        }
        for l in 0..self.num_layers {
            let nq = self.layer_n_heads_q(l);
            let nkv = self.layer_n_heads_kv(l);
            if nq == 0 || nkv == 0 || nq % nkv != 0 {
                return Err(capability_err(
                    arch,
                    format!("layer {l} invalid GQA head counts: n_heads_q={nq}, n_heads_kv={nkv}"),
                ));
            }
            let hd = self.layer_head_dim(l);
            let rot = self.layer_rotary_dim(l);
            if rot < 2 || rot % 2 != 0 || rot > hd {
                return Err(capability_err(
                    arch,
                    format!("layer {l} invalid rotary_dim ({rot}) for head_dim ({hd})"),
                ));
            }
            if !self.has_kv(l) {
                let Some(src) = self.kv_source_layer(l) else {
                    return Err(capability_err(
                        arch,
                        format!(
                            "KV-sharing layer {l} has no preceding non-shared layer of matching SWA type"
                        ),
                    ));
                };
                if self.layer_n_heads_kv(src) != self.layer_n_heads_kv(l) {
                    return Err(capability_err(
                        arch,
                        format!(
                            "KV-sharing layer {l} n_heads_kv ({}) does not match source layer {src} ({})",
                            self.layer_n_heads_kv(l),
                            self.layer_n_heads_kv(src),
                        ),
                    ));
                }
            }
        }
        if let Some(ple_dim) = self.ple_dim
            && ple_dim.checked_mul(self.num_layers).is_none()
        {
            return Err(capability_err(
                arch,
                "ple_dim * num_layers overflowed usize",
            ));
        }
        Ok(())
    }

    pub(crate) fn is_global_layer(&self, layer: usize) -> bool {
        if !self.sliding_window_pattern.is_empty() {
            return !self.sliding_window_pattern[layer % self.sliding_window_pattern.len()];
        }
        if matches!(self.architecture.as_bytes(), b"gemma2") {
            layer % 2 == 1
        } else {
            (layer + 1) % 6 == 0
        }
    }

    pub(crate) fn is_swa_layer(&self, layer: usize) -> bool {
        !self.is_global_layer(layer)
    }

    pub(crate) fn layer_head_dim(&self, layer: usize) -> usize {
        if self.is_swa_layer(layer) {
            self.head_dim_swa.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub(crate) fn layer_rotary_dim(&self, layer: usize) -> usize {
        let hd = self.layer_head_dim(layer);
        if self.is_swa_layer(layer) {
            self.rotary_dim_swa.unwrap_or(hd).min(hd)
        } else {
            self.rotary_dim.unwrap_or(hd).min(hd)
        }
    }

    pub(crate) fn layer_n_heads_q(&self, layer: usize) -> usize {
        self.n_heads_q_per_layer
            .get(layer)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.n_heads_q)
    }

    pub(crate) fn layer_n_heads_kv(&self, layer: usize) -> usize {
        self.n_heads_kv_per_layer
            .get(layer)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.n_heads_kv)
    }

    pub(crate) fn layer_ffn_dim(&self, layer: usize) -> usize {
        if let Some(&w) = self.ffn_dim_per_layer.get(layer).filter(|&&v| v > 0) {
            return w;
        }
        if self.use_double_wide_mlp && !self.has_kv(layer) {
            self.ffn_dim.saturating_mul(2)
        } else {
            self.ffn_dim
        }
    }

    pub(crate) fn max_head_dim(&self) -> usize {
        (0..self.num_layers)
            .map(|l| self.layer_head_dim(l))
            .max()
            .unwrap_or(self.head_dim)
    }

    pub(crate) fn max_q_dim(&self) -> usize {
        (0..self.num_layers)
            .map(|l| self.layer_n_heads_q(l) * self.layer_head_dim(l))
            .max()
            .unwrap_or(self.n_heads_q * self.head_dim)
    }

    pub(crate) fn max_kv_dim(&self) -> usize {
        (0..self.num_layers)
            .map(|l| self.layer_n_heads_kv(l) * self.layer_head_dim(l))
            .max()
            .unwrap_or(self.n_heads_kv * self.head_dim)
    }

    pub(crate) fn max_dense_ffn_dim(&self) -> usize {
        (0..self.num_layers)
            .map(|l| self.layer_ffn_dim(l))
            .max()
            .unwrap_or(self.ffn_dim)
    }

    pub(crate) const fn n_layer_kv_from_start(&self) -> usize {
        self.num_layers.saturating_sub(self.shared_kv_layers)
    }

    pub(crate) const fn has_kv(&self, layer: usize) -> bool {
        layer < self.n_layer_kv_from_start()
    }

    pub(crate) fn kv_source_layer(&self, layer: usize) -> Option<usize> {
        let kv_from_start = self.n_layer_kv_from_start();
        if layer < kv_from_start || layer >= self.num_layers {
            return None;
        }
        let target_swa = self.is_swa_layer(layer);
        (0..kv_from_start)
            .rev()
            .find(|&src| self.is_swa_layer(src) == target_swa)
    }

    pub(crate) fn has_kv_consumers(&self, layer: usize) -> bool {
        if !self.has_kv(layer) || self.shared_kv_layers == 0 {
            return false;
        }
        (self.n_layer_kv_from_start()..self.num_layers)
            .any(|consumer| self.kv_source_layer(consumer) == Some(layer))
    }

    pub(crate) fn rope_theta_and_scaling(&self, layer: usize) -> (f32, Option<RopeScalingConfig>) {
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

    fn effective_attn_scale(&self, layer: usize) -> f32 {
        let hd = self.layer_head_dim(layer);
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        self.attn_scale
            .unwrap_or_else(|| 1.0_f32 / (hd as f32).sqrt())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TokenInput<'a> {
    TokenId(u32),
    SoftEmbed(&'a [f32]),
}

pub(crate) const PREFILL_CHUNK_TOKENS: usize = 512;

pub(crate) fn validate_kv_capacity(
    cfg: &GemmaLayerConfig<'_>,
    kv_cache_len: usize,
    end_pos: usize,
) -> Result<(usize, usize), K3Error> {
    let max_kv_dim = cfg.max_kv_dim();
    let layer_stride = kv_cache_len / cfg.num_layers;
    let capacity_slots = layer_stride / (2 * max_kv_dim);
    if capacity_slots == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: cfg.num_layers * 2 * max_kv_dim * size_of::<f32>(),
            buffer_len: kv_cache_len * size_of::<f32>(),
            reason: format!(
                "kv_cache length {kv_cache_len} is too small for {} layers * 2 * kv_dim({max_kv_dim})",
                cfg.num_layers
            ),
        });
    }
    let has_global_layer = (0..cfg.num_layers).any(|l| cfg.is_global_layer(l));
    if (has_global_layer || cfg.shared_kv_layers > 0) && end_pos > capacity_slots {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: end_pos,
            max_context_tokens: capacity_slots,
        });
    }
    Ok((layer_stride, capacity_slots))
}

pub(crate) struct AttentionViews<'a> {
    pub(crate) q_or_fused: TensorView<'a>,
    pub(crate) k: Option<TensorView<'a>>,
    pub(crate) v: Option<TensorView<'a>>,
    pub(crate) o: TensorView<'a>,
    pub(crate) is_fused: bool,
}

fn load_optional_v_view<'w>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    kv_dim: usize,
    weights: &'w dyn ModelWeights,
) -> Result<Option<TensorView<'w>>, K3Error> {
    if cfg.is_gemma4 {
        match try_lookup_layer_tensor(
            weights,
            layer,
            "attn_v.weight",
            &["self_attn.v_proj.weight"],
        )? {
            Some(view) => Ok(Some(validate_2d_matvec_view(
                view,
                cfg.architecture,
                cfg.hidden_dim,
                kv_dim,
            )?)),
            None => Ok(None),
        }
    } else {
        Ok(Some(require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_v.weight",
            &["self_attn.v_proj.weight"],
            cfg.hidden_dim,
            kv_dim,
        )?))
    }
}

pub(crate) fn load_attention_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &'a dyn ModelWeights,
) -> Result<AttentionViews<'a>, K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let q_dim = cfg.layer_n_heads_q(layer) * head_dim;
    let kv_dim = cfg.layer_n_heads_kv(layer) * head_dim;
    let o = require_layer_2d_matvec(
        weights,
        cfg.architecture,
        layer,
        "attn_output.weight",
        &["self_attn.o_proj.weight"],
        q_dim,
        cfg.hidden_dim,
    )?;

    if !cfg.has_kv(layer) {
        let q = require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "attn_q.weight",
            &["self_attn.q_proj.weight"],
            cfg.hidden_dim,
            q_dim,
        )?;
        return Ok(AttentionViews {
            q_or_fused: q,
            k: None,
            v: None,
            o,
            is_fused: false,
        });
    }

    if let Some(qkv_view) = try_lookup_layer_tensor(
        weights,
        layer,
        "attn_qkv.weight",
        &["self_attn.qkv_proj.weight"],
    )? && try_lookup_layer_tensor(
        weights,
        layer,
        "attn_q.weight",
        &["self_attn.q_proj.weight"],
    )?
    .is_none()
    {
        let qkv = validate_2d_matvec_view(
            qkv_view,
            cfg.architecture,
            cfg.hidden_dim,
            q_dim + 2 * kv_dim,
        )?;
        return Ok(AttentionViews {
            q_or_fused: qkv,
            k: None,
            v: None,
            o,
            is_fused: true,
        });
    }

    let q = require_layer_2d_matvec(
        weights,
        cfg.architecture,
        layer,
        "attn_q.weight",
        &["self_attn.q_proj.weight"],
        cfg.hidden_dim,
        q_dim,
    )?;
    let k = require_layer_2d_matvec(
        weights,
        cfg.architecture,
        layer,
        "attn_k.weight",
        &["self_attn.k_proj.weight"],
        cfg.hidden_dim,
        kv_dim,
    )?;
    let v = load_optional_v_view(cfg, layer, kv_dim, weights)?;

    Ok(AttentionViews {
        q_or_fused: q,
        k: Some(k),
        v,
        o,
        is_fused: false,
    })
}

fn apply_norm(out: &mut [f32], input: &[f32], weight: &[f32], eps: f32) -> Result<(), K3Error> {
    BaselineKernel::new().rmsnorm(out, input, weight, eps)
}

fn apply_cached_qk_norm(
    head_dim: usize,
    rms_eps: f32,
    layer_norms: &cache::CachedLayerNorms,
    q: &mut [f32],
    k: Option<&mut [f32]>,
    head_tmp: &mut [f32],
) -> Result<(), K3Error> {
    let kernel = BaselineKernel::new();
    let tmp = &mut head_tmp[..head_dim];
    if let Some(q_w) = &layer_norms.q {
        for head in q.chunks_exact_mut(head_dim) {
            kernel.rmsnorm(tmp, head, q_w, rms_eps)?;
            head.copy_from_slice(tmp);
        }
    }
    if let (Some(k_buf), Some(k_w)) = (k, &layer_norms.k) {
        for head in k_buf.chunks_exact_mut(head_dim) {
            kernel.rmsnorm(tmp, head, k_w, rms_eps)?;
            head.copy_from_slice(tmp);
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "linear KV attention helper handles global and shared-SWA planes"
)]
fn attend_linear_kv_plane(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    start_pos: usize,
    m: usize,
    capacity_slots: usize,
    owner_start: usize,
    is_shared_consumer: bool,
    sliding_window: Option<usize>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_out: &mut [f32],
    kv_cache: &mut [f32],
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let n_heads_q = cfg.layer_n_heads_q(layer);
    let n_heads_kv = cfg.layer_n_heads_kv(layer);
    let kv_dim = n_heads_kv * head_dim;
    let end_pos = start_pos + m;
    let scale = cfg.effective_attn_scale(layer);
    let ring_elems = capacity_slots * kv_dim;
    let (k_ring, v_ring) =
        kv_cache[owner_start..owner_start + 2 * ring_elems].split_at_mut(ring_elems);
    if !is_shared_consumer {
        k_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(k);
        v_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(v);
    }
    let mask_cfg = AttentionMaskConfig::causal(start_pos, scale)
        .with_sliding_window(sliding_window)
        .with_logit_softcap(cfg.attn_logit_softcap);
    gqa_causal_attention_prefill_f32(
        attn_out,
        q,
        &k_ring[..end_pos * kv_dim],
        &v_ring[..end_pos * kv_dim],
        m,
        n_heads_q,
        n_heads_kv,
        head_dim,
        end_pos,
        mask_cfg,
        scores_scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "attention kernel needs layer, geometry, QKV slices, KV cache, and scratch"
)]
pub(crate) fn compute_layer_kv_attention_batched(
    cfg: &GemmaLayerConfig<'_>,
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
    let head_dim = cfg.layer_head_dim(layer);
    let n_heads_q = cfg.layer_n_heads_q(layer);
    let n_heads_kv = cfg.layer_n_heads_kv(layer);
    let q_dim = n_heads_q * head_dim;
    let kv_dim = n_heads_kv * head_dim;
    let end_pos = start_pos + m;
    let scale = cfg.effective_attn_scale(layer);
    let (layer_stride, capacity_slots) = validate_kv_capacity(cfg, kv_cache.len(), end_pos)?;
    let kv_owner = cfg.kv_source_layer(layer).unwrap_or(layer);
    let is_shared_consumer = cfg.kv_source_layer(layer).is_some();
    let is_shared_producer = !is_shared_consumer && cfg.has_kv_consumers(layer);
    let owner_start = kv_owner * layer_stride;
    if scores_scratch.len() < end_pos {
        scores_scratch.resize(end_pos, 0.0_f32);
    }

    let eff_win = cfg.sliding_window.min(capacity_slots);
    let linear_plan = if cfg.is_global_layer(layer) {
        Some((capacity_slots, None))
    } else if (is_shared_producer || is_shared_consumer) && end_pos <= capacity_slots {
        Some((capacity_slots, Some(eff_win)))
    } else if end_pos <= eff_win {
        Some((eff_win, Some(eff_win)))
    } else {
        None
    };
    if let Some((slots, swa_win)) = linear_plan {
        return attend_linear_kv_plane(
            cfg,
            layer,
            start_pos,
            m,
            slots,
            owner_start,
            is_shared_consumer,
            swa_win,
            q,
            k,
            v,
            attn_out,
            kv_cache,
            scores_scratch,
        );
    }
    let ring_elems = eff_win * kv_dim;
    let layer_kv = &mut kv_cache[owner_start..owner_start + 2 * ring_elems];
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
            n_heads_q,
            n_heads_kv,
            head_dim,
            active_len,
            mask_cfg,
            scores_scratch,
        )?;
    }
    Ok(())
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

#[cfg(not(miri))]
thread_local! {
    static FUSED_QKV_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static Q8K_GROUP_SCRATCH: RefCell<Vec<jero_kernels_rvv::quant_q8::BlockQ8K>> =
        const { RefCell::new(Vec::new()) };
    static Q8_0_GROUP_SCRATCH: RefCell<Vec<jero_kernels_rvv::quant_q8::BlockQ8_0>> =
        const { RefCell::new(Vec::new()) };
}

#[cfg(not(miri))]
fn is_2d_or_trailing_ones(shape: &[usize]) -> bool {
    shape.len() >= 2 && shape[2..].iter().all(|&d| d == 1)
}

#[cfg(not(miri))]
fn validate_grouped_view_raw<'a>(
    view: &'a TensorView<'a>,
    out_len: usize,
    in_dim: usize,
) -> Option<(&'a [u8], QuantType)> {
    let shape = view.shape();
    if !is_2d_or_trailing_ones(shape) {
        return None;
    }
    let (d0, d1) = (shape[0], shape[1]);
    if !((d0 == in_dim && d1 == out_len) || (d0 == out_len && d1 == in_dim)) {
        return None;
    }
    let quant = view.quant();
    let blk_elems = quant.block_elements();
    let blk_bytes = quant.block_bytes();
    if blk_elems == 0 || in_dim % blk_elems != 0 {
        return None;
    }
    let row_bytes = (in_dim / blk_elems).checked_mul(blk_bytes)?;
    let need = out_len.checked_mul(row_bytes)?;
    let raw = view.as_bytes();
    if raw.len() < need {
        return None;
    }
    Some((&raw[..need], quant))
}

#[cfg(not(miri))]
fn try_grouped_m1_gemma(
    input: &[f32],
    pairs: &mut [(&mut [f32], &TensorView<'_>)],
) -> Result<bool, K3Error> {
    if pairs.len() < 2 || pairs.len() > 4 {
        return Ok(false);
    }
    let in_dim = input.len();
    let all_q8k = pairs.iter().all(|(out, w)| {
        matches!(
            w.quant(),
            QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K
        ) && validate_grouped_view_raw(w, out.len(), in_dim).is_some()
    });
    if all_q8k && in_dim % 256 == 0 {
        let n_blk = in_dim / 256;
        return Q8K_GROUP_SCRATCH.with(|cell| {
            let Ok(mut q8k) = cell.try_borrow_mut() else {
                return Ok(false);
            };
            if q8k.len() < n_blk {
                q8k.resize(n_blk, jero_kernels_rvv::quant_q8::BlockQ8K::default());
            }
            quantize_row_q8_k(input, &mut q8k[..n_blk])?;
            let mut specs = Vec::with_capacity(pairs.len());
            for (out, w) in pairs.iter_mut() {
                let len = out.len();
                let Some((raw, q)) = validate_grouped_view_raw(w, len, in_dim) else {
                    return Ok(false);
                };
                specs.push((&mut **out, raw, len, q));
            }
            gemv_prequant_group_q8k(&mut specs, &q8k[..n_blk])?;
            Ok(true)
        });
    }
    let first_q = pairs[0].1.quant();
    let all_q8_0 = matches!(first_q, QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0)
        && in_dim % 32 == 0
        && pairs.iter().all(|(out, w)| {
            w.quant() == first_q && validate_grouped_view_raw(w, out.len(), in_dim).is_some()
        });
    if all_q8_0 {
        let n_blk = in_dim / 32;
        return Q8_0_GROUP_SCRATCH.with(|cell| {
            let Ok(mut q8_0) = cell.try_borrow_mut() else {
                return Ok(false);
            };
            if q8_0.len() < n_blk {
                q8_0.resize(n_blk, jero_kernels_rvv::quant_q8::BlockQ8_0::default());
            }
            quantize_row_q8_0(input, &mut q8_0[..n_blk])?;
            let mut specs = Vec::with_capacity(pairs.len());
            for (out, w) in pairs.iter_mut() {
                let len = out.len();
                let Some((raw, _)) = validate_grouped_view_raw(w, len, in_dim) else {
                    return Ok(false);
                };
                specs.push((&mut **out, raw, len));
            }
            gemv_prequant_group_q8_0(&mut specs, first_q, &q8_0[..n_blk])?;
            Ok(true)
        });
    }
    Ok(false)
}

#[expect(
    clippy::too_many_arguments,
    reason = "projects Q/K/V slices from either fused or separate attention weights"
)]
pub(crate) fn project_attention_qkv(
    views: &AttentionViews<'_>,
    norm: &[f32],
    m: usize,
    q_dim: usize,
    kv_dim: usize,
    q_slice: &mut [f32],
    k_slice: &mut [f32],
    v_slice: &mut [f32],
    prequant: &mut PreQuantizedInput,
) -> Result<(), K3Error> {
    if views.is_fused {
        let stride = q_dim + 2 * kv_dim;
        let need = m * stride;
        let copy_out = |fused_out: &[f32], q: &mut [f32], k: &mut [f32], v: &mut [f32]| {
            for t in 0..m {
                let row = &fused_out[t * stride..(t + 1) * stride];
                q[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                k[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                v[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..]);
            }
        };
        #[cfg(not(miri))]
        {
            return FUSED_QKV_SCRATCH.with(|cell| {
                let mut fused_buf = cell.borrow_mut();
                if fused_buf.len() < need {
                    fused_buf.resize(need, 0.0_f32);
                }
                matmul_prequant_any(&mut fused_buf[..need], &views.q_or_fused, norm, prequant, m)?;
                copy_out(&fused_buf[..need], q_slice, k_slice, v_slice);
                Ok(())
            });
        }
        #[cfg(miri)]
        {
            let mut fused_out = vec![0.0_f32; need];
            matmul_prequant_any(&mut fused_out, &views.q_or_fused, norm, prequant, m)?;
            copy_out(&fused_out, q_slice, k_slice, v_slice);
            return Ok(());
        }
    }
    #[cfg(not(miri))]
    if m == 1
        && let Some(k_w) = &views.k
    {
        if let Some(v_w) = &views.v {
            if try_grouped_m1_gemma(
                norm,
                &mut [(q_slice, &views.q_or_fused), (k_slice, k_w), (v_slice, v_w)],
            )? {
                return Ok(());
            }
        } else if try_grouped_m1_gemma(norm, &mut [(q_slice, &views.q_or_fused), (k_slice, k_w)])? {
            v_slice.copy_from_slice(k_slice);
            return Ok(());
        }
    }
    matmul_prequant_any(q_slice, &views.q_or_fused, norm, prequant, m)?;
    if let Some(k_w) = &views.k {
        matmul_prequant_any(k_slice, k_w, norm, prequant, m)?;
        if let Some(v_w) = &views.v {
            matmul_prequant_any(v_slice, v_w, norm, prequant, m)?;
        } else {
            v_slice.copy_from_slice(k_slice);
        }
    }
    Ok(())
}

fn apply_cached_layer_rope(
    head_dim: usize,
    layer_norms: &cache::CachedLayerNorms,
    buf: &mut [f32],
    n_heads: usize,
    start_pos: usize,
) -> Result<(), K3Error> {
    let stride = n_heads * head_dim;
    for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
        apply_rope_with_inv_freq_and_layout(
            tok,
            head_dim,
            layer_norms.rope_rotary_dim,
            RopeType::NeoX,
            start_pos + offset,
            &layer_norms.rope_inv_freq,
        )?;
    }
    Ok(())
}

fn load_cached_attention_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    cached: &CachedLayerTensors,
    weights: &'a dyn ModelWeights,
) -> Result<AttentionViews<'a>, K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let q_dim = cfg.layer_n_heads_q(layer) * head_dim;
    let kv_dim = cfg.layer_n_heads_kv(layer) * head_dim;
    let o = validate_2d_matvec_view(
        weights.tensor(&cached.attn_o)?,
        cfg.architecture,
        q_dim,
        cfg.hidden_dim,
    )?;
    if cached.attn_is_fused {
        let qkv = validate_2d_matvec_view(
            weights.tensor(&cached.attn_q_or_fused)?,
            cfg.architecture,
            cfg.hidden_dim,
            q_dim + 2 * kv_dim,
        )?;
        return Ok(AttentionViews {
            q_or_fused: qkv,
            k: None,
            v: None,
            o,
            is_fused: true,
        });
    }
    let q = validate_2d_matvec_view(
        weights.tensor(&cached.attn_q_or_fused)?,
        cfg.architecture,
        cfg.hidden_dim,
        q_dim,
    )?;
    let k = match cached.attn_k.as_deref() {
        Some(name) => Some(validate_2d_matvec_view(
            weights.tensor(name)?,
            cfg.architecture,
            cfg.hidden_dim,
            kv_dim,
        )?),
        None => None,
    };
    let v = match cached.attn_v.as_deref() {
        Some(name) => Some(validate_2d_matvec_view(
            weights.tensor(name)?,
            cfg.architecture,
            cfg.hidden_dim,
            kv_dim,
        )?),
        None => None,
    };
    Ok(AttentionViews {
        q_or_fused: q,
        k,
        v,
        o,
        is_fused: false,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "applies QK-norm, scale-free V RMSNorm, and cached RoPE across Q/K/V buffers"
)]
fn normalize_and_rope_qkv(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    start_pos: usize,
    layer_norms: &cache::CachedLayerNorms,
    q_slice: &mut [f32],
    k_slice: &mut [f32],
    v_slice: &mut [f32],
    head_norm_tmp: &mut [f32],
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let n_heads_q = cfg.layer_n_heads_q(layer);
    let n_heads_kv = cfg.layer_n_heads_kv(layer);

    if cfg.has_kv(layer) {
        apply_cached_qk_norm(
            head_dim,
            cfg.rms_eps,
            layer_norms,
            q_slice,
            Some(k_slice),
            head_norm_tmp,
        )?;
        if cfg.is_gemma4 {
            apply_scale_free_rmsnorm_heads_inplace(v_slice, head_dim, cfg.rms_eps)?;
        }
        apply_cached_layer_rope(head_dim, layer_norms, q_slice, n_heads_q, start_pos)?;
        apply_cached_layer_rope(head_dim, layer_norms, k_slice, n_heads_kv, start_pos)
    } else {
        apply_cached_qk_norm(
            head_dim,
            cfg.rms_eps,
            layer_norms,
            q_slice,
            None,
            head_norm_tmp,
        )?;
        apply_cached_layer_rope(head_dim, layer_norms, q_slice, n_heads_q, start_pos)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "attention sublayer shares prequantized batch buffers across Q, K, V, and O"
)]
fn execute_attention_sublayer_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    m: usize,
    start_pos: usize,
    layer_norms: &cache::CachedLayerNorms,
    hidden: &mut [f32],
    norm: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    attn_out: &mut [f32],
    proj: &mut [f32],
    norm_tmp: &mut [f32],
    head_norm_tmp: &mut [f32],
    scores_scratch: &mut Vec<f32>,
    prequant: &mut PreQuantizedInput,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    let head_dim = cfg.layer_head_dim(layer);
    let q_dim = cfg.layer_n_heads_q(layer) * head_dim;
    let kv_dim = cfg.layer_n_heads_kv(layer) * head_dim;
    let q_slice = &mut q[..m * q_dim];
    let k_slice = &mut k[..m * kv_dim];
    let v_slice = &mut v[..m * kv_dim];
    let attn_slice = &mut attn_out[..m * q_dim];

    norm_batch_rows(norm, hidden, &layer_norms.attn, hidden_dim, cfg.rms_eps)?;
    let views = load_cached_attention_views(cfg, layer, &layer_norms.tensors, weights)?;
    prequant.begin_batch(m, hidden_dim);
    project_attention_qkv(
        &views, norm, m, q_dim, kv_dim, q_slice, k_slice, v_slice, prequant,
    )?;
    normalize_and_rope_qkv(
        cfg,
        layer,
        start_pos,
        layer_norms,
        q_slice,
        k_slice,
        v_slice,
        head_norm_tmp,
    )?;

    compute_layer_kv_attention_batched(
        cfg,
        layer,
        start_pos,
        m,
        q_slice,
        k_slice,
        v_slice,
        attn_slice,
        kv_cache,
        scores_scratch,
    )?;

    prequant.begin_batch(m, q_dim);
    matmul_prequant_any(proj, &views.o, attn_slice, prequant, m)?;
    add_optional_post_norm_residual(
        hidden,
        proj,
        layer_norms.post_attn.as_deref(),
        norm_tmp,
        hidden_dim,
        cfg.rms_eps,
    )
}

fn slice_fused_gate_up_experts<'w>(
    cfg: &GemmaLayerConfig<'_>,
    stacked_gate_up: &TensorView<'w>,
    stacked_down: &TensorView<'w>,
    n_exp: usize,
) -> Result<Vec<ExpertWeights<'w>>, K3Error> {
    let mut experts = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let gu = stacked_gate_up.slice_expert(e, n_exp)?;
        let total_rows = gu.shape()[1];
        if total_rows == 0 || total_rows % 2 != 0 {
            return Err(tensor_bounds_err(
                stacked_gate_up,
                format!(
                    "fused ffn_gate_up_exps row count ({total_rows}) must be positive and even"
                ),
            ));
        }
        let half_rows = total_rows / 2;
        let gate = gu.slice_rows(0, half_rows)?;
        let up = gu.slice_rows(half_rows, half_rows)?;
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

fn load_layer_sparse_moe_experts<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    n_exp: usize,
    weights: &'a dyn ModelWeights,
) -> Result<Vec<ExpertWeights<'a>>, K3Error> {
    if try_lookup_layer_tensor(
        weights,
        layer,
        "ffn_gate_exps.0.weight",
        &["mlp.experts.0.gate_proj.weight"],
    )?
    .is_some()
    {
        let mut experts = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let gate = lookup_layer_tensor(
                weights,
                layer,
                &format!("ffn_gate_exps.{e}.weight"),
                &[&format!("mlp.experts.{e}.gate_proj.weight")],
            )?;
            let up = lookup_layer_tensor(
                weights,
                layer,
                &format!("ffn_up_exps.{e}.weight"),
                &[&format!("mlp.experts.{e}.up_proj.weight")],
            )?;
            let down = lookup_layer_tensor(
                weights,
                layer,
                &format!("ffn_down_exps.{e}.weight"),
                &[&format!("mlp.experts.{e}.down_proj.weight")],
            )?;
            experts.push(ExpertWeights { gate, up, down });
        }
        return Ok(experts);
    }

    let stacked_down = lookup_layer_tensor(
        weights,
        layer,
        "ffn_down_exps.weight",
        &["mlp.experts.down_proj.weight", "mlp.experts.down_proj"],
    )?;

    if let Some(stacked_gate_up) = try_lookup_layer_tensor(
        weights,
        layer,
        "ffn_gate_up_exps.weight",
        &[
            "mlp.experts.gate_up_proj.weight",
            "mlp.experts.gate_up_proj",
        ],
    )? {
        return slice_fused_gate_up_experts(cfg, &stacked_gate_up, &stacked_down, n_exp);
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
    let mut experts = Vec::with_capacity(n_exp);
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

fn load_dense_ffn_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &'a dyn ModelWeights,
) -> Result<DenseFfnViews<'a>, K3Error> {
    let ffn_dim = cfg.layer_ffn_dim(layer);
    let gate_view = match try_lookup_layer_tensor(
        weights,
        layer,
        "ffn_gate.weight",
        &["mlp.gate_proj.weight"],
    )? {
        Some(v) => v,
        None => lookup_layer_tensor(
            weights,
            layer,
            "ffn_gate_shexp.weight",
            &["mlp.shared_expert.gate_proj.weight"],
        )?,
    };
    let up_view =
        match try_lookup_layer_tensor(weights, layer, "ffn_up.weight", &["mlp.up_proj.weight"])? {
            Some(v) => v,
            None => lookup_layer_tensor(
                weights,
                layer,
                "ffn_up_shexp.weight",
                &["mlp.shared_expert.up_proj.weight"],
            )?,
        };
    let down_view = match try_lookup_layer_tensor(
        weights,
        layer,
        "ffn_down.weight",
        &["mlp.down_proj.weight"],
    )? {
        Some(v) => v,
        None => lookup_layer_tensor(
            weights,
            layer,
            "ffn_down_shexp.weight",
            &["mlp.shared_expert.down_proj.weight"],
        )?,
    };
    Ok(DenseFfnViews {
        gate: validate_2d_matvec_view(gate_view, cfg.architecture, cfg.hidden_dim, ffn_dim)?,
        up: validate_2d_matvec_view(up_view, cfg.architecture, cfg.hidden_dim, ffn_dim)?,
        down: validate_2d_matvec_view(down_view, cfg.architecture, ffn_dim, cfg.hidden_dim)?,
    })
}

struct PleLayerViews<'a> {
    embd: TensorView<'a>,
    inp_gate: TensorView<'a>,
    proj: TensorView<'a>,
}

fn load_ple_layer_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    ple_dim: usize,
    weights: &'a dyn ModelWeights,
) -> Result<PleLayerViews<'a>, K3Error> {
    Ok(PleLayerViews {
        embd: lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?,
        inp_gate: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "per_layer_inp_gate.weight",
            &["inp_gate.weight", "per_layer_input_gate.weight"],
            cfg.hidden_dim,
            ple_dim,
        )?,
        proj: require_layer_2d_matvec(
            weights,
            cfg.architecture,
            layer,
            "per_layer_proj.weight",
            &["proj.weight", "per_layer_projection.weight"],
            ple_dim,
            cfg.hidden_dim,
        )?,
    })
}

fn load_cached_sparse_moe_experts<'a>(
    cfg: &GemmaLayerConfig<'_>,
    cached: &CachedLayerTensors,
    n_exp: usize,
    weights: &'a dyn ModelWeights,
) -> Result<Vec<ExpertWeights<'a>>, K3Error> {
    let Some(kind) = cached.experts.as_ref() else {
        return Err(capability_err(
            cfg.architecture,
            "missing cached MoE expert tensor names",
        ));
    };
    match kind {
        CachedExpertNames::PerExpert(per_exp) => {
            let mut experts = Vec::with_capacity(n_exp);
            for [g_name, u_name, d_name] in per_exp {
                experts.push(ExpertWeights {
                    gate: weights.tensor(g_name)?,
                    up: weights.tensor(u_name)?,
                    down: weights.tensor(d_name)?,
                });
            }
            Ok(experts)
        }
        CachedExpertNames::FusedGateUp { gate_up, down } => {
            let stacked_gate_up = weights.tensor(gate_up)?;
            let stacked_down = weights.tensor(down)?;
            slice_fused_gate_up_experts(cfg, &stacked_gate_up, &stacked_down, n_exp)
        }
        CachedExpertNames::StackedSplit { gate, up, down } => {
            let stacked_gate = weights.tensor(gate)?;
            let stacked_up = weights.tensor(up)?;
            let stacked_down = weights.tensor(down)?;
            let mut experts = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let g = stacked_gate.slice_expert(e, n_exp)?;
                let u = stacked_up.slice_expert(e, n_exp)?;
                let d = stacked_down.slice_expert(e, n_exp)?;
                if !is_supported_gemma_quant(g.quant()) {
                    return Err(K3Error::unsupported_tensor_quant(
                        cfg.architecture,
                        g.name(),
                        g.quant(),
                    ));
                }
                experts.push(ExpertWeights {
                    gate: g,
                    up: u,
                    down: d,
                });
            }
            Ok(experts)
        }
    }
}

fn load_cached_dense_ffn_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    cached: &CachedLayerTensors,
    weights: &'a dyn ModelWeights,
) -> Result<DenseFfnViews<'a>, K3Error> {
    let (Some(g_name), Some(u_name), Some(d_name)) = (
        cached.ffn_gate.as_deref(),
        cached.ffn_up.as_deref(),
        cached.ffn_down.as_deref(),
    ) else {
        return load_dense_ffn_views(cfg, layer, weights);
    };
    let ffn_dim = cfg.layer_ffn_dim(layer);
    Ok(DenseFfnViews {
        gate: validate_2d_matvec_view(
            weights.tensor(g_name)?,
            cfg.architecture,
            cfg.hidden_dim,
            ffn_dim,
        )?,
        up: validate_2d_matvec_view(
            weights.tensor(u_name)?,
            cfg.architecture,
            cfg.hidden_dim,
            ffn_dim,
        )?,
        down: validate_2d_matvec_view(
            weights.tensor(d_name)?,
            cfg.architecture,
            ffn_dim,
            cfg.hidden_dim,
        )?,
    })
}

fn load_cached_ple_views<'a>(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    ple_dim: usize,
    ple_embd_name: Option<&str>,
    cached: &CachedLayerTensors,
    weights: &'a dyn ModelWeights,
) -> Result<PleLayerViews<'a>, K3Error> {
    if let (Some(g_name), Some(p_name)) =
        (cached.ple_inp_gate.as_deref(), cached.ple_proj.as_deref())
    {
        let embd = match ple_embd_name {
            Some(name) => weights.tensor(name)?,
            None => lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?,
        };
        return Ok(PleLayerViews {
            embd,
            inp_gate: validate_2d_matvec_view(
                weights.tensor(g_name)?,
                cfg.architecture,
                cfg.hidden_dim,
                ple_dim,
            )?,
            proj: validate_2d_matvec_view(
                weights.tensor(p_name)?,
                cfg.architecture,
                ple_dim,
                cfg.hidden_dim,
            )?,
        });
    }
    load_ple_layer_views(cfg, layer, ple_dim, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched PLE sublayer reuses prequant and layer scratch slices"
)]
fn run_ple_sublayer_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    ple_dim: usize,
    inputs: &[TokenInput<'_>],
    projected_layer_ple: Option<&[f32]>,
    ple_embd_name: Option<&str>,
    cached: &CachedLayerTensors,
    hidden: &mut [f32],
    proj_out: &mut [f32],
    norm_tmp: &mut [f32],
    ple_post_norm: &[f32],
    gate_out: &mut [f32],
    gated: &mut [f32],
    row_tmp: &mut Vec<f32>,
    prequant: &mut PreQuantizedInput,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let views = load_cached_ple_views(cfg, layer, ple_dim, ple_embd_name, cached, weights)?;

    if let Some(ple_in) = projected_layer_ple {
        prequant.begin_batch(m, cfg.hidden_dim);
        matmul_prequant_any(gate_out, &views.inp_gate, hidden, prequant, m)?;
        geglu_f32(gated, gate_out, ple_in)?;
        prequant.begin_batch(m, ple_dim);
        matmul_prequant_any(proj_out, &views.proj, gated, prequant, m)?;
        return add_optional_post_norm_residual(
            hidden,
            proj_out,
            Some(ple_post_norm),
            norm_tmp,
            cfg.hidden_dim,
            cfg.rms_eps,
        );
    }

    for (t, &inp) in inputs.iter().enumerate() {
        let TokenInput::TokenId(tid) = inp else {
            continue;
        };
        let token_idx = usize::try_from(tid)
            .map_err(|_| tensor_bounds_err(&views.embd, "token_id exceeds usize range"))?;
        let row_width = infer_ple_row_width(&views.embd, ple_dim, layer, token_idx)?;
        row_tmp.resize(row_width, 0.0_f32);
        dequantize_token_row(&views.embd, token_idx, row_tmp)?;
        let layer_start = layer * ple_dim;
        let layer_ple = &row_tmp[layer_start..layer_start + ple_dim];
        let h_tok = &mut hidden[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim];
        let g_tok = &mut gate_out[..ple_dim];
        let a_tok = &mut gated[..ple_dim];
        let p_tok = &mut proj_out[..cfg.hidden_dim];
        let n_tok = &mut norm_tmp[..cfg.hidden_dim];

        prequant.begin_batch(1, cfg.hidden_dim);
        matmul_prequant_any(g_tok, &views.inp_gate, h_tok, prequant, 1)?;
        geglu_f32(a_tok, g_tok, layer_ple)?;
        prequant.begin_batch(1, ple_dim);
        matmul_prequant_any(p_tok, &views.proj, a_tok, prequant, 1)?;
        apply_norm(n_tok, p_tok, ple_post_norm, cfg.rms_eps)?;
        for (h, &delta) in h_tok.iter_mut().zip(n_tok.iter()) {
            *h += delta;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared dense FFN sublayer operates across decode and batched prefill slices"
)]
fn run_dense_ffn_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    m: usize,
    cached: &CachedLayerTensors,
    norm_hidden: &[f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    geglu_buf: &mut [f32],
    out: &mut [f32],
    prequant: &mut PreQuantizedInput,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let ffn_dim = cfg.layer_ffn_dim(layer);
    let views = load_cached_dense_ffn_views(cfg, layer, cached, weights)?;
    let g_slice = &mut gate_buf[..m * ffn_dim];
    let u_slice = &mut up_buf[..m * ffn_dim];
    let a_slice = &mut geglu_buf[..m * ffn_dim];
    #[cfg(not(miri))]
    let grouped_done = if m == 1 {
        try_grouped_m1_gemma(
            norm_hidden,
            &mut [(g_slice, &views.gate), (u_slice, &views.up)],
        )?
    } else {
        false
    };
    #[cfg(miri)]
    let grouped_done = false;
    if !grouped_done {
        prequant.begin_batch(m, cfg.hidden_dim);
        matmul_prequant_any(g_slice, &views.gate, norm_hidden, prequant, m)?;
        matmul_prequant_any(u_slice, &views.up, norm_hidden, prequant, m)?;
    }
    geglu_f32(a_slice, g_slice, u_slice)?;
    prequant.begin_batch(m, ffn_dim);
    matmul_prequant_any(out, &views.down, a_slice, prequant, m)
}

fn apply_optional_shared_expert_gate(
    cfg: &GemmaLayerConfig<'_>,
    m: usize,
    shexp_gate_name: Option<&str>,
    attn_out: &[f32],
    mlp_out: &mut [f32],
    prequant: &mut PreQuantizedInput,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let Some(name) = shexp_gate_name else {
        return Ok(());
    };
    let shexp_gate =
        validate_2d_matvec_view(weights.tensor(name)?, cfg.architecture, cfg.hidden_dim, 1)?;
    let mut stack_logits = [0.0_f32; 64];
    let mut heap_logits = Vec::new();
    let gate_logits = if m <= stack_logits.len() {
        &mut stack_logits[..m]
    } else {
        heap_logits.resize(m, 0.0_f32);
        &mut heap_logits[..]
    };
    prequant.begin_batch(m, cfg.hidden_dim);
    matmul_prequant_any(gate_logits, &shexp_gate, attn_out, prequant, m)?;
    for (t, &logit) in gate_logits.iter().enumerate() {
        let sig = 1.0_f32 / (1.0_f32 + (-logit).exp());
        for val in &mut mlp_out[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim] {
            *val *= sig;
        }
    }
    Ok(())
}

fn prepare_gemma4_moe_router_and_expert_inputs(
    hidden_dim: usize,
    rms_eps: f32,
    layer_norms: &cache::CachedLayerNorms,
    hidden: &[f32],
    norm: &mut [f32],
    norm_tmp: &mut [f32],
) -> Result<(), K3Error> {
    if let Some(router_scale) = layer_norms.ffn_gate_inp_scale.as_deref() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "hidden_dim fits comfortably in f32"
        )]
        let inv_sqrt_d = 1.0_f32 / (hidden_dim as f32).sqrt();
        for (dst_tok, src_tok) in norm_tmp
            .chunks_exact_mut(hidden_dim)
            .zip(hidden.chunks_exact(hidden_dim))
        {
            apply_scale_free_rmsnorm_vec(dst_tok, src_tok, rms_eps)?;
            for (d, &s) in dst_tok.iter_mut().zip(router_scale.iter()) {
                *d *= inv_sqrt_d * s;
            }
        }
    } else {
        norm_tmp.copy_from_slice(norm);
    }

    if let Some(pre2) = layer_norms.pre_ffw_2.as_deref() {
        norm_batch_rows(norm, hidden, pre2, hidden_dim, rms_eps)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "dual-branch MoE execution combines shared dense MLP and top-k routed experts"
)]
fn run_moe_ffn_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    m: usize,
    n_exp: usize,
    top_k: usize,
    layer_norms: &cache::CachedLayerNorms,
    hidden: &[f32],
    norm: &mut [f32],
    proj: &mut [f32],
    mlp_out: &mut [f32],
    norm_tmp: &mut [f32],
    gate_buf: &mut Vec<f32>,
    up_buf: &mut Vec<f32>,
    geglu_buf: &mut Vec<f32>,
    prequant: &mut PreQuantizedInput,
    moe_scratch: &mut MoEScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = cfg.hidden_dim;
    let router_name = layer_norms.tensors.router.as_deref().ok_or_else(|| {
        missing_tensor_err("ffn_gate_inp.weight", "missing cached MoE router tensor")
    })?;
    let router_view = validate_2d_matvec_view(
        weights.tensor(router_name)?,
        cfg.architecture,
        hidden_dim,
        n_exp,
    )?;
    let experts = load_cached_sparse_moe_experts(cfg, &layer_norms.tensors, n_exp, weights)?;
    let has_shared_mlp = layer_norms.tensors.ffn_gate.is_some();

    if !has_shared_mlp {
        prepare_gemma4_moe_router_and_expert_inputs(
            hidden_dim,
            cfg.rms_eps,
            layer_norms,
            hidden,
            norm,
            norm_tmp,
        )?;
        dispatch_sparse_moe_dual_with_scratch(
            proj,
            norm_tmp,
            norm,
            m,
            &router_view,
            &experts,
            layer_norms.down_exps_scale.as_deref(),
            top_k,
            moe_scratch,
        )?;
        if let Some(post2) = layer_norms.post_ffw_2.as_deref() {
            norm_batch_rows(norm_tmp, proj, post2, hidden_dim, cfg.rms_eps)?;
            proj.copy_from_slice(norm_tmp);
        }
        return Ok(());
    }

    let need_mlp_buf = m * cfg.layer_ffn_dim(layer);
    if gate_buf.len() < need_mlp_buf {
        gate_buf.resize(need_mlp_buf, 0.0_f32);
        up_buf.resize(need_mlp_buf, 0.0_f32);
        geglu_buf.resize(need_mlp_buf, 0.0_f32);
    }
    run_dense_ffn_batch(
        cfg,
        layer,
        m,
        &layer_norms.tensors,
        norm,
        gate_buf,
        up_buf,
        geglu_buf,
        mlp_out,
        prequant,
        weights,
    )?;
    apply_optional_shared_expert_gate(
        cfg,
        m,
        layer_norms.tensors.shexp_gate.as_deref(),
        hidden,
        mlp_out,
        prequant,
        weights,
    )?;
    if let Some(post1) = layer_norms.post_ffw_1.as_deref() {
        norm_batch_rows(norm_tmp, mlp_out, post1, hidden_dim, cfg.rms_eps)?;
        mlp_out.copy_from_slice(norm_tmp);
    }

    prepare_gemma4_moe_router_and_expert_inputs(
        hidden_dim,
        cfg.rms_eps,
        layer_norms,
        hidden,
        norm,
        norm_tmp,
    )?;
    dispatch_sparse_moe_dual_with_scratch(
        proj,
        norm_tmp,
        norm,
        m,
        &router_view,
        &experts,
        layer_norms.down_exps_scale.as_deref(),
        top_k,
        moe_scratch,
    )?;
    if let Some(post2) = layer_norms.post_ffw_2.as_deref() {
        norm_batch_rows(norm_tmp, proj, post2, hidden_dim, cfg.rms_eps)?;
        proj.copy_from_slice(norm_tmp);
    }
    for (p, &s) in proj.iter_mut().zip(mlp_out.iter()) {
        *p += s;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "FFN and PLE sublayers share layer cache, batch scratch, and weights"
)]
fn execute_ffn_and_ple_batch(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    inputs: &[TokenInput<'_>],
    projected_layer_ple: Option<&[f32]>,
    ple_embd_name: Option<&str>,
    layer_norms: &cache::CachedLayerNorms,
    hidden: &mut [f32],
    norm: &mut [f32],
    proj: &mut [f32],
    mlp_out: &mut [f32],
    norm_tmp: &mut [f32],
    gate_buf: &mut Vec<f32>,
    up_buf: &mut Vec<f32>,
    geglu_buf: &mut Vec<f32>,
    ple_gate_buf: &mut [f32],
    ple_act_buf: &mut [f32],
    ple_row_tmp: &mut Vec<f32>,
    prequant: &mut PreQuantizedInput,
    moe_scratch: &mut MoEScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    norm_batch_rows(norm, hidden, &layer_norms.ffn, hidden_dim, cfg.rms_eps)?;

    if let (Some(n_exp), Some(top_k)) = (cfg.num_experts, cfg.num_experts_per_tok) {
        run_moe_ffn_batch(
            cfg,
            layer,
            m,
            n_exp,
            top_k,
            layer_norms,
            hidden,
            norm,
            proj,
            mlp_out,
            norm_tmp,
            gate_buf,
            up_buf,
            geglu_buf,
            prequant,
            moe_scratch,
            weights,
        )?;
    } else {
        run_dense_ffn_batch(
            cfg,
            layer,
            m,
            &layer_norms.tensors,
            norm,
            gate_buf,
            up_buf,
            geglu_buf,
            proj,
            prequant,
            weights,
        )?;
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
        let post_norm = layer_norms.ple_post.as_deref().ok_or_else(|| {
            missing_tensor_err("per_layer_post_norm.weight", "missing cached PLE post norm")
        })?;
        run_ple_sublayer_batch(
            cfg,
            layer,
            ple_dim,
            inputs,
            projected_layer_ple,
            ple_embd_name,
            &layer_norms.tensors,
            hidden,
            proj,
            norm_tmp,
            post_norm,
            &mut ple_gate_buf[..m * ple_dim],
            &mut ple_act_buf[..m * ple_dim],
            ple_row_tmp,
            prequant,
            weights,
        )?;
    }

    if let Some(scale) = layer_norms.out_scale {
        for v in hidden {
            *v *= scale;
        }
    }
    Ok(())
}

fn project_lm_head(
    cfg: &GemmaLayerConfig<'_>,
    normed_final: &[f32],
    logits: &mut [f32],
    lm_head_name: Option<&str>,
    prequant: &mut PreQuantizedInput,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = normed_final.len();
    let head = if let Some(name) = lm_head_name {
        weights.tensor(name)?
    } else if let Some(explicit_head) = try_lookup_tensor_aliases(weights, OUTPUT_HEAD_ALIASES)? {
        explicit_head
    } else {
        lookup_tensor_aliases(weights, TOKEN_EMBD_ALIASES)?
    };
    let head = validate_2d_matvec_view(head, cfg.architecture, hidden_dim, logits.len())?;
    prequant.begin_batch(1, hidden_dim);
    matmul_prequant_any(logits, &head, normed_final, prequant, 1)?;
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

fn resolve_single_token_input(
    cfg: &GemmaLayerConfig<'_>,
    input: TokenInput<'_>,
    cached_embd_name: Option<&str>,
    hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<u32, K3Error> {
    match input {
        TokenInput::TokenId(tid) => {
            embed_token_hidden_into(cfg.architecture, tid, hidden, cached_embd_name, weights)?;
            Ok(tid)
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
            hidden.copy_from_slice(embed);
            Ok(0)
        }
    }
}

fn finalize_gemma_logits(
    cfg: &GemmaLayerConfig<'_>,
    last_hidden: &[f32],
    cache: &GemmaModelCache,
    norm_buf: &mut [f32],
    logits_out: Option<&mut [f32]>,
    prequant: &mut PreQuantizedInput,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if let Some(logits) = logits_out
        && !logits.is_empty()
    {
        apply_norm(norm_buf, last_hidden, &cache.output_norm, cfg.rms_eps)?;
        project_lm_head(
            cfg,
            norm_buf,
            logits,
            cache.lm_head_name.as_deref(),
            prequant,
            weights,
        )?;
    }
    Ok(())
}

fn execute_gemma_token_cached(
    cfg: &GemmaLayerConfig<'_>,
    input: TokenInput<'_>,
    pos: usize,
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
    let ple_token_id = resolve_single_token_input(
        cfg,
        input,
        cache.token_embd_name.as_deref(),
        &mut scratch.hidden,
        weights,
    )?;
    let has_projected_ple = if cache.ple_model_proj_name.is_some() {
        compute_projected_ple_inputs(
            cfg,
            &[ple_token_id],
            &scratch.hidden,
            cache.per_layer_proj_norm.as_deref(),
            cache.ple_embd_name.as_deref(),
            cache.ple_model_proj_name.as_deref(),
            &mut scratch.prequant,
            &mut scratch.ple_proj_out,
            &mut scratch.ple_row_tmp,
            &mut scratch.ple_buf,
            weights,
        )?
    } else {
        false
    };
    let single_input = [input];

    for (layer, layer_norms) in cache.layers.iter().enumerate().take(cfg.num_layers) {
        execute_attention_sublayer_batch(
            cfg,
            layer,
            1,
            pos,
            layer_norms,
            &mut scratch.hidden,
            &mut scratch.norm_hidden,
            &mut scratch.q,
            &mut scratch.k,
            &mut scratch.v,
            &mut scratch.attn_out,
            &mut scratch.proj_attn,
            &mut scratch.norm_tmp,
            &mut scratch.head_norm_tmp,
            &mut scratch.scores_scratch,
            &mut scratch.prequant,
            kv_cache,
            weights,
        )?;
        let projected_slice = (has_projected_ple && cfg.ple_dim.is_some()).then(|| {
            let ple_dim = cfg.ple_dim.unwrap_or(0);
            &scratch.ple_buf[layer * ple_dim..(layer + 1) * ple_dim]
        });
        execute_ffn_and_ple_batch(
            cfg,
            layer,
            &single_input,
            projected_slice,
            cache.ple_embd_name.as_deref(),
            layer_norms,
            &mut scratch.hidden,
            &mut scratch.norm_hidden,
            &mut scratch.ffn_out,
            &mut scratch.mlp_out,
            &mut scratch.norm_tmp,
            &mut scratch.gate,
            &mut scratch.up,
            &mut scratch.geglu,
            &mut scratch.ple_gate_out,
            &mut scratch.ple_gated,
            &mut scratch.ple_row_tmp,
            &mut scratch.prequant,
            moe_scratch,
            weights,
        )?;
    }

    finalize_gemma_logits(
        cfg,
        &scratch.hidden,
        cache,
        &mut scratch.norm_hidden,
        logits,
        &mut scratch.prequant,
        weights,
    )
}

struct GemmaBatchScratch {
    hidden: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    mlp_out: Vec<f32>,
    norm_tmp: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    geglu: Vec<f32>,
    head_norm_tmp: Vec<f32>,
    scores_scratch: Vec<f32>,
    ple_buf: Vec<f32>,
    ple_gate: Vec<f32>,
    ple_gated: Vec<f32>,
    ple_proj_tmp: Vec<f32>,
    ple_row_tmp: Vec<f32>,
    ple_token_ids: Vec<u32>,
    prequant: PreQuantizedInput,
}

impl GemmaBatchScratch {
    fn new(cfg: &GemmaLayerConfig<'_>, max_m: usize) -> Self {
        let q_dim = cfg.max_q_dim();
        let kv_dim = cfg.max_kv_dim();
        let head_dim = cfg.max_head_dim();
        let dense_ffn = cfg.max_dense_ffn_dim();
        let ple_dim = cfg.ple_dim.unwrap_or(0);
        Self {
            hidden: vec![0.0_f32; max_m * cfg.hidden_dim],
            norm: vec![0.0_f32; max_m * cfg.hidden_dim],
            q: vec![0.0_f32; max_m * q_dim],
            k: vec![0.0_f32; max_m * kv_dim],
            v: vec![0.0_f32; max_m * kv_dim],
            attn_out: vec![0.0_f32; max_m * q_dim],
            proj: vec![0.0_f32; max_m * cfg.hidden_dim],
            mlp_out: vec![0.0_f32; max_m * cfg.hidden_dim],
            norm_tmp: vec![0.0_f32; max_m * cfg.hidden_dim],
            gate: vec![0.0_f32; max_m * dense_ffn],
            up: vec![0.0_f32; max_m * dense_ffn],
            geglu: vec![0.0_f32; max_m * dense_ffn],
            head_norm_tmp: vec![0.0_f32; head_dim],
            scores_scratch: Vec::new(),
            ple_buf: vec![0.0_f32; max_m * ple_dim * cfg.num_layers],
            ple_gate: vec![0.0_f32; max_m * ple_dim],
            ple_gated: vec![0.0_f32; max_m * ple_dim],
            ple_proj_tmp: Vec::new(),
            ple_row_tmp: Vec::new(),
            ple_token_ids: Vec::with_capacity(max_m),
            prequant: PreQuantizedInput::new(),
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
    reason = "batched chunk execution carries prefill range, KV cache, and logits output"
)]
fn execute_gemma_prefill_chunk(
    cfg: &GemmaLayerConfig<'_>,
    inputs: &[TokenInput<'_>],
    chunk_start_pos: usize,
    cache: &GemmaModelCache,
    bs: &mut GemmaBatchScratch,
    moe_scratch: &mut MoEScratch,
    kv_cache: &mut [f32],
    logits_out: Option<&mut [f32]>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = inputs.len();
    let hidden_dim = cfg.hidden_dim;
    let embd_name = cache.token_embd_name.as_deref();
    bs.ple_token_ids.clear();
    for (t, &inp) in inputs.iter().enumerate() {
        let dst = &mut bs.hidden[t * hidden_dim..(t + 1) * hidden_dim];
        match inp {
            TokenInput::TokenId(tid) => {
                embed_token_hidden_into(cfg.architecture, tid, dst, embd_name, weights)?;
                bs.ple_token_ids.push(tid);
            }
            TokenInput::SoftEmbed(embed) => {
                dst.copy_from_slice(embed);
                bs.ple_token_ids.push(0);
            }
        }
    }

    let ple_len = m * cfg.ple_dim.unwrap_or(0) * cfg.num_layers;
    let has_projected_ple = if cache.ple_model_proj_name.is_some() {
        compute_projected_ple_inputs(
            cfg,
            &bs.ple_token_ids,
            &bs.hidden[..m * hidden_dim],
            cache.per_layer_proj_norm.as_deref(),
            cache.ple_embd_name.as_deref(),
            cache.ple_model_proj_name.as_deref(),
            &mut bs.prequant,
            &mut bs.ple_proj_tmp,
            &mut bs.ple_row_tmp,
            &mut bs.ple_buf[..ple_len],
            weights,
        )?
    } else {
        false
    };

    for (layer, layer_norms) in cache.layers.iter().enumerate().take(cfg.num_layers) {
        execute_attention_sublayer_batch(
            cfg,
            layer,
            m,
            chunk_start_pos,
            layer_norms,
            &mut bs.hidden[..m * hidden_dim],
            &mut bs.norm[..m * hidden_dim],
            &mut bs.q,
            &mut bs.k,
            &mut bs.v,
            &mut bs.attn_out,
            &mut bs.proj[..m * hidden_dim],
            &mut bs.norm_tmp[..m * hidden_dim],
            &mut bs.head_norm_tmp,
            &mut bs.scores_scratch,
            &mut bs.prequant,
            kv_cache,
            weights,
        )?;
        let projected_slice = (has_projected_ple && cfg.ple_dim.is_some()).then(|| {
            let ple_dim = cfg.ple_dim.unwrap_or(0);
            &bs.ple_buf[layer * m * ple_dim..(layer + 1) * m * ple_dim]
        });
        execute_ffn_and_ple_batch(
            cfg,
            layer,
            inputs,
            projected_slice,
            cache.ple_embd_name.as_deref(),
            layer_norms,
            &mut bs.hidden[..m * hidden_dim],
            &mut bs.norm[..m * hidden_dim],
            &mut bs.proj[..m * hidden_dim],
            &mut bs.mlp_out[..m * hidden_dim],
            &mut bs.norm_tmp[..m * hidden_dim],
            &mut bs.gate,
            &mut bs.up,
            &mut bs.geglu,
            &mut bs.ple_gate,
            &mut bs.ple_gated,
            &mut bs.ple_row_tmp,
            &mut bs.prequant,
            moe_scratch,
            weights,
        )?;
    }

    finalize_gemma_logits(
        cfg,
        &bs.hidden[(m - 1) * hidden_dim..m * hidden_dim],
        cache,
        &mut bs.norm[..hidden_dim],
        logits_out,
        &mut bs.prequant,
        weights,
    )
}

pub(crate) fn validate_soft_prompt<'a>(
    cfg: &GemmaLayerConfig<'_>,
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

pub(crate) fn collect_prefill_inputs<'a>(
    cfg: &GemmaLayerConfig<'_>,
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

struct PrefillSpan<'a> {
    discrete_tokens: &'a [u32],
    soft_prompt: Option<(&'a [f32], usize)>,
    start_pos: usize,
    end_pos: usize,
}

fn run_prefill_sequence(
    cfg: &GemmaLayerConfig<'_>,
    span: &PrefillSpan<'_>,
    cache: &GemmaModelCache,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let total_tokens = span.end_pos - span.start_pos;
    let compute_logits = ctx.compute_logits();
    let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
    let mut final_logits = (compute_logits && !logits_buf.is_empty()).then_some(logits_buf);
    if total_tokens == 1 {
        let input = if let Some((embeds, _)) = span.soft_prompt {
            TokenInput::SoftEmbed(&embeds[..cfg.hidden_dim])
        } else {
            TokenInput::TokenId(span.discrete_tokens[0])
        };
        return with_tls_decode_scratch(cfg, |scratch, moe_scratch| {
            execute_gemma_token_cached(
                cfg,
                input,
                span.start_pos,
                GemmaTokenRun {
                    cache,
                    scratch,
                    moe_scratch,
                    kv_cache,
                    logits: final_logits,
                    weights,
                },
            )
        });
    }

    let inputs = collect_prefill_inputs(cfg, span.discrete_tokens, span.soft_prompt);
    let mut batch_scratch = GemmaBatchScratch::new(cfg, total_tokens.min(PREFILL_CHUNK_TOKENS));
    with_tls_moe_scratch(cfg.hidden_dim, |moe_scratch| {
        let mut offset = 0usize;
        while offset < total_tokens {
            let chunk_len = (total_tokens - offset).min(PREFILL_CHUNK_TOKENS);
            let is_last = offset + chunk_len == total_tokens;
            execute_gemma_prefill_chunk(
                cfg,
                &inputs[offset..offset + chunk_len],
                span.start_pos + offset,
                cache,
                &mut batch_scratch,
                moe_scratch,
                kv_cache,
                if is_last { final_logits.take() } else { None },
                weights,
            )?;
            offset += chunk_len;
        }
        Ok(())
    })
}

fn execute_gemma_prefill(
    cfg: &GemmaLayerConfig<'_>,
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
    let span = PrefillSpan {
        discrete_tokens: &discrete_tokens,
        soft_prompt,
        start_pos,
        end_pos,
    };
    run_prefill_sequence(cfg, &span, &cache, ctx, weights)?;
    ctx.advance_position(total_tokens)?;
    Ok(())
}

fn execute_gemma_decode(
    cfg: &GemmaLayerConfig<'_>,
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
    let compute_logits = ctx.compute_logits();
    let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
    let logits = (compute_logits && !logits_buf.is_empty()).then_some(logits_buf);
    with_tls_decode_scratch(cfg, |scratch, moe_scratch| {
        execute_gemma_token_cached(
            cfg,
            TokenInput::TokenId(tok),
            pos,
            GemmaTokenRun {
                cache: &cache,
                scratch,
                moe_scratch,
                kv_cache,
                logits,
                weights,
            },
        )
    })?;
    ctx.advance_position(1)?;
    Ok(())
}

fn validate_gemma_layer_weights(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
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
            head_dim,
        )?;
        if cfg.has_kv(layer) {
            let _ = require_layer_1d_f32(
                weights,
                cfg.architecture,
                layer,
                "attn_k_norm.weight",
                &["self_attn.k_norm.weight"],
                head_dim,
            )?;
        }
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
        if try_lookup_layer_tensor(weights, layer, "ffn_gate.weight", &["mlp.gate_proj.weight"])?
            .is_some()
            || try_lookup_layer_tensor(
                weights,
                layer,
                "ffn_gate_shexp.weight",
                &["mlp.shared_expert.gate_proj.weight"],
            )?
            .is_some()
        {
            let _ = load_dense_ffn_views(cfg, layer, weights)?;
        }
        if let Some(scale_view) = try_lookup_layer_tensor(
            weights,
            layer,
            "ffn_gate_inp.scale",
            &["mlp.router.scale", "router.scale", "mlp.gate.scale"],
        )? {
            let _ = weights::decode_1d_f32_strict(&scale_view, cfg.architecture, cfg.hidden_dim)?;
        }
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
            &["post_norm.weight", "post_per_layer_input_norm.weight"],
            cfg.hidden_dim,
        )?;
    }
    Ok(())
}

fn validate_gemma_model_weights(
    recipe: &dyn ArchRecipe,
    cfg: &GemmaLayerConfig<'_>,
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
    if let Some(ple_dim) = cfg.ple_dim {
        let model_proj = try_lookup_tensor_aliases(weights, PLE_MODEL_PROJ_ALIASES)?;
        let proj_norm = try_lookup_tensor_aliases(weights, PLE_PROJ_NORM_ALIASES)?;
        if let Some(mp) = model_proj {
            let total_ple = ple_dim * cfg.num_layers;
            let _ = validate_2d_matvec_view(mp, cfg.architecture, cfg.hidden_dim, total_ple)?;
            let pn = proj_norm.ok_or_else(|| {
                missing_tensor_err(
                    "per_layer_proj_norm.weight",
                    "per_layer_model_proj.weight requires per_layer_proj_norm.weight",
                )
            })?;
            let _ = weights::decode_1d_f32_strict(&pn, cfg.architecture, ple_dim)?;
        } else if let Some(pn) = proj_norm {
            let _ = weights::decode_1d_f32_strict(&pn, cfg.architecture, ple_dim)?;
        }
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
        validate_gemma_model_weights(self, &cfg, self.vocab_size, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_prefill(&cfg, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_decode(&cfg, ctx, weights)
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
        validate_gemma_model_weights(self, &cfg, self.vocab_size, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_prefill(&cfg, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = self.layer_config()?;
        execute_gemma_decode(&cfg, ctx, weights)
    }
}
