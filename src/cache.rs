//! Model-scoped 1D norm weight cache and reusable decode/prefill scratch buffers for
//! zero-steady-state-allocation inference in `jero-arch-gemma`.

use std::sync::{Arc, RwLock};

use jero_core::{K3Error, ModelWeights};
use jero_kernels_rvv::{QuantizedInputQ8_0, QuantizedInputQ8K};

use crate::GemmaLayerConfig;
use crate::weights::{
    OUTPUT_NORM_ALIASES, decode_1d_f32_strict, lookup_layer_tensor, lookup_tensor_aliases,
    try_lookup_layer_tensor,
};

const MAX_CACHED_MODELS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct GemmaCacheKey {
    weights_ptr: usize,
    tensor_count: usize,
    total_weight_bytes: usize,
    out_norm_ptr: usize,
    blk0_attn_norm_ptr: usize,
    norm_fingerprint: u64,
    num_layers: usize,
    hidden_dim: usize,
    head_dim: usize,
    use_qk_norm: bool,
    use_unit_offset_norm: bool,
    has_ple: bool,
}

fn fnv1a_step(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[derive(Debug)]
pub(crate) struct CachedLayerNorms {
    pub(crate) attn: Arc<[f32]>,
    pub(crate) q: Option<Arc<[f32]>>,
    pub(crate) k: Option<Arc<[f32]>>,
    pub(crate) post_attn: Option<Arc<[f32]>>,
    pub(crate) ffn: Arc<[f32]>,
    pub(crate) post_ffw: Option<Arc<[f32]>>,
    pub(crate) ple_post: Option<Arc<[f32]>>,
}

#[derive(Debug)]
pub(crate) struct GemmaModelCache {
    pub(crate) output_norm: Arc<[f32]>,
    pub(crate) layers: Vec<CachedLayerNorms>,
}

static GEMMA_MODEL_CACHE: RwLock<Vec<(GemmaCacheKey, Arc<GemmaModelCache>)>> =
    RwLock::new(Vec::new());

fn finalize_norm_vec(mut vals: Vec<f32>, unit_offset: bool) -> Arc<[f32]> {
    if unit_offset {
        for v in &mut vals {
            *v += 1.0_f32;
        }
    }
    Arc::from(vals)
}

fn load_cached_1d(
    weights: &dyn ModelWeights,
    arch: &str,
    layer: usize,
    gguf_suffix: &str,
    hf_suffixes: &[&str],
    expected_len: usize,
    unit_offset: bool,
) -> Result<Arc<[f32]>, K3Error> {
    let view = lookup_layer_tensor(weights, layer, gguf_suffix, hf_suffixes)?;
    let decoded = decode_1d_f32_strict(&view, arch, expected_len)?;
    Ok(finalize_norm_vec(decoded, unit_offset))
}

fn try_load_cached_1d(
    weights: &dyn ModelWeights,
    arch: &str,
    layer: usize,
    gguf_suffix: &str,
    hf_suffixes: &[&str],
    expected_len: usize,
    unit_offset: bool,
) -> Result<Option<Arc<[f32]>>, K3Error> {
    match try_lookup_layer_tensor(weights, layer, gguf_suffix, hf_suffixes)? {
        Some(view) => {
            let decoded = decode_1d_f32_strict(&view, arch, expected_len)?;
            Ok(Some(finalize_norm_vec(decoded, unit_offset)))
        }
        None => Ok(None),
    }
}

fn build_cache_key(
    cfg: GemmaLayerConfig,
    weights: &dyn ModelWeights,
) -> Result<GemmaCacheKey, K3Error> {
    let out_norm_view = lookup_tensor_aliases(weights, OUTPUT_NORM_ALIASES)?;
    let blk0_attn_view =
        lookup_layer_tensor(weights, 0, "attn_norm.weight", &["input_layernorm.weight"])?;
    let mut fp = fnv1a_step(0xcbf2_9ce4_8422_2325, out_norm_view.as_bytes());
    fp = fnv1a_step(fp, blk0_attn_view.as_bytes());
    Ok(GemmaCacheKey {
        weights_ptr: std::ptr::from_ref::<dyn ModelWeights>(weights).cast::<()>() as usize,
        tensor_count: weights.tensor_count(),
        total_weight_bytes: weights.total_weight_bytes(),
        out_norm_ptr: out_norm_view.as_bytes().as_ptr() as usize,
        blk0_attn_norm_ptr: blk0_attn_view.as_bytes().as_ptr() as usize,
        norm_fingerprint: fp,
        num_layers: cfg.num_layers,
        hidden_dim: cfg.hidden_dim,
        head_dim: cfg.head_dim,
        use_qk_norm: cfg.use_qk_norm,
        use_unit_offset_norm: cfg.use_unit_offset_norm,
        has_ple: cfg.ple_dim.is_some(),
    })
}

fn build_model_cache(
    cfg: GemmaLayerConfig,
    weights: &dyn ModelWeights,
) -> Result<GemmaModelCache, K3Error> {
    let unit_offset = cfg.use_unit_offset_norm;
    let out_view = lookup_tensor_aliases(weights, OUTPUT_NORM_ALIASES)?;
    let output_norm = finalize_norm_vec(
        decode_1d_f32_strict(&out_view, cfg.architecture, cfg.hidden_dim)?,
        unit_offset,
    );

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for layer in 0..cfg.num_layers {
        let attn_norm = load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "attn_norm.weight",
            &["input_layernorm.weight"],
            cfg.hidden_dim,
            unit_offset,
        )?;
        let (q_norm, k_norm) = if cfg.use_qk_norm {
            let qn = load_cached_1d(
                weights,
                cfg.architecture,
                layer,
                "attn_q_norm.weight",
                &["self_attn.q_norm.weight"],
                cfg.head_dim,
                unit_offset,
            )?;
            let kn = load_cached_1d(
                weights,
                cfg.architecture,
                layer,
                "attn_k_norm.weight",
                &["self_attn.k_norm.weight"],
                cfg.head_dim,
                unit_offset,
            )?;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };
        let post_attn_norm = try_load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "post_attention_norm.weight",
            &["post_attention_layernorm.weight"],
            cfg.hidden_dim,
            unit_offset,
        )?;
        let ffn_norm = load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "ffn_norm.weight",
            &["pre_feedforward_layernorm.weight"],
            cfg.hidden_dim,
            unit_offset,
        )?;
        let post_ffw_norm = try_load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "post_ffw_norm.weight",
            &["post_feedforward_layernorm.weight"],
            cfg.hidden_dim,
            unit_offset,
        )?;
        let ple_post_norm = if cfg.ple_dim.is_some() {
            Some(load_cached_1d(
                weights,
                cfg.architecture,
                layer,
                "per_layer_post_norm.weight",
                &["post_per_layer_input_norm.weight"],
                cfg.hidden_dim,
                unit_offset,
            )?)
        } else {
            None
        };

        layers.push(CachedLayerNorms {
            attn: attn_norm,
            q: q_norm,
            k: k_norm,
            post_attn: post_attn_norm,
            ffn: ffn_norm,
            post_ffw: post_ffw_norm,
            ple_post: ple_post_norm,
        });
    }

    Ok(GemmaModelCache {
        output_norm,
        layers,
    })
}

pub(crate) fn get_or_build_model_cache(
    cfg: GemmaLayerConfig,
    weights: &dyn ModelWeights,
) -> Result<Arc<GemmaModelCache>, K3Error> {
    let key = build_cache_key(cfg, weights)?;
    if let Ok(guard) = GEMMA_MODEL_CACHE.read()
        && let Some((_, cached)) = guard.iter().find(|(k, _)| *k == key)
    {
        return Ok(Arc::clone(cached));
    }

    let built = Arc::new(build_model_cache(cfg, weights)?);
    if let Ok(mut guard) = GEMMA_MODEL_CACHE.write() {
        if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(existing));
        }
        if guard.len() >= MAX_CACHED_MODELS {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&built)));
    }
    Ok(built)
}

#[derive(Debug)]
pub(crate) struct GemmaDecodeScratch {
    pub(crate) hidden: Vec<f32>,
    pub(crate) norm_hidden: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) proj_attn: Vec<f32>,
    pub(crate) norm_tmp: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) geglu: Vec<f32>,
    pub(crate) ffn_out: Vec<f32>,
    pub(crate) head_norm_tmp: Vec<f32>,
    pub(crate) scores_scratch: Vec<f32>,
    pub(crate) q8k: QuantizedInputQ8K,
    pub(crate) q8_0: QuantizedInputQ8_0,
}

impl GemmaDecodeScratch {
    pub(crate) fn new(cfg: GemmaLayerConfig) -> Self {
        let q_dim = cfg.n_heads_q * cfg.head_dim;
        let kv_dim = cfg.n_heads_kv * cfg.head_dim;
        let ffn_dim = cfg.ffn_dim.max(1);
        let max_q8_cols = cfg.hidden_dim.max(ffn_dim).max(q_dim);
        Self {
            hidden: vec![0.0_f32; cfg.hidden_dim],
            norm_hidden: vec![0.0_f32; cfg.hidden_dim],
            q: vec![0.0_f32; q_dim],
            k: vec![0.0_f32; kv_dim],
            v: vec![0.0_f32; kv_dim],
            attn_out: vec![0.0_f32; q_dim],
            proj_attn: vec![0.0_f32; cfg.hidden_dim],
            norm_tmp: vec![0.0_f32; cfg.hidden_dim],
            gate: vec![0.0_f32; ffn_dim],
            up: vec![0.0_f32; ffn_dim],
            geglu: vec![0.0_f32; ffn_dim],
            ffn_out: vec![0.0_f32; cfg.hidden_dim],
            head_norm_tmp: vec![0.0_f32; cfg.head_dim],
            scores_scratch: Vec::new(),
            q8k: QuantizedInputQ8K::with_capacity_elements(max_q8_cols),
            q8_0: QuantizedInputQ8_0::with_capacity_elements(max_q8_cols),
        }
    }
}
