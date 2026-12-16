//! Model-scoped 1D norm weight cache and reusable decode/prefill scratch buffers for
//! zero-steady-state-allocation inference in `jero-arch-gemma`.

use std::sync::{Arc, RwLock};

use jero_core::{K3Error, ModelWeights};
use jero_kernels_rvv::PreQuantizedInput;

use crate::GemmaLayerConfig;
use crate::weights::{
    OUTPUT_NORM_ALIASES, PLE_PROJ_NORM_ALIASES, ROPE_FREQS_ALIASES, decode_1d_f32_strict,
    lookup_layer_tensor, lookup_tensor_aliases, try_lookup_layer_tensor, try_lookup_tensor_aliases,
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
    config_fingerprint: u64,
}

fn fnv1a_step(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn hash_usize(hash: u64, val: usize) -> u64 {
    fnv1a_step(hash, &val.to_le_bytes())
}

fn hash_config(cfg: &GemmaLayerConfig<'_>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    h = fnv1a_step(h, cfg.architecture.as_bytes());
    h = fnv1a_step(
        h,
        &[
            u8::from(cfg.is_gemma4),
            u8::from(cfg.use_double_wide_mlp),
            u8::from(cfg.use_qk_norm),
            u8::from(cfg.norm_mode.is_unit_offset()),
        ],
    );
    for val in [
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.ffn_dim,
        cfg.expert_ffn_dim.unwrap_or(0),
        cfg.n_heads_q,
        cfg.n_heads_kv,
        cfg.head_dim,
        cfg.head_dim_swa.unwrap_or(0),
        cfg.shared_kv_layers,
        cfg.ple_dim.unwrap_or(0),
        cfg.num_experts.unwrap_or(0),
        cfg.ffn_dim_per_layer.len(),
        cfg.n_heads_q_per_layer.len(),
        cfg.n_heads_kv_per_layer.len(),
        cfg.sliding_window_pattern.len(),
    ] {
        h = hash_usize(h, val);
    }
    for &v in cfg.ffn_dim_per_layer {
        h = hash_usize(h, v);
    }
    for &v in cfg.n_heads_q_per_layer {
        h = hash_usize(h, v);
    }
    for &v in cfg.n_heads_kv_per_layer {
        h = hash_usize(h, v);
    }
    for &b in cfg.sliding_window_pattern {
        h = fnv1a_step(h, &[u8::from(b)]);
    }
    h
}

#[derive(Debug)]
pub(crate) struct CachedLayerNorms {
    pub(crate) attn: Arc<[f32]>,
    pub(crate) q: Option<Arc<[f32]>>,
    pub(crate) k: Option<Arc<[f32]>>,
    pub(crate) post_attn: Option<Arc<[f32]>>,
    pub(crate) rope_freqs: Option<Arc<[f32]>>,
    pub(crate) ffn: Arc<[f32]>,
    pub(crate) post_ffw: Option<Arc<[f32]>>,
    pub(crate) post_ffw_1: Option<Arc<[f32]>>,
    pub(crate) pre_ffw_2: Option<Arc<[f32]>>,
    pub(crate) post_ffw_2: Option<Arc<[f32]>>,
    pub(crate) ffn_gate_inp_scale: Option<Arc<[f32]>>,
    pub(crate) down_exps_scale: Option<Arc<[f32]>>,
    pub(crate) ple_post: Option<Arc<[f32]>>,
    pub(crate) out_scale: Option<f32>,
}

#[derive(Debug)]
pub(crate) struct GemmaModelCache {
    pub(crate) output_norm: Arc<[f32]>,
    pub(crate) per_layer_proj_norm: Option<Arc<[f32]>>,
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

fn load_optional_rope_freqs(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    head_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<Option<Arc<[f32]>>, K3Error> {
    if !cfg.is_global_layer(layer) {
        return Ok(None);
    }
    let view =
        match try_lookup_layer_tensor(weights, layer, "rope_freqs.weight", &["rope_freqs.weight"])?
        {
            Some(v) => Some(v),
            None => try_lookup_tensor_aliases(weights, ROPE_FREQS_ALIASES)?,
        };
    match view {
        Some(v) => {
            let decoded = decode_1d_f32_strict(&v, cfg.architecture, head_dim / 2)?;
            Ok(Some(Arc::from(decoded)))
        }
        None => Ok(None),
    }
}

fn build_cache_key(
    cfg: &GemmaLayerConfig<'_>,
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
        config_fingerprint: hash_config(cfg),
    })
}

struct LayerAttnNorms {
    attn: Arc<[f32]>,
    q: Option<Arc<[f32]>>,
    k: Option<Arc<[f32]>>,
    post_attn: Option<Arc<[f32]>>,
    rope_freqs: Option<Arc<[f32]>>,
}

fn load_layer_attn_norms(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<LayerAttnNorms, K3Error> {
    let unit_offset = cfg.norm_mode.is_unit_offset();
    let layer_head_dim = cfg.layer_head_dim(layer);
    let attn = load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "attn_norm.weight",
        &["input_layernorm.weight"],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let q = if cfg.use_qk_norm {
        Some(load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "attn_q_norm.weight",
            &["self_attn.q_norm.weight"],
            layer_head_dim,
            unit_offset,
        )?)
    } else {
        None
    };
    let k = if cfg.use_qk_norm && cfg.has_kv(layer) {
        Some(load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "attn_k_norm.weight",
            &["self_attn.k_norm.weight"],
            layer_head_dim,
            unit_offset,
        )?)
    } else {
        None
    };
    let post_attn = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "post_attention_norm.weight",
        &["post_attention_layernorm.weight"],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let rope_freqs = load_optional_rope_freqs(cfg, layer, layer_head_dim, weights)?;
    Ok(LayerAttnNorms {
        attn,
        q,
        k,
        post_attn,
        rope_freqs,
    })
}

struct LayerTailNorms {
    ffn_gate_inp_scale: Option<Arc<[f32]>>,
    down_exps_scale: Option<Arc<[f32]>>,
    ple_post: Option<Arc<[f32]>>,
    out_scale: Option<f32>,
}

fn load_layer_tail_norms(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<LayerTailNorms, K3Error> {
    let unit_offset = cfg.norm_mode.is_unit_offset();
    let ffn_gate_inp_scale = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "ffn_gate_inp.scale",
        &["mlp.router.scale", "router.scale", "mlp.gate.scale"],
        cfg.hidden_dim,
        false,
    )?;
    let down_exps_scale = if let Some(n_exp) = cfg.num_experts {
        try_load_cached_1d(
            weights,
            cfg.architecture,
            layer,
            "ffn_down_exps.scale",
            &["mlp.experts.per_expert_scale", "experts.per_expert_scale"],
            n_exp,
            false,
        )?
    } else {
        None
    };
    let ple_post = if cfg.ple_dim.is_some() {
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
    let out_scale = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "out_scale.weight",
        &["layer_scalar", "layer_scalar.weight"],
        1,
        false,
    )?
    .map(|s| s[0]);
    Ok(LayerTailNorms {
        ffn_gate_inp_scale,
        down_exps_scale,
        ple_post,
        out_scale,
    })
}

fn load_cached_layer_norms(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<CachedLayerNorms, K3Error> {
    let unit_offset = cfg.norm_mode.is_unit_offset();
    let attn_norms = load_layer_attn_norms(cfg, layer, weights)?;
    let ffn = load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "ffn_norm.weight",
        &["pre_feedforward_layernorm.weight"],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let post_ffw = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "post_ffw_norm.weight",
        &["post_feedforward_layernorm.weight"],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let post_ffw_1 = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "post_ffw_norm_1.weight",
        &[
            "post_ffw1_norm.weight",
            "post_feedforward_layernorm_1.weight",
        ],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let pre_ffw_2 = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "pre_ffw_norm_2.weight",
        &["pre_ffw2_norm.weight", "pre_feedforward_layernorm_2.weight"],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let post_ffw_2 = try_load_cached_1d(
        weights,
        cfg.architecture,
        layer,
        "post_ffw_norm_2.weight",
        &[
            "post_ffw2_norm.weight",
            "post_feedforward_layernorm_2.weight",
        ],
        cfg.hidden_dim,
        unit_offset,
    )?;
    let tail = load_layer_tail_norms(cfg, layer, weights)?;

    Ok(CachedLayerNorms {
        attn: attn_norms.attn,
        q: attn_norms.q,
        k: attn_norms.k,
        post_attn: attn_norms.post_attn,
        rope_freqs: attn_norms.rope_freqs,
        ffn,
        post_ffw,
        post_ffw_1,
        pre_ffw_2,
        post_ffw_2,
        ffn_gate_inp_scale: tail.ffn_gate_inp_scale,
        down_exps_scale: tail.down_exps_scale,
        ple_post: tail.ple_post,
        out_scale: tail.out_scale,
    })
}

fn build_model_cache(
    cfg: &GemmaLayerConfig<'_>,
    weights: &dyn ModelWeights,
) -> Result<GemmaModelCache, K3Error> {
    let unit_offset = cfg.norm_mode.is_unit_offset();
    let out_view = lookup_tensor_aliases(weights, OUTPUT_NORM_ALIASES)?;
    let output_norm = finalize_norm_vec(
        decode_1d_f32_strict(&out_view, cfg.architecture, cfg.hidden_dim)?,
        unit_offset,
    );

    let per_layer_proj_norm = if let Some(ple_dim) = cfg.ple_dim
        && let Some(view) = try_lookup_tensor_aliases(weights, PLE_PROJ_NORM_ALIASES)?
    {
        Some(finalize_norm_vec(
            decode_1d_f32_strict(&view, cfg.architecture, ple_dim)?,
            unit_offset,
        ))
    } else {
        None
    };

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for layer in 0..cfg.num_layers {
        layers.push(load_cached_layer_norms(cfg, layer, weights)?);
    }

    Ok(GemmaModelCache {
        output_norm,
        per_layer_proj_norm,
        layers,
    })
}

pub(crate) fn get_or_build_model_cache(
    cfg: &GemmaLayerConfig<'_>,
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
    pub(crate) mlp_out: Vec<f32>,
    pub(crate) head_norm_tmp: Vec<f32>,
    pub(crate) scores_scratch: Vec<f32>,
    pub(crate) ple_buf: Vec<f32>,
    pub(crate) ple_gate_out: Vec<f32>,
    pub(crate) ple_gated: Vec<f32>,
    pub(crate) ple_proj_out: Vec<f32>,
    pub(crate) ple_row_tmp: Vec<f32>,
    pub(crate) prequant: PreQuantizedInput,
}

impl GemmaDecodeScratch {
    pub(crate) fn new(cfg: &GemmaLayerConfig<'_>) -> Self {
        let q_dim = cfg.max_q_dim();
        let kv_dim = cfg.max_kv_dim();
        let head_dim = cfg.max_head_dim();
        let ffn_dim = cfg.max_dense_ffn_dim().max(1);
        let ple_dim = cfg.ple_dim.unwrap_or(0);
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
            mlp_out: vec![0.0_f32; cfg.hidden_dim],
            head_norm_tmp: vec![0.0_f32; head_dim],
            scores_scratch: Vec::new(),
            ple_buf: vec![0.0_f32; ple_dim * cfg.num_layers],
            ple_gate_out: vec![0.0_f32; ple_dim],
            ple_gated: vec![0.0_f32; ple_dim],
            ple_proj_out: vec![0.0_f32; cfg.hidden_dim],
            ple_row_tmp: Vec::new(),
            prequant: PreQuantizedInput::new(),
        }
    }
}
