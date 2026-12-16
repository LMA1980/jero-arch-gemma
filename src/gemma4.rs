//! Gemma 4 architecture helpers: hybrid SWA/global metadata parsing, proportional `RoPE`
//! with optional `rope_freqs.weight`, scale-free `RMSNorm`, and `PLE` input projection.

use jero_core::{
    GgufArray, GgufFile, GgufValue, K3Error, ModelWeights, SafeTensorsFile, TensorDescriptor,
};
use jero_kernels_rvv::{
    BaselineKernel, PreQuantizedInput, RopeScalingConfig, RopeType, VectorKernel,
    apply_rope_inplace_with_layout, apply_rope_with_inv_freq_and_layout, dequantize_token_row,
    precompute_rope_inv_freq,
};

use crate::weights::{
    PLE_EMBD_ALIASES, PLE_MODEL_PROJ_ALIASES, capability_err, lookup_tensor_aliases,
    matmul_prequant_any, tensor_bounds_err, try_lookup_tensor_aliases, validate_2d_matvec_view,
};
use crate::{
    Gemma4Recipe, GemmaLayerConfig, infer_ple_row_width, parse_gguf_attn_scale,
    parse_gguf_linear_rope_factor, parse_st_attn_scale, parse_st_f32, parse_st_linear_rope_factor,
    parse_st_usize,
};

const MAX_STACK_ROPE_PAIRS: usize = 256;

pub(crate) fn parse_gguf_bool_array(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<Vec<bool>> {
    for &key in keys {
        let Some(val) = gguf.metadata_value(key) else {
            continue;
        };
        if let Some(GgufArray::Bool(items)) = val.as_array()
            && !items.is_empty()
        {
            return Some(items.clone());
        }
        if let Some(ints) = val.as_usize_array()
            && !ints.is_empty()
        {
            return Some(ints.into_iter().map(|v| v != 0).collect());
        }
    }
    None
}

pub(crate) fn parse_gguf_usize_array(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<Vec<usize>> {
    for &key in keys {
        if let Some(arr) = gguf
            .metadata_value(key)
            .and_then(GgufValue::as_usize_array)
            .filter(|v| !v.is_empty())
        {
            return Some(arr);
        }
    }
    None
}

pub(crate) fn parse_gguf_bool(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<bool> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            if let Some(b) = val.as_bool() {
                return Some(b);
            }
            if let Some(u) = val.as_u64() {
                return Some(u != 0);
            }
        }
    }
    None
}

pub(crate) fn parse_gguf_usize(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Some(v) = gguf.metadata_value(key).and_then(GgufValue::as_usize) {
            return Some(v);
        }
    }
    None
}

pub(crate) fn parse_st_bool(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<bool> {
    for &key in keys {
        let Some(raw) = st.metadata_value(key) else {
            continue;
        };
        let t = raw.trim();
        if t.eq_ignore_ascii_case("true") || t == "1" {
            return Some(true);
        }
        if t.eq_ignore_ascii_case("false") || t == "0" {
            return Some(false);
        }
    }
    None
}

pub(crate) fn parse_st_usize_allow_zero(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Some(val) = st
            .metadata_value(key)
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            return Some(val);
        }
    }
    None
}

pub(crate) fn parse_st_swa_pattern(st: &SafeTensorsFile<'_>) -> Option<Vec<bool>> {
    for key in [
        "sliding_window_pattern",
        "gemma4.attention.sliding_window_pattern",
        "attention.sliding_window_pattern",
    ] {
        if let Some(raw) = st.metadata_value(key) {
            let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            let mut valid = true;
            for item in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let unquoted = item.trim_matches('"').trim_matches('\'');
                if unquoted.eq_ignore_ascii_case("true") || unquoted == "1" {
                    out.push(true);
                } else if unquoted.eq_ignore_ascii_case("false") || unquoted == "0" {
                    out.push(false);
                } else {
                    valid = false;
                    break;
                }
            }
            if valid && !out.is_empty() {
                return Some(out);
            }
        }
    }
    if let Some(raw) = st.metadata_value("layer_types") {
        let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
        let mut out = Vec::new();
        let mut valid = true;
        for item in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let unquoted = item.trim_matches('"').trim_matches('\'');
            if unquoted.eq_ignore_ascii_case("sliding_attention")
                || unquoted.eq_ignore_ascii_case("swa")
            {
                out.push(true);
            } else if unquoted.eq_ignore_ascii_case("full_attention")
                || unquoted.eq_ignore_ascii_case("global")
            {
                out.push(false);
            } else {
                valid = false;
                break;
            }
        }
        if valid && !out.is_empty() {
            return Some(out);
        }
    }
    None
}

pub(crate) fn parse_st_usize_array(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<Vec<usize>> {
    for &key in keys {
        let Some(raw) = st.metadata_value(key) else {
            continue;
        };
        let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
        if !trimmed.contains(',') && !raw.trim().starts_with('[') {
            continue;
        }
        let mut out = Vec::new();
        let mut valid = true;
        for item in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(v) = item.parse::<usize>() {
                out.push(v);
            } else {
                valid = false;
                break;
            }
        }
        if valid && !out.is_empty() {
            return Some(out);
        }
    }
    None
}

fn find_layer_desc<'a>(
    tensors: &'a [TensorDescriptor],
    layer: usize,
    gguf_suffix: &str,
    hf_suffixes: &[&str],
) -> Option<&'a TensorDescriptor> {
    let gguf_name = format!("blk.{layer}.{gguf_suffix}");
    if let Some(desc) = tensors.iter().find(|t| t.name() == gguf_name) {
        return Some(desc);
    }
    for prefix in [
        "model.layers.",
        "language_model.model.layers.",
        "model.language_model.layers.",
        "layers.",
    ] {
        for hf_suffix in hf_suffixes {
            let candidate = format!("{prefix}{layer}.{hf_suffix}");
            if let Some(desc) = tensors.iter().find(|t| t.name() == candidate) {
                return Some(desc);
            }
        }
    }
    None
}

fn infer_layer_head_dim(
    tensors: &[TensorDescriptor],
    layer: usize,
    hidden_dim: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
) -> Option<usize> {
    if let Some(qn) = find_layer_desc(
        tensors,
        layer,
        "attn_q_norm.weight",
        &["self_attn.q_norm.weight"],
    ) && qn.shape().len() == 1
        && qn.shape()[0] >= 2
    {
        return Some(qn.shape()[0]);
    }
    if n_heads_kv > 0
        && let Some(k) = find_layer_desc(
            tensors,
            layer,
            "attn_k.weight",
            &["self_attn.k_proj.weight"],
        )
        && k.shape().len() == 2
        && let Some(k_out) = other_2d_dim(k.shape(), hidden_dim)
        && k_out % n_heads_kv == 0
    {
        return Some(k_out / n_heads_kv);
    }
    if n_heads_q > 0
        && let Some(q) = find_layer_desc(
            tensors,
            layer,
            "attn_q.weight",
            &["self_attn.q_proj.weight"],
        )
        && q.shape().len() == 2
        && let Some(q_out) = other_2d_dim(q.shape(), hidden_dim)
        && q_out % n_heads_q == 0
    {
        return Some(q_out / n_heads_q);
    }
    None
}

fn other_2d_dim(shape: &[usize], known: usize) -> Option<usize> {
    if known == 0 || shape.len() != 2 {
        return None;
    }
    if shape[0] == known && shape[1] > 0 {
        Some(shape[1])
    } else if shape[1] == known && shape[0] > 0 {
        Some(shape[0])
    } else {
        None
    }
}

fn infer_shared_kv_layers(tensors: &[TensorDescriptor], recipe: &mut Gemma4Recipe) {
    if recipe.shared_kv_layers != 0
        || find_layer_desc(tensors, 0, "attn_k.weight", &["self_attn.k_proj.weight"]).is_none()
    {
        return;
    }
    let mut trailing_no_kv = 0usize;
    for l in (0..recipe.num_layers).rev() {
        let has_q =
            find_layer_desc(tensors, l, "attn_q.weight", &["self_attn.q_proj.weight"]).is_some();
        let has_k =
            find_layer_desc(tensors, l, "attn_k.weight", &["self_attn.k_proj.weight"]).is_some();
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

fn infer_swa_global_head_dims(tensors: &[TensorDescriptor], recipe: &mut Gemma4Recipe) {
    if recipe.head_dim_swa.is_some() {
        return;
    }
    let mut swa_hd = None;
    let mut global_hd = None;
    for l in 0..recipe.num_layers {
        let nq = recipe.layer_n_heads_q(l);
        let nkv = recipe.layer_n_heads_kv(l);
        if let Some(hd) = infer_layer_head_dim(tensors, l, recipe.hidden_dim, nq, nkv) {
            if recipe.is_swa_layer(l) {
                swa_hd.get_or_insert(hd);
            } else {
                global_hd.get_or_insert(hd);
            }
        }
    }
    if let (Some(s), Some(g)) = (swa_hd, global_hd)
        && s != g
    {
        recipe.head_dim = g;
        recipe.head_dim_swa = Some(s);
    }
}

fn infer_per_layer_ffn_dims(tensors: &[TensorDescriptor], recipe: &mut Gemma4Recipe) {
    if !recipe.ffn_dim_per_layer.is_empty() {
        return;
    }
    let mut per_layer = Vec::with_capacity(recipe.num_layers);
    let mut any_diff = false;
    let mut first = None;
    for l in 0..recipe.num_layers {
        let width = find_layer_desc(
            tensors,
            l,
            "ffn_gate.weight",
            &["mlp.gate_proj.weight", "mlp.gate_shexp.weight"],
        )
        .and_then(|d| other_2d_dim(d.shape(), recipe.hidden_dim));
        if let Some(w) = width {
            if let Some(f) = first {
                if w != f {
                    any_diff = true;
                }
            } else {
                first = Some(w);
            }
            per_layer.push(w);
        }
    }
    if any_diff && per_layer.len() == recipe.num_layers {
        if let Some(&max_w) = per_layer.iter().max() {
            recipe.ffn_dim = max_w;
        }
        recipe.ffn_dim_per_layer = per_layer;
    }
}

fn infer_expert_ffn_dim(tensors: &[TensorDescriptor], recipe: &mut Gemma4Recipe) {
    let Some(n_exp) = recipe.num_experts else {
        return;
    };
    if recipe.expert_ffn_dim.is_some() {
        return;
    }
    if let Some(gu) = find_layer_desc(
        tensors,
        0,
        "ffn_gate_up_exps.weight",
        &[
            "mlp.experts.gate_up_proj.weight",
            "mlp.experts.gate_up_proj",
        ],
    ) && gu.shape().len() == 3
        && (gu.shape()[2] == n_exp || gu.shape()[0] == n_exp)
        && gu.shape()[1] % 2 == 0
        && gu.shape()[1] > 0
    {
        recipe.expert_ffn_dim = Some(gu.shape()[1] / 2);
    } else if let Some(g) = find_layer_desc(
        tensors,
        0,
        "ffn_gate_exps.weight",
        &["mlp.experts.gate_proj.weight"],
    ) && g.shape().len() == 3
        && (g.shape()[2] == n_exp || g.shape()[0] == n_exp)
        && g.shape()[1] > 0
    {
        recipe.expert_ffn_dim = Some(g.shape()[1]);
    }
}

pub(crate) fn infer_gemma4_tensor_geometry(
    tensors: &[TensorDescriptor],
    recipe: &mut Gemma4Recipe,
) {
    if tensors.is_empty() || recipe.num_layers == 0 || recipe.hidden_dim == 0 {
        return;
    }
    infer_shared_kv_layers(tensors, recipe);
    infer_swa_global_head_dims(tensors, recipe);
    infer_per_layer_ffn_dims(tensors, recipe);
    infer_expert_ffn_dim(tensors, recipe);
}

pub(crate) fn hydrate_gemma4_from_gguf(gguf: &GgufFile<'_>, recipe: &mut Gemma4Recipe) {
    let arch = gguf.architecture();
    let swa_pattern_key = format!("{arch}.attention.sliding_window_pattern");
    if let Some(pattern) = parse_gguf_bool_array(
        gguf,
        &[&swa_pattern_key, "attention.sliding_window_pattern"],
    ) {
        recipe.sliding_window_pattern = pattern;
    }

    let shared_kv_key = format!("{arch}.attention.shared_kv_layers");
    let kv_from_start_key = format!("{arch}.attention.n_layer_kv_from_start");
    if let Some(shared) = parse_gguf_usize(gguf, &[&shared_kv_key, "attention.shared_kv_layers"]) {
        recipe.shared_kv_layers = shared;
    } else if let Some(from_start) = parse_gguf_usize(
        gguf,
        &[&kv_from_start_key, "attention.n_layer_kv_from_start"],
    ) {
        recipe.shared_kv_layers = recipe.num_layers.saturating_sub(from_start);
    }

    let key_len_swa_key = format!("{arch}.attention.key_length_swa");
    let val_len_swa_key = format!("{arch}.attention.value_length_swa");
    if let Some(swa_hd) = parse_gguf_usize(
        gguf,
        &[
            &key_len_swa_key,
            "attention.key_length_swa",
            &val_len_swa_key,
            "attention.value_length_swa",
        ],
    ) && swa_hd >= 2
    {
        recipe.head_dim_swa = Some(swa_hd);
    }

    let head_count_key = format!("{arch}.attention.head_count");
    if let Some(heads_q) = parse_gguf_usize_array(gguf, &[&head_count_key]) {
        if let Some(&max_q) = heads_q.iter().max()
            && max_q > 0
        {
            recipe.n_heads_q = max_q;
        }
        recipe.n_heads_q_per_layer = heads_q;
    }

    let ffn_arr_key = format!("{arch}.feed_forward_length");
    if let Some(ff_arr) = parse_gguf_usize_array(gguf, &[&ffn_arr_key]) {
        if let Some(&max_ff) = ff_arr.iter().max()
            && max_ff > 0
        {
            recipe.ffn_dim = max_ff;
        }
        recipe.ffn_dim_per_layer = ff_arr;
    }

    let double_wide_key = format!("{arch}.use_double_wide_mlp");
    let attn_double_wide_key = format!("{arch}.attention.use_double_wide_mlp");
    if let Some(dw) = parse_gguf_bool(gguf, &[&double_wide_key, &attn_double_wide_key]) {
        recipe.use_double_wide_mlp = dw;
    }

    hydrate_gemma4_gguf_rope_and_ple(gguf, recipe);
    infer_gemma4_tensor_geometry(gguf.metadata().tensors(), recipe);
}

fn hydrate_gemma4_gguf_rope_and_ple(gguf: &GgufFile<'_>, recipe: &mut Gemma4Recipe) {
    let arch = gguf.architecture();
    let swa_rope_key = format!("{arch}.rope.freq_base_swa");
    let local_key = format!("{arch}.rope.freq_base_local");
    for key in [
        swa_rope_key.as_str(),
        "rope.freq_base_swa",
        local_key.as_str(),
        "rope.freq_base_local",
    ] {
        if let Some(local_theta) = gguf
            .metadata_value(key)
            .and_then(GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rope_freq_base_local = local_theta;
            break;
        }
    }

    let rot_swa_key = format!("{arch}.rope.dimension_count_swa");
    if let Some(rot_swa) = parse_gguf_usize(gguf, &[&rot_swa_key, "rope.dimension_count_swa"])
        && rot_swa >= 2
        && rot_swa % 2 == 0
    {
        recipe.rotary_dim_swa = Some(rot_swa);
    }
    if let Some(factor) = parse_gguf_linear_rope_factor(gguf) {
        recipe.rope_scaling_factor_global = Some(factor);
    }
    if let Some(scale) = parse_gguf_attn_scale(gguf) {
        recipe.attn_scale = Some(scale);
    }

    let ple_input_len_key = format!("{arch}.embedding_length_per_layer_input");
    let ple_len_key = format!("{arch}.per_layer_embedding_length");
    let ple_dim_key = format!("{arch}.ple_dim");
    if recipe.ple_dim.is_none()
        && let Some(ple_dim) = parse_gguf_usize(
            gguf,
            &[
                &ple_input_len_key,
                "embedding_length_per_layer_input",
                &ple_len_key,
                "per_layer_embedding_length",
                &ple_dim_key,
                "ple_dim",
            ],
        )
        .filter(|&v| v > 0)
    {
        recipe.ple_dim = Some(ple_dim);
    }
}

pub(crate) fn hydrate_gemma4_from_safetensors(st: &SafeTensorsFile<'_>, recipe: &mut Gemma4Recipe) {
    if let Some(pattern) = parse_st_swa_pattern(st) {
        recipe.sliding_window_pattern = pattern;
    }
    if let Some(shared) = parse_st_usize_allow_zero(
        st,
        &[
            "num_kv_shared_layers",
            "shared_kv_layers",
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

    if let Some(global_hd) = parse_st_usize(st, &["global_head_dim"])
        && global_hd >= 2
    {
        recipe.head_dim_swa = Some(recipe.head_dim);
        recipe.head_dim = global_hd;
    } else if let Some(swa_hd) = parse_st_usize(
        st,
        &["head_dim_swa", "key_length_swa", "attention.key_length_swa"],
    ) && swa_hd >= 2
    {
        recipe.head_dim_swa = Some(swa_hd);
    }

    if let Some(ff_arr) = parse_st_usize_array(st, &["feed_forward_length", "intermediate_size"]) {
        if let Some(&max_ff) = ff_arr.iter().max()
            && max_ff > 0
        {
            recipe.ffn_dim = max_ff;
        }
        recipe.ffn_dim_per_layer = ff_arr;
    }
    if let Some(dw) = parse_st_bool(st, &["use_double_wide_mlp"]) {
        recipe.use_double_wide_mlp = dw;
    }

    hydrate_gemma4_st_rope_and_ple(st, recipe);
    infer_gemma4_tensor_geometry(st.metadata().tensors(), recipe);
}

fn hydrate_gemma4_st_rope_and_ple(st: &SafeTensorsFile<'_>, recipe: &mut Gemma4Recipe) {
    let arch = st.architecture();
    let arch_swa_key = format!("{arch}.rope.freq_base_swa");
    let arch_local_key = format!("{arch}.rope.freq_base_local");
    if let Some(local_theta) = parse_st_f32(
        st,
        &[
            "rope_local_base_freq",
            &arch_swa_key,
            "rope.freq_base_swa",
            &arch_local_key,
            "rope.freq_base_local",
        ],
    ) {
        recipe.rope_freq_base_local = local_theta;
    }

    if let Some(partial) = parse_st_f32(
        st,
        &[
            "partial_rotary_factor",
            "rope_parameters.partial_rotary_factor",
            "full_attention.partial_rotary_factor",
        ],
    ) && partial < 1.0
    {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "head_dim and rotary_dim are small positive integers"
        )]
        let raw = ((recipe.head_dim as f32) * partial).round() as usize;
        let even = (raw / 2) * 2;
        if even >= 2 && even <= recipe.head_dim {
            recipe.rotary_dim = Some(even);
        }
    }
    if let Some(rot_swa) = parse_st_usize(st, &["rotary_dim_swa", "rope.dimension_count_swa"])
        && rot_swa >= 2
        && rot_swa % 2 == 0
    {
        recipe.rotary_dim_swa = Some(rot_swa);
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
        && let Some(ple_dim) = parse_st_usize(
            st,
            &[
                "embedding_length_per_layer_input",
                "hidden_size_per_layer_input",
                "per_layer_embedding_length",
                "ple_dim",
            ],
        )
    {
        recipe.ple_dim = Some(ple_dim);
    }
}

pub(crate) fn apply_scale_free_rmsnorm_heads_inplace(
    buf: &mut [f32],
    head_dim: usize,
    eps: f32,
) -> Result<(), K3Error> {
    if head_dim == 0 || !eps.is_finite() || eps < 0.0 || buf.len() % head_dim != 0 {
        return Err(capability_err(
            "gemma4",
            format!(
                "invalid scale-free RMSNorm geometry: len={}, head_dim={head_dim}, eps={eps}",
                buf.len()
            ),
        ));
    }
    let kernel = BaselineKernel::new();
    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let width_f32 = head_dim as f32;
    for slice in buf.chunks_exact_mut(head_dim) {
        let sum_sq = kernel.dot_product_f32(slice, slice);
        let mean_sq = sum_sq / width_f32;
        let denom = (mean_sq + eps).sqrt();
        let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
            1.0_f32 / denom
        } else {
            0.0_f32
        };
        for x in slice {
            *x *= inv_rms;
        }
    }
    Ok(())
}

pub(crate) fn apply_scale_free_rmsnorm_vec(
    out: &mut [f32],
    input: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    if input.is_empty() || out.len() != input.len() || !eps.is_finite() || eps < 0.0 {
        return Err(capability_err(
            "gemma4",
            format!(
                "invalid scale-free RMSNorm vector len: in={}, out={}, eps={eps}",
                input.len(),
                out.len()
            ),
        ));
    }
    let sum_sq = BaselineKernel::new().dot_product_f32(input, input);
    #[expect(
        clippy::cast_precision_loss,
        reason = "vector len fits comfortably in f32"
    )]
    let mean_sq = sum_sq / (input.len() as f32);
    let denom = (mean_sq + eps).sqrt();
    let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };
    for (dst, &src) in out.iter_mut().zip(input.iter()) {
        *dst = src * inv_rms;
    }
    Ok(())
}

pub(crate) fn apply_gemma_layer_rope(
    cfg: &GemmaLayerConfig<'_>,
    layer: usize,
    rope_freqs: Option<&[f32]>,
    buf: &mut [f32],
    n_heads: usize,
    start_pos: usize,
    seq_len: usize,
) -> Result<(), K3Error> {
    let head_dim = cfg.layer_head_dim(layer);
    let rotary_dim = cfg.layer_rotary_dim(layer);
    let (theta, scaling) = cfg.rope_theta_and_scaling(layer);
    let stride = n_heads * head_dim;

    if let Some(factors) = rope_freqs {
        let half = head_dim / 2;
        if factors.len() != half {
            return Err(capability_err(
                cfg.architecture,
                format!(
                    "rope_freqs len ({}) must equal head_dim / 2 ({half})",
                    factors.len()
                ),
            ));
        }
        let mut inv_freq = precompute_rope_inv_freq(head_dim, theta, scaling.as_ref(), seq_len)?;
        for (inv, &factor) in inv_freq.iter_mut().zip(factors.iter()) {
            *inv = if factor.is_finite() && factor.abs() > 0.0 && factor.abs() < 1e20 {
                *inv / factor
            } else {
                0.0_f32
            };
        }
        for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
            apply_rope_with_inv_freq_and_layout(
                tok,
                head_dim,
                head_dim,
                RopeType::NeoX,
                start_pos + offset,
                &inv_freq,
            )?;
        }
        return Ok(());
    }

    if cfg.is_gemma4 && rotary_dim < head_dim {
        let half = rotary_dim / 2;
        let linear_factor = match scaling.as_ref() {
            Some(RopeScalingConfig::Linear { factor }) => *factor,
            _ => 1.0_f32,
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        let head_dim_f32 = head_dim as f32;
        let mut inv_stack = [0.0_f32; MAX_STACK_ROPE_PAIRS];
        let mut inv_heap = Vec::new();
        let inv_freq: &mut [f32] = if half <= MAX_STACK_ROPE_PAIRS {
            &mut inv_stack[..half]
        } else {
            inv_heap.resize(half, 0.0_f32);
            &mut inv_heap
        };
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            #[expect(
                clippy::cast_precision_loss,
                reason = "pair index fits comfortably in f32"
            )]
            let exponent = (2 * i) as f32 / head_dim_f32;
            *slot = (1.0_f32 / theta.powf(exponent)) / linear_factor;
        }
        for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
            apply_rope_with_inv_freq_and_layout(
                tok,
                head_dim,
                rotary_dim,
                RopeType::NeoX,
                start_pos + offset,
                inv_freq,
            )?;
        }
        return Ok(());
    }

    for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
        apply_rope_inplace_with_layout(
            tok,
            head_dim,
            rotary_dim,
            RopeType::NeoX,
            start_pos + offset,
            seq_len,
            theta,
            scaling.as_ref(),
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "PLE projection reuses caller-owned scratch buffers to avoid decode allocations"
)]
pub(crate) fn compute_projected_ple_inputs(
    cfg: &GemmaLayerConfig<'_>,
    token_ids: &[u32],
    hidden_batch: &[f32],
    proj_norm_w: Option<&[f32]>,
    prequant: &mut PreQuantizedInput,
    proj_buf: &mut Vec<f32>,
    row_tmp: &mut Vec<f32>,
    out_layer_major: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<bool, K3Error> {
    let Some(ple_dim) = cfg.ple_dim else {
        return Ok(false);
    };
    let Some(model_proj) = try_lookup_tensor_aliases(weights, PLE_MODEL_PROJ_ALIASES)? else {
        return Ok(false);
    };
    let Some(proj_norm) = proj_norm_w else {
        return Err(capability_err(
            cfg.architecture,
            "per_layer_model_proj.weight requires per_layer_proj_norm.weight",
        ));
    };
    let m = token_ids.len();
    let total_ple = ple_dim
        .checked_mul(cfg.num_layers)
        .ok_or_else(|| tensor_bounds_err(&model_proj, "PLE total width overflowed usize"))?;
    let model_proj =
        validate_2d_matvec_view(model_proj, cfg.architecture, cfg.hidden_dim, total_ple)?;
    let ple_embd = lookup_tensor_aliases(weights, PLE_EMBD_ALIASES)?;

    proj_buf.resize(m * total_ple, 0.0_f32);
    prequant.begin_batch(m, cfg.hidden_dim);
    matmul_prequant_any(proj_buf, &model_proj, hidden_batch, prequant, m)?;

    #[expect(clippy::cast_precision_loss, reason = "dims fit comfortably in f32")]
    let hidden_f32 = cfg.hidden_dim as f32;
    #[expect(
        clippy::cast_precision_loss,
        reason = "ple_dim fits comfortably in f32"
    )]
    let ple_f32 = ple_dim as f32;
    let proj_eps = cfg.rms_eps * hidden_f32;
    let inv_sqrt2 = 1.0_f32 / 2.0_f32.sqrt();
    let tok_embd_scale = ple_f32.sqrt() * inv_sqrt2;
    let kernel = BaselineKernel::new();

    for (t, &tid) in token_ids.iter().enumerate() {
        let lookup_row = usize::try_from(tid)
            .map_err(|_| tensor_bounds_err(&ple_embd, "token_id exceeds usize range"))?;
        let row_width = infer_ple_row_width(&ple_embd, ple_dim, cfg.num_layers - 1, lookup_row)?;
        row_tmp.resize(row_width, 0.0_f32);
        dequantize_token_row(&ple_embd, lookup_row, row_tmp)?;

        for l in 0..cfg.num_layers {
            let src_proj = &proj_buf
                [(t * cfg.num_layers + l) * ple_dim..(t * cfg.num_layers + l + 1) * ple_dim];
            let sum_sq = kernel.dot_product_f32(src_proj, src_proj);
            let denom = (sum_sq / ple_f32 + proj_eps).sqrt();
            let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
                1.0_f32 / denom
            } else {
                0.0_f32
            };
            let raw_slice = &row_tmp[l * ple_dim..(l + 1) * ple_dim];
            let dst = &mut out_layer_major[(l * m + t) * ple_dim..(l * m + t + 1) * ple_dim];
            for i in 0..ple_dim {
                let p = src_proj[i] * inv_rms * proj_norm[i] * inv_sqrt2;
                let e = raw_slice[i] * tok_embd_scale;
                dst[i] = p + e;
            }
        }
    }
    Ok(true)
}
