// Copyright: Fushi & Hayaki contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Unified RWKV-7 inference network supporting Big (`sm99`, D=128, FC=512, 16
//! sequential steps), Small (`sm56`, D=64, FC=128, 13 interleaved steps), and
//! Tiny (`sm130io`, D=64, FC=128, 6 interleaved steps) on one shared codebase.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use half::f16;
use rayon::prelude::*;

use crate::features::{
    write_u32, FeatureState, FeatureUndo, SnapshotReader, CARD_FEATURES, ID_PLACEHOLDER,
};
use crate::kernels::{
    decay_batch, decay_scalar, dot, matmul_nt, norm_vec, sigmoid, sigmoid_batch, silu_batch,
    tanh_batch, wkv_commit_head, wkv_query_head, wkv_query_head_batched, wkv_query_zero_state,
    EngineVariant,
};
use crate::slots::SlotStore;
use crate::weights::Weights;
use crate::{ModelKind, ReviewInput, RwkvStats, StatePrecision};

pub(crate) const HEADS: usize = 4;
pub(crate) const STREAMS: usize = 5;
pub(crate) const COMPACT_STREAMS: [usize; 2] = [0, 2];

const MAX_D: usize = 128;
const MAX_K: usize = MAX_D / HEADS; // 32
const MAX_FC: usize = 512;
const MAX_LORA_RANK: usize = 16;
const MAX_CHANNEL_HIDDEN: usize = 256;
const LAYER_NORM_EPS: f32 = 1e-5;
const GROUP_NORM_EPS: f32 = 6.4e-4;
const NORMALIZE_EPS: f32 = 1e-12;
const ZERO_FEATURE: usize = 22;
const SMALL_PROB_CLAMP: f32 = 1e-5;
const F16_MAX: f32 = 65504.0;
const CHUNK_REVIEWS: usize = 4096;
const SNAPSHOT_MAGIC: &[u8] = b"FRWKVUNI1\0";

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

pub(crate) fn stream_precision(stream: usize, precision: StatePrecision) -> StatePrecision {
    if COMPACT_STREAMS.contains(&stream) {
        precision
    } else {
        StatePrecision::F32
    }
}

pub(crate) fn precision_code(precision: StatePrecision) -> u8 {
    match precision {
        StatePrecision::F32 => 0,
        StatePrecision::Int8 => 8,
        StatePrecision::Int4 => 4,
    }
}

// ---------------------------------------------------------------------------
// Linear, Norm, TimeMixer, ChannelMixer, Net
// ---------------------------------------------------------------------------

struct Linear {
    output: usize,
    input: usize,
    /// PyTorch row-major `[output, input]`. Used directly with `CblasTrans`
    /// (50% less weight RAM than keeping a transposed duplicate).
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(
        w: &mut Weights,
        name: &str,
        output: usize,
        input: usize,
        bias: bool,
    ) -> io::Result<Self> {
        let weight = w.matrix(&format!("{name}.weight"), output, input)?;
        let bias_name = format!("{name}.bias");
        let bias = if bias || w.contains(&bias_name) {
            Some(w.take(&bias_name, output)?)
        } else {
            None
        };
        Ok(Self {
            output,
            input,
            weight,
            bias,
        })
    }

    fn load_rank(
        w: &mut Weights,
        name: &str,
        output: usize,
        input: usize,
        rows: bool,
    ) -> io::Result<Self> {
        let shape = w
            .shape(&format!("{name}.weight"))
            .ok_or_else(|| invalid(format!("missing weight: {name}.weight")))?
            .to_vec();
        let rank = if rows { shape.first() } else { shape.get(1) }
            .copied()
            .unwrap_or(0);
        if rank == 0 || rank > MAX_LORA_RANK || shape.len() != 2 {
            return Err(invalid(format!("weight {name} has shape {shape:?}")));
        }
        let (out_dim, in_dim) = if rows { (rank, input) } else { (output, rank) };
        Self::load(w, name, out_dim, in_dim, false)
    }

    #[inline(always)]
    fn apply_one(&self, x: &[f32], y: &mut [f32], variant: EngineVariant) {
        debug_assert_eq!(x.len(), self.input);
        debug_assert_eq!(y.len(), self.output);
        for o in 0..self.output {
            let v = dot(
                x,
                &self.weight[o * self.input..(o + 1) * self.input],
                variant,
            );
            y[o] = match &self.bias {
                Some(b) => v + b[o],
                None => v,
            };
        }
    }

    fn apply_rows(&self, xs: &[f32], ys: &mut [f32], rows: usize, variant: EngineVariant) {
        debug_assert_eq!(xs.len(), rows * self.input);
        debug_assert_eq!(ys.len(), rows * self.output);
        if rows == 1 {
            self.apply_one(xs, ys, variant);
            return;
        }
        matmul_nt(xs, &self.weight, rows, self.output, self.input, ys, variant);
        if let Some(bias) = &self.bias {
            for y in ys.chunks_exact_mut(self.output) {
                for (dst, &b) in y.iter_mut().zip(bias) {
                    *dst += b;
                }
            }
        }
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
    group: usize,
}

impl Norm {
    fn load(w: &mut Weights, name: &str, dim: usize, eps: f32, group: usize) -> io::Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{name}.weight"), dim)?,
            bias: w.take(&format!("{name}.bias"), dim)?,
            eps,
            group,
        })
    }

    #[inline(always)]
    fn apply(&self, x: &[f32], y: &mut [f32], variant: EngineVariant) {
        norm_vec(
            x,
            y,
            &self.weight,
            &self.bias,
            self.group,
            self.eps,
            variant,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Activation {
    None,
    Sigmoid,
    Tanh,
}

struct TimeMixer {
    norm: Norm,
    lerp: Vec<f32>,
    bonus: Vec<f32>,
    w_r: Linear,
    w_k: Linear,
    w_v: Linear,
    w_o: Linear,
    k_scale: Linear,
    v_scale: Linear,
    v_lora: Option<(Linear, Linear)>,
    a_lora: (Linear, Linear),
    d_lora: (Linear, Linear),
    g_lora: (Linear, Linear),
    group_norm: Norm,
}

impl TimeMixer {
    fn load(w: &mut Weights, p: &str, layer: usize, d: usize, k: usize) -> io::Result<Self> {
        let lora = |w: &mut Weights, a: &str, b: &str| -> io::Result<(Linear, Linear)> {
            let first = Linear::load_rank(w, &format!("{p}.{a}"), 0, d, true)?;
            let rank = first.output;
            let second = Linear::load(w, &format!("{p}.{b}"), d, rank, false)?;
            Ok((first, second))
        };
        Ok(Self {
            norm: Norm::load(w, &format!("{p}.layer_norm"), d, LAYER_NORM_EPS, d)?,
            lerp: w.take(&format!("{p}.rkvdag_lerp"), 8 * d)?,
            bonus: w.take(&format!("{p}.bonus"), d)?,
            w_r: Linear::load(w, &format!("{p}.W_r"), d, d, false)?,
            w_k: Linear::load(w, &format!("{p}.W_k"), d, d, false)?,
            w_v: Linear::load(w, &format!("{p}.W_v"), d, d, false)?,
            w_o: Linear::load(w, &format!("{p}.W_o"), d, d, false)?,
            k_scale: Linear::load(w, &format!("{p}.k_scale_linear"), HEADS, d, true)?,
            v_scale: Linear::load(w, &format!("{p}.v_scale_linear"), HEADS, d, true)?,
            v_lora: if layer == 0 {
                None
            } else {
                Some(lora(w, "v_lora_simple.A", "v_lora_simple.B_and_lamb")?)
            },
            a_lora: lora(w, "a_lora_simple.A", "a_lora_simple.B_and_lamb")?,
            d_lora: lora(w, "d_lora_mlp.A", "d_lora_mlp.B_and_lamb")?,
            g_lora: lora(w, "lora_A_g", "lora_B_g")?,
            group_norm: Norm::load(w, &format!("{p}.out_group_norm"), d, GROUP_NORM_EPS, k)?,
        })
    }
}

struct ChannelMixer {
    norm: Norm,
    lerp: Vec<f32>,
    w_k: Linear,
    w_v: Linear,
}

impl ChannelMixer {
    fn load(w: &mut Weights, p: &str, d: usize) -> io::Result<Option<Self>> {
        let shape = w
            .shape(&format!("{p}.W_k.weight"))
            .ok_or_else(|| invalid(format!("missing weight: {p}.W_k.weight")))?
            .to_vec();
        if shape == [1, 1] {
            return Ok(None);
        }
        let hidden = shape[0];
        if hidden > MAX_CHANNEL_HIDDEN {
            return Err(invalid(format!(
                "{p}.W_k is wider than {MAX_CHANNEL_HIDDEN}"
            )));
        }
        Ok(Some(Self {
            norm: Norm::load(w, &format!("{p}.layer_norm"), d, LAYER_NORM_EPS, d)?,
            lerp: w.take(&format!("{p}.lerp_k"), d)?,
            w_k: Linear::load(w, &format!("{p}.W_k"), hidden, d, false)?,
            w_v: Linear::load(w, &format!("{p}.W_v"), d, hidden, false)?,
        }))
    }
}

struct Layer {
    time: TimeMixer,
    channel: Option<ChannelMixer>,
}

pub(crate) struct Net {
    pub kind: ModelKind,
    pub d: usize,
    pub k: usize,
    pub fc: usize,
    pub zero_feature_22: bool,
    pub prob_clamp: f32,
    pub use_torch_lerp: bool,
    features_0: Linear,
    features_norm: Norm,
    features_3: Linear,
    streams: Vec<Vec<Layer>>,
    steps: Vec<(usize, usize)>,
    prehead: Norm,
    head_p0: Linear,
    p_linear: Linear,
}

impl Net {
    pub fn load(mut w: Weights) -> io::Result<Self> {
        let f3_shape = w
            .shape("features2card.3.weight")
            .ok_or_else(|| invalid("missing weight: features2card.3.weight"))?
            .to_vec();
        let (kind, d, fc, zero_feature_22, prob_clamp, use_torch_lerp, interleaved) =
            match f3_shape.as_slice() {
                [64, 128] => (
                    ModelKind::Small,
                    64,
                    128,
                    true,
                    SMALL_PROB_CLAMP,
                    true,
                    true,
                ),
                [128, 512] => (ModelKind::Large, 128, 512, false, 0.0, false, false),
                other => {
                    return Err(invalid(format!(
                        "unsupported RWKV model shape features2card.3.weight = {other:?}"
                    )));
                }
            };
        let k = d / HEADS;
        let w = &mut w;
        let mut streams = Vec::with_capacity(STREAMS);
        for stream in 0..STREAMS {
            let mut layers = Vec::new();
            while w.contains(&format!(
                "rwkv_modules.{stream}.blocks.{}.time_mixer.W_r.weight",
                layers.len()
            )) {
                let layer = layers.len();
                let p = format!("rwkv_modules.{stream}.blocks.{layer}");
                layers.push(Layer {
                    time: TimeMixer::load(w, &format!("{p}.time_mixer"), layer, d, k)?,
                    channel: ChannelMixer::load(w, &format!("{p}.channel_mixer"), d)?,
                });
            }
            if layers.is_empty() {
                return Err(invalid(format!("RWKV stream {stream} has no layers")));
            }
            streams.push(layers);
        }
        let steps: Vec<(usize, usize)> = if interleaved {
            let depth = streams.iter().map(Vec::len).max().unwrap_or(0);
            (0..depth)
                .flat_map(|layer| {
                    streams
                        .iter()
                        .enumerate()
                        .filter(move |(_, ls)| layer < ls.len())
                        .map(move |(stream, _)| (stream, layer))
                })
                .collect()
        } else {
            streams
                .iter()
                .enumerate()
                .flat_map(|(stream, ls)| (0..ls.len()).map(move |layer| (stream, layer)))
                .collect()
        };
        Ok(Self {
            kind,
            d,
            k,
            fc,
            zero_feature_22,
            prob_clamp,
            use_torch_lerp,
            features_0: Linear::load(w, "features2card.0", fc, CARD_FEATURES, true)?,
            features_norm: Norm::load(w, "features2card.2", fc, LAYER_NORM_EPS, fc)?,
            features_3: Linear::load(w, "features2card.3", d, fc, true)?,
            streams,
            steps,
            prehead: Norm::load(w, "prehead_norm", d, LAYER_NORM_EPS, d)?,
            head_p0: Linear::load(w, "head_p.0", fc, d, true)?,
            p_linear: Linear::load(w, "p_linear", 4, fc, true)?,
        })
    }

    pub fn layout(&self, stream: usize, precision: StatePrecision) -> Layout {
        let shift = shift_bytes(self.d, precision);
        let matrix = matrix_bytes(self.k, precision);
        let mut layers = Vec::with_capacity(self.streams[stream].len());
        let mut offset = 0;
        for layer in &self.streams[stream] {
            let entry = LayerLayout {
                shift: offset,
                matrix: offset + shift,
                channel: layer.channel.as_ref().map(|_| offset + shift + matrix),
            };
            offset += shift + matrix + if layer.channel.is_some() { shift } else { 0 };
            layers.push(entry);
        }
        Layout {
            d: self.d,
            k: self.k,
            precision,
            layers,
            slot_len: offset,
        }
    }

    #[inline(always)]
    fn lerp(&self, start: f32, end: f32, weight: f32) -> f32 {
        if self.use_torch_lerp && weight.abs() >= 0.5 {
            end - (end - start) * (1.0 - weight)
        } else {
            start + weight * (end - start)
        }
    }

    #[inline(always)]
    fn retrievability_from_logits(&self, logits: &[f32]) -> f32 {
        let max = logits[0].max(logits[1]).max(logits[2]).max(logits[3]);
        let e0 = (logits[0] - max).exp();
        let sum = e0 + (logits[1] - max).exp() + (logits[2] - max).exp() + (logits[3] - max).exp();
        let r = 1.0 - e0 / sum;
        if self.prob_clamp > 0.0 {
            r.clamp(self.prob_clamp, 1.0 - self.prob_clamp)
        } else {
            r
        }
    }
}

#[inline(always)]
fn normalize_scaled(x: &[f32], scale: f32, out: &mut [f32]) {
    let norm = x
        .iter()
        .map(|&v| v * v)
        .sum::<f32>()
        .sqrt()
        .max(NORMALIZE_EPS);
    let factor = scale / norm;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * factor;
    }
}

// ---------------------------------------------------------------------------
// State layout and codecs (unified across D=64/K=16 and D=128/K=32)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct Layout {
    pub d: usize,
    pub k: usize,
    pub precision: StatePrecision,
    layers: Vec<LayerLayout>,
    pub slot_len: usize,
}

#[derive(Clone, Copy)]
struct LayerLayout {
    shift: usize,
    matrix: usize,
    channel: Option<usize>,
}

fn shift_bytes(d: usize, precision: StatePrecision) -> usize {
    match precision {
        StatePrecision::F32 => d * 4,
        _ => d * 2,
    }
}

fn row_bytes(k: usize, precision: StatePrecision) -> usize {
    match precision {
        StatePrecision::F32 => k * 4,
        StatePrecision::Int8 => 4 + k,
        StatePrecision::Int4 => 4 + k / 2,
    }
}

fn matrix_bytes(k: usize, precision: StatePrecision) -> usize {
    HEADS * k * row_bytes(k, precision)
}

#[inline(always)]
fn quant_limit(precision: StatePrecision) -> f32 {
    match precision {
        StatePrecision::Int8 => 127.0,
        StatePrecision::Int4 => 7.0,
        StatePrecision::F32 => unreachable!(),
    }
}

#[inline(always)]
fn clamp_f16(v: f32) -> f16 {
    let clamped = if v.is_finite() {
        v.clamp(-F16_MAX, F16_MAX)
    } else {
        0.0
    };
    f16::from_f32(clamped)
}

impl Layout {
    #[inline]
    fn read_shift(&self, bytes: &[u8], at: usize, out: &mut [f32]) {
        let raw = &bytes[at..at + shift_bytes(self.d, self.precision)];
        match self.precision {
            StatePrecision::F32 => {
                for (o, b) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            _ => {
                for (o, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                }
            }
        }
    }

    #[inline]
    fn write_shift(&self, values: &[f32], bytes: &mut [u8], at: usize) {
        let raw = &mut bytes[at..at + shift_bytes(self.d, self.precision)];
        match self.precision {
            StatePrecision::F32 => {
                for (&v, b) in values.iter().zip(raw.chunks_exact_mut(4)) {
                    b.copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                for (&v, b) in values.iter().zip(raw.chunks_exact_mut(2)) {
                    b.copy_from_slice(&clamp_f16(v).to_bits().to_le_bytes());
                }
            }
        }
    }

    #[inline]
    fn round_shift_into(&self, values: &[f32], out: &mut [f32]) {
        match self.precision {
            StatePrecision::F32 => out.copy_from_slice(values),
            _ => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = clamp_f16(v).to_f32();
                }
            }
        }
    }

    #[inline]
    fn head_bytes(&self) -> usize {
        self.k * row_bytes(self.k, self.precision)
    }

    fn read_rows(&self, bytes: &[u8], out: &mut [f32]) {
        let k = self.k;
        let rb = row_bytes(k, self.precision);
        for (values, encoded) in out.chunks_exact_mut(k).zip(bytes.chunks_exact(rb)) {
            match self.precision {
                StatePrecision::F32 => {
                    for (o, b) in values.iter_mut().zip(encoded.chunks_exact(4)) {
                        *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
                StatePrecision::Int8 => {
                    let scale = f32::from_le_bytes(encoded[..4].try_into().unwrap());
                    for (o, &code) in values.iter_mut().zip(&encoded[4..]) {
                        *o = code as i8 as f32 * scale;
                    }
                }
                StatePrecision::Int4 => {
                    let scale = f32::from_le_bytes(encoded[..4].try_into().unwrap());
                    for (pair, &byte) in values.chunks_exact_mut(2).zip(&encoded[4..]) {
                        let lo = (((byte & 15) as i8) << 4) >> 4;
                        let hi = (byte as i8) >> 4;
                        pair[0] = lo as f32 * scale;
                        pair[1] = hi as f32 * scale;
                    }
                }
            }
        }
    }

    fn write_rows(&self, values: &mut [f32], bytes: &mut [u8]) {
        let k = self.k;
        let rb = row_bytes(k, self.precision);
        for (row, encoded) in values.chunks_exact_mut(k).zip(bytes.chunks_exact_mut(rb)) {
            if self.precision == StatePrecision::F32 {
                for (&v, b) in row.iter().zip(encoded.chunks_exact_mut(4)) {
                    b.copy_from_slice(&v.to_le_bytes());
                }
                continue;
            }
            let limit = quant_limit(self.precision);
            let maximum = row.iter().fold(
                0.0f32,
                |m, &v| {
                    if v.is_finite() {
                        m.max(v.abs())
                    } else {
                        m
                    }
                },
            );
            let step = if maximum == 0.0 || !maximum.is_finite() {
                1.0
            } else {
                (maximum / limit).max(f32::from_bits(1))
            };
            let mut codes = [0i8; MAX_K];
            for (code, &v) in codes[..k].iter_mut().zip(row.iter()) {
                let q = if v.is_finite() { v / step } else { 0.0 };
                *code = q.round_ties_even().clamp(-limit, limit) as i8;
            }
            let (dot_val, norm) =
                codes[..k]
                    .iter()
                    .zip(row.iter())
                    .fold((0.0f32, 0.0f32), |(d, n), (&c, &v)| {
                        let cf = c as f32;
                        let vf = if v.is_finite() { v } else { 0.0 };
                        (d + cf * vf, n + cf * cf)
                    });
            let scale = if norm == 0.0 || !dot_val.is_finite() {
                1.0
            } else {
                (dot_val / norm).max(f32::from_bits(1))
            };
            encoded[..4].copy_from_slice(&scale.to_le_bytes());
            for (&code, v) in codes[..k].iter().zip(row.iter_mut()) {
                *v = code as f32 * scale;
            }
            if self.precision == StatePrecision::Int8 {
                for (b, &code) in encoded[4..].iter_mut().zip(&codes[..k]) {
                    *b = code as u8;
                }
            } else {
                for (i, b) in encoded[4..].iter_mut().enumerate() {
                    *b = (codes[2 * i] as u8 & 15) | ((codes[2 * i + 1] as u8 & 15) << 4);
                }
            }
        }
    }

    pub fn validate(&self, bytes: &[u8]) -> io::Result<()> {
        let damaged = || invalid("damaged RWKV state");
        if bytes.len() != self.slot_len {
            return Err(damaged());
        }
        let rb = row_bytes(self.k, self.precision);
        let mut shift = [0.0f32; MAX_D];
        let mut matrix = vec![0.0f32; HEADS * self.k * self.k];
        for layer in &self.layers {
            for at in std::iter::once(layer.shift).chain(layer.channel) {
                self.read_shift(bytes, at, &mut shift[..self.d]);
                if shift[..self.d].iter().any(|v| !v.is_finite()) {
                    return Err(damaged());
                }
            }
            let enc = &bytes[layer.matrix..layer.matrix + matrix_bytes(self.k, self.precision)];
            if self.precision != StatePrecision::F32 {
                for row in enc.chunks_exact(rb) {
                    let scale = f32::from_le_bytes(row[..4].try_into().unwrap());
                    let bad_code = match self.precision {
                        StatePrecision::Int8 => row[4..].contains(&128),
                        _ => row[4..].iter().any(|b| b & 15 == 8 || b >> 4 == 8),
                    };
                    if !scale.is_finite() || scale <= 0.0 || bad_code {
                        return Err(damaged());
                    }
                }
            }
            self.read_rows(enc, &mut matrix);
            if matrix.iter().any(|v| !v.is_finite()) {
                return Err(damaged());
            }
        }
        Ok(())
    }

    pub fn matrix_peaks(&self, bytes: &[u8]) -> Vec<f32> {
        let mut matrix = vec![0.0f32; HEADS * self.k * self.k];
        self.layers
            .iter()
            .map(|layer| {
                self.read_rows(&bytes[layer.matrix..], &mut matrix);
                matrix.iter().fold(0.0f32, |m, v| m.max(v.abs()))
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Batched execution buffers & zero-copy StreamPlan
// ---------------------------------------------------------------------------

/// Reusable flat batch workspace persisted on `UnifiedInference` so repeated
/// `query` / `replay` chunks avoid multi-megabyte OS page-fault zeroing.
#[derive(Default)]
struct BatchWorkspace {
    wide: Vec<f32>,
    wide2: Vec<f32>,
    x: Vec<f32>,
    xl: Vec<f32>,
    xs: Vec<f32>,
    mixed: Vec<f32>,
    tmp: Vec<f32>,
    tmp2: Vec<f32>,
    lora_buf: Vec<f32>,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,
    v0: [Vec<f32>; STREAMS],
    prep_r: Vec<f32>,
    prep_kk: Vec<f32>,
    prep_vv: Vec<f32>,
    prep_w: Vec<f32>,
    prep_a: Vec<f32>,
    prep_g: Vec<f32>,
    wkv_heads: [Vec<f32>; HEADS],
}

impl BatchWorkspace {
    fn resize(&mut self, n: usize, d: usize, k: usize, fc: usize) {
        let len = n * d;
        let wide_dim = fc.max(MAX_CHANNEL_HIDDEN);
        self.wide.resize(n * wide_dim, 0.0);
        self.wide2.resize(n * fc, 0.0);
        self.x.resize(len, 0.0);
        self.xl.resize(len, 0.0);
        self.xs.resize(len, 0.0);
        self.mixed.resize(len, 0.0);
        self.tmp.resize(len, 0.0);
        self.tmp2.resize(len, 0.0);
        self.lora_buf.resize(n * MAX_LORA_RANK, 0.0);
        self.k_scale.resize(n * HEADS, 0.0);
        self.v_scale.resize(n * HEADS, 0.0);
        for v in &mut self.v0 {
            v.resize(len, 0.0);
        }
        self.prep_r.resize(len, 0.0);
        self.prep_kk.resize(len, 0.0);
        self.prep_vv.resize(len, 0.0);
        self.prep_w.resize(len, 0.0);
        self.prep_a.resize(len, 0.0);
        self.prep_g.resize(len, 0.0);
        for h in &mut self.wkv_heads {
            h.resize(n * k, 0.0);
        }
    }
}

struct PreparedRef<'a> {
    r: &'a [f32],
    kk: &'a [f32],
    vv: &'a [f32],
    w: &'a [f32],
    a: &'a [f32],
}

const NONE: u32 = u32::MAX;

struct StreamPlan {
    keys: Vec<i64>,
    order: Vec<u32>,
    ranges: Vec<usize>,
    position: Vec<u32>,
    entity_of_row: Vec<u32>,
    prev_commit: Vec<u32>,
    stored: Vec<bool>,
    last_commit: Vec<u32>,
    /// Empty when `!has_commits` (zero-copy read-only query mode!).
    state: Vec<u8>,
    has_commits: bool,
}

impl StreamPlan {
    fn build(
        stream: usize,
        keys_in: &[[i64; STREAMS]],
        commit: &[bool],
        store: &SlotStore,
        has_commits: bool,
    ) -> Self {
        let n = keys_in.len();
        let mut entity_by_key: HashMap<i64, u32> = HashMap::with_capacity(n.min(256));
        let mut keys = Vec::new();
        let mut entity_of_row = Vec::with_capacity(n);
        let mut counts = Vec::new();
        for row_keys in keys_in {
            let key = row_keys[stream];
            let entity = *entity_by_key.entry(key).or_insert_with(|| {
                keys.push(key);
                counts.push(0usize);
                (keys.len() - 1) as u32
            });
            counts[entity as usize] += 1;
            entity_of_row.push(entity);
        }
        let mut ranges = Vec::with_capacity(keys.len() + 1);
        ranges.push(0);
        for &c in &counts {
            ranges.push(ranges.last().unwrap() + c);
        }
        let mut fill = ranges[..keys.len()].to_vec();
        let mut order = vec![0u32; n];
        let mut position = vec![0u32; n];
        let mut prev_commit = vec![NONE; n];
        let mut last_commit = vec![NONE; keys.len()];
        for (row, &entity) in entity_of_row.iter().enumerate() {
            let e = entity as usize;
            let pos = fill[e];
            order[pos] = row as u32;
            position[row] = pos as u32;
            fill[e] = pos + 1;
            prev_commit[row] = last_commit[e];
            if commit[row] {
                last_commit[e] = row as u32;
            }
        }
        let mut stored = vec![false; keys.len()];
        let state = if has_commits {
            let slot_len = store.slot_len();
            let mut buf = vec![0u8; keys.len() * slot_len];
            for (e, &key) in keys.iter().enumerate() {
                if let Some(bytes) = store.get(key) {
                    buf[e * slot_len..(e + 1) * slot_len].copy_from_slice(bytes);
                    stored[e] = true;
                }
            }
            buf
        } else {
            for (e, &key) in keys.iter().enumerate() {
                stored[e] = store.get(key).is_some();
            }
            Vec::new()
        };
        Self {
            keys,
            order,
            ranges,
            position,
            entity_of_row,
            prev_commit,
            stored,
            last_commit,
            state,
            has_commits,
        }
    }

    fn fill_shifts(
        &self,
        layout: &Layout,
        at: usize,
        xl: &[f32],
        xs: &mut [f32],
        store: &SlotStore,
        use_par: bool,
    ) {
        let d = layout.d;
        let slot_len = layout.slot_len;
        let work = |(row, dst): (usize, &mut [f32])| {
            let prev = self.prev_commit[row];
            if prev != NONE {
                let p = prev as usize;
                layout.round_shift_into(&xl[p * d..(p + 1) * d], dst);
            } else {
                let e = self.entity_of_row[row] as usize;
                if self.stored[e] {
                    let slot = if self.has_commits {
                        &self.state[e * slot_len..(e + 1) * slot_len]
                    } else {
                        store.get(self.keys[e]).unwrap()
                    };
                    layout.read_shift(slot, at, dst);
                } else {
                    dst.copy_from_slice(&xl[row * d..(row + 1) * d]);
                }
            }
        };
        if use_par {
            xs.par_chunks_exact_mut(d).enumerate().for_each(work);
        } else {
            xs.chunks_exact_mut(d).enumerate().for_each(work);
        }
    }

    fn store_shift(&mut self, layout: &Layout, at: usize, xl: &[f32]) {
        if !self.has_commits {
            return;
        }
        let d = layout.d;
        let slot_len = layout.slot_len;
        for (slot, &row) in self.state.chunks_exact_mut(slot_len).zip(&self.last_commit) {
            if row != NONE {
                let r = row as usize;
                layout.write_shift(&xl[r * d..(r + 1) * d], slot, at);
            }
        }
    }
}

fn lora_rows(
    first: &Linear,
    second: &Linear,
    xs: &[f32],
    out: &mut [f32],
    rows: usize,
    between: Activation,
    hidden: &mut [f32],
    variant: EngineVariant,
) {
    let hidden = &mut hidden[..rows * first.output];
    first.apply_rows(xs, hidden, rows, variant);
    match between {
        Activation::None => {}
        Activation::Sigmoid => sigmoid_batch(hidden, variant),
        Activation::Tanh => tanh_batch(hidden, variant),
    }
    second.apply_rows(hidden, out, rows, variant);
}

fn scan_commit(
    plan: &mut StreamPlan,
    layout: &Layout,
    at: LayerLayout,
    prep: &PreparedRef<'_>,
    commit: &[bool],
    wkv_heads: &mut [Vec<f32>],
    variant: EngineVariant,
    use_par: bool,
) {
    let d = layout.d;
    let k = layout.k;
    let entities = plan.keys.len();
    let head_bytes = layout.head_bytes();
    let order = &plan.order;
    let ranges = &plan.ranges;
    let stored = &plan.stored;

    // COMMIT PATH (replay / mixed commit+query)
    let slot_len = layout.slot_len;
    let mut matrices: Vec<&mut [u8]> = Vec::with_capacity(entities * HEADS);
    for slot in plan.state.chunks_exact_mut(slot_len) {
        let matrix = &mut slot[at.matrix..at.matrix + HEADS * head_bytes];
        matrices.extend(matrix.chunks_exact_mut(head_bytes));
    }
    let mut head_slices: Vec<Vec<&mut [f32]>> = Vec::with_capacity(HEADS);
    for wkv_h in wkv_heads.iter_mut() {
        let mut per_e = Vec::with_capacity(entities);
        let mut rest = wkv_h.as_mut_slice();
        for e in 0..entities {
            let count = ranges[e + 1] - ranges[e];
            let (slice, tail) = rest.split_at_mut(count * k);
            per_e.push(slice);
            rest = tail;
        }
        head_slices.push(per_e);
    }
    let mut head_iters: Vec<_> = head_slices.into_iter().map(Vec::into_iter).collect();
    let mut tasks: Vec<(usize, usize, &mut [u8], &mut [f32])> =
        Vec::with_capacity(entities * HEADS);
    for (idx, matrix) in matrices.into_iter().enumerate() {
        let (e, h) = (idx / HEADS, idx % HEADS);
        tasks.push((e, h, matrix, head_iters[h].next().unwrap()));
    }
    let is_f32 = layout.precision == StatePrecision::F32;
    let run_commit = |(e, h, matrix, outputs): (usize, usize, &mut [u8], &mut [f32])| {
        let mut s = [0.0f32; MAX_K * MAX_K];
        let s_slice = &mut s[..k * k];
        if stored[e] {
            layout.read_rows(matrix, s_slice);
        }
        let row_indices = &order[ranges[e]..ranges[e + 1]];
        let h_off = h * k;
        let mut dirty_f32 = false;
        for (t, &row_u32) in row_indices.iter().enumerate() {
            let row = row_u32 as usize;
            let base = row * d + h_off;
            let out = &mut outputs[t * k..(t + 1) * k];
            if commit[row] {
                wkv_commit_head(
                    s_slice,
                    &prep.r[base..base + k],
                    &prep.kk[base..base + k],
                    &prep.vv[base..base + k],
                    &prep.w[base..base + k],
                    &prep.a[base..base + k],
                    out,
                    k,
                    variant,
                );
                if is_f32 {
                    dirty_f32 = true;
                } else {
                    // Quantized streams must round S immediately so the next row sees rounded S.
                    layout.write_rows(s_slice, matrix);
                }
            } else {
                wkv_query_head(
                    s_slice,
                    &prep.r[base..base + k],
                    &prep.kk[base..base + k],
                    &prep.vv[base..base + k],
                    &prep.w[base..base + k],
                    &prep.a[base..base + k],
                    out,
                    k,
                    variant,
                );
            }
        }
        if dirty_f32 {
            layout.write_rows(s_slice, matrix);
        }
    };
    if use_par && tasks.len() >= 4 {
        tasks.into_par_iter().for_each(run_commit);
    } else {
        tasks.into_iter().for_each(run_commit);
    }
}

/// Unified whole-batch forward pass using persistent `BatchWorkspace` (zero
/// page-fault churn on warm calls). Calls `cblas_sgemm` OUTSIDE Rayon on
/// Variant B/C so Apple Accelerate owns AMX cleanly with zero GCD contention.
fn run_batch(
    net: &Net,
    layouts: &[Layout; STREAMS],
    stores: &mut [SlotStore; STREAMS],
    ws: &mut BatchWorkspace,
    features: &[f32],
    keys: &[[i64; STREAMS]],
    commit: &[bool],
    want_heads: bool,
    variant: EngineVariant,
) -> Vec<f32> {
    let n = keys.len();
    if n == 0 {
        return Vec::new();
    }
    let d = net.d;
    let k = net.k;
    let fc = net.fc;
    let len = n * d;
    let use_par = n >= 256;

    // 1. Reuse persistent flat workspace buffers (zero OS zero-fill page faults!)
    ws.resize(n, d, k, fc);
    let BatchWorkspace {
        wide,
        wide2,
        x,
        xl,
        xs,
        mixed,
        tmp,
        tmp2,
        lora_buf,
        k_scale,
        v_scale,
        v0,
        prep_r,
        prep_kk,
        prep_vv,
        prep_w,
        prep_a,
        prep_g,
        wkv_heads,
    } = ws;

    // 2. Feature MLP
    let feat_input: std::borrow::Cow<'_, [f32]> = if net.zero_feature_22 {
        let mut f = features.to_vec();
        for r in 0..n {
            f[r * CARD_FEATURES + ZERO_FEATURE] = 0.0;
        }
        std::borrow::Cow::Owned(f)
    } else {
        std::borrow::Cow::Borrowed(features)
    };
    net.features_0
        .apply_rows(&feat_input, &mut wide[..n * fc], n, variant);
    silu_batch(&mut wide[..n * fc], variant);
    if use_par {
        wide2[..n * fc]
            .par_chunks_exact_mut(fc)
            .zip(wide[..n * fc].par_chunks_exact(fc))
            .for_each(|(dst, src)| net.features_norm.apply(src, dst, variant));
    } else {
        for (dst, src) in wide2[..n * fc]
            .chunks_exact_mut(fc)
            .zip(wide[..n * fc].chunks_exact(fc))
        {
            net.features_norm.apply(src, dst, variant);
        }
    }
    net.features_3.apply_rows(&wide2[..n * fc], x, n, variant);
    silu_batch(x, variant);

    // 3. Stream plans (zero-copy when !has_commits)
    let has_commits = commit.iter().any(|&c| c);
    let mut plans: Vec<StreamPlan> = (0..STREAMS)
        .map(|s| StreamPlan::build(s, keys, commit, &stores[s], has_commits))
        .collect();

    let fill_lerp = |dst: &mut [f32], xl: &[f32], xs: &[f32], lw: &[f32]| {
        if use_par {
            dst.par_chunks_exact_mut(d)
                .zip(xl.par_chunks_exact(d).zip(xs.par_chunks_exact(d)))
                .for_each(|(m, (a, b))| {
                    for c in 0..d {
                        m[c] = net.lerp(a[c], b[c], lw[c]);
                    }
                });
        } else {
            for (m, (a, b)) in dst
                .chunks_exact_mut(d)
                .zip(xl.chunks_exact(d).zip(xs.chunks_exact(d)))
            {
                for c in 0..d {
                    m[c] = net.lerp(a[c], b[c], lw[c]);
                }
            }
        }
    };

    // 4. All RWKV steps
    for &(stream, layer_id) in &net.steps {
        let layer = &net.streams[stream][layer_id];
        let tm = &layer.time;
        let layout = &layouts[stream];
        let at = layout.layers[layer_id];
        let plan = &mut plans[stream];

        if use_par {
            xl.par_chunks_exact_mut(d)
                .zip(x.par_chunks_exact(d))
                .for_each(|(dst, src)| tm.norm.apply(src, dst, variant));
        } else {
            for (dst, src) in xl.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                tm.norm.apply(src, dst, variant);
            }
        }
        plan.fill_shifts(layout, at.shift, xl, xs, &stores[stream], use_par);

        fill_lerp(mixed, xl, xs, &tm.lerp[0..d]);
        tm.w_r.apply_rows(mixed, prep_r, n, variant);

        fill_lerp(mixed, xl, xs, &tm.lerp[d..2 * d]);
        tm.w_k.apply_rows(mixed, tmp, n, variant);

        fill_lerp(mixed, xl, xs, &tm.lerp[6 * d..7 * d]);
        tm.k_scale.apply_rows(mixed, k_scale, n, variant);
        sigmoid_batch(k_scale, variant);

        fill_lerp(mixed, xl, xs, &tm.lerp[7 * d..8 * d]);
        tm.v_scale.apply_rows(mixed, v_scale, n, variant);
        sigmoid_batch(v_scale, variant);

        fill_lerp(mixed, xl, xs, &tm.lerp[2 * d..3 * d]);
        tm.w_v.apply_rows(mixed, tmp2, n, variant);
        match &tm.v_lora {
            None => v0[stream].copy_from_slice(tmp2),
            Some((first, second)) => {
                lora_rows(
                    first,
                    second,
                    mixed,
                    prep_w,
                    n,
                    Activation::None,
                    lora_buf,
                    variant,
                );
                sigmoid_batch(prep_w, variant);
                let v0s = &v0[stream];
                for i in 0..len {
                    tmp2[i] = net.lerp(tmp2[i], v0s[i], prep_w[i]);
                }
            }
        }

        if use_par {
            prep_kk
                .par_chunks_exact_mut(d)
                .zip(prep_vv.par_chunks_exact_mut(d))
                .enumerate()
                .for_each(|(row, (kk_row, vv_row))| {
                    let base = row * d;
                    for h in 0..HEADS {
                        let sl = h * k..(h + 1) * k;
                        normalize_scaled(
                            &tmp[base + h * k..base + (h + 1) * k],
                            k_scale[row * HEADS + h],
                            &mut kk_row[sl.clone()],
                        );
                        normalize_scaled(
                            &tmp2[base + h * k..base + (h + 1) * k],
                            v_scale[row * HEADS + h],
                            &mut vv_row[sl],
                        );
                    }
                });
        } else {
            for row in 0..n {
                let base = row * d;
                for h in 0..HEADS {
                    let sl = base + h * k..base + (h + 1) * k;
                    normalize_scaled(
                        &tmp[sl.clone()],
                        k_scale[row * HEADS + h],
                        &mut prep_kk[sl.clone()],
                    );
                    normalize_scaled(
                        &tmp2[sl.clone()],
                        v_scale[row * HEADS + h],
                        &mut prep_vv[sl],
                    );
                }
            }
        }

        fill_lerp(mixed, xl, xs, &tm.lerp[4 * d..5 * d]);
        lora_rows(
            &tm.a_lora.0,
            &tm.a_lora.1,
            mixed,
            prep_a,
            n,
            Activation::None,
            lora_buf,
            variant,
        );
        sigmoid_batch(prep_a, variant);

        fill_lerp(mixed, xl, xs, &tm.lerp[5 * d..6 * d]);
        lora_rows(
            &tm.g_lora.0,
            &tm.g_lora.1,
            mixed,
            prep_g,
            n,
            Activation::Sigmoid,
            lora_buf,
            variant,
        );

        fill_lerp(mixed, xl, xs, &tm.lerp[3 * d..4 * d]);
        lora_rows(
            &tm.d_lora.0,
            &tm.d_lora.1,
            mixed,
            prep_w,
            n,
            Activation::Tanh,
            lora_buf,
            variant,
        );
        decay_batch(prep_w, variant);

        let prep = PreparedRef {
            r: prep_r,
            kk: prep_kk,
            vv: prep_vv,
            w: prep_w,
            a: prep_a,
        };
        scan_stream_whole(
            plan,
            layout,
            at,
            &stores[stream],
            &prep,
            commit,
            wkv_heads,
            variant,
            use_par,
        );
        plan.store_shift(layout, at.shift, xl);

        let position = &plan.position;
        let finish_row = |(row, out): (usize, &mut [f32])| {
            let pos = position[row] as usize;
            let mut g_in = [0.0f32; MAX_D];
            for h in 0..HEADS {
                g_in[h * k..(h + 1) * k].copy_from_slice(&wkv_heads[h][pos * k..(pos + 1) * k]);
            }
            tm.group_norm.apply(&g_in[..d], out, variant);
            let off = row * d;
            for h in 0..HEADS {
                let hb = h * k;
                let mut bonus = 0.0f32;
                for j in hb..hb + k {
                    bonus += prep_r[off + j] * tm.bonus[j] * prep_kk[off + j] * prep_a[off + j];
                }
                for i in hb..hb + k {
                    out[i] = prep_g[off + i] * (out[i] + bonus * prep_vv[off + i]);
                }
            }
        };
        if use_par {
            tmp.par_chunks_exact_mut(d).enumerate().for_each(finish_row);
        } else {
            tmp.chunks_exact_mut(d).enumerate().for_each(finish_row);
        }
        tm.w_o.apply_rows(tmp, tmp2, n, variant);
        for i in 0..len {
            x[i] += tmp2[i];
        }

        if let (Some(ch), Some(ch_at)) = (&layer.channel, at.channel) {
            if use_par {
                xl.par_chunks_exact_mut(d)
                    .zip(x.par_chunks_exact(d))
                    .for_each(|(dst, src)| ch.norm.apply(src, dst, variant));
            } else {
                for (dst, src) in xl.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                    ch.norm.apply(src, dst, variant);
                }
            }
            plan.fill_shifts(layout, ch_at, xl, xs, &stores[stream], use_par);
            fill_lerp(mixed, xl, xs, &ch.lerp);
            let ch_hidden = ch.w_k.output;
            let kw = &mut wide[..n * ch_hidden];
            ch.w_k.apply_rows(mixed, kw, n, variant);
            for v in kw.iter_mut() {
                let r = v.max(0.0);
                *v = r * r;
            }
            ch.w_v.apply_rows(kw, tmp2, n, variant);
            for i in 0..len {
                x[i] += tmp2[i];
            }
            plan.store_shift(layout, ch_at, xl);
        }
    }

    // 5. Persist committed states back to SlotStores
    if has_commits {
        for (stream, plan) in plans.into_iter().enumerate() {
            let slot_len = layouts[stream].slot_len;
            let store = &mut stores[stream];
            for (e, &key) in plan.keys.iter().enumerate() {
                if plan.last_commit[e] != NONE {
                    store
                        .get_or_insert(key)
                        .copy_from_slice(&plan.state[e * slot_len..(e + 1) * slot_len]);
                }
            }
        }
    }

    // 6. Batched immediate head
    if !want_heads {
        return Vec::new();
    }
    if use_par {
        tmp.par_chunks_exact_mut(d)
            .zip(x.par_chunks_exact(d))
            .for_each(|(dst, src)| net.prehead.apply(src, dst, variant));
    } else {
        for (dst, src) in tmp.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
            net.prehead.apply(src, dst, variant);
        }
    }
    let h_slice = &mut wide[..n * fc];
    net.head_p0.apply_rows(tmp, h_slice, n, variant);
    for v in h_slice.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    net.p_linear.apply_rows(h_slice, k_scale, n, variant);
    let mut probs = vec![0.0f32; n];
    for r in 0..n {
        probs[r] = net.retrievability_from_logits(&k_scale[r * 4..(r + 1) * 4]);
    }
    probs
}

/// WKV scan separating large shared-entity GEMM tasks (run sequentially on AMX
/// outside Rayon so GCD never fights Rayon) from small per-entity tasks (run in
/// parallel across Rayon workers with pure NEON/scalar math).
fn scan_stream_whole(
    plan: &mut StreamPlan,
    layout: &Layout,
    at: LayerLayout,
    store: &SlotStore,
    prep: &PreparedRef<'_>,
    commit: &[bool],
    wkv_heads: &mut [Vec<f32>],
    variant: EngineVariant,
    use_par: bool,
) {
    if plan.has_commits {
        scan_commit(plan, layout, at, prep, commit, wkv_heads, variant, use_par);
        return;
    }
    let d = layout.d;
    let k = layout.k;
    let entities = plan.keys.len();
    let head_bytes = layout.head_bytes();
    let order = &plan.order;
    let ranges = &plan.ranges;
    let stored = &plan.stored;
    let keys = &plan.keys;

    let mut small_tasks: Vec<(usize, usize, &mut [f32])> = Vec::new();
    let mut large_tasks: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (h, wkv_h) in wkv_heads.iter_mut().enumerate() {
        let mut rest = wkv_h.as_mut_slice();
        for e in 0..entities {
            let count = ranges[e + 1] - ranges[e];
            let (slice, tail) = rest.split_at_mut(count * k);
            if stored[e] && count >= 32 {
                large_tasks.push((e, h, slice));
            } else {
                small_tasks.push((e, h, slice));
            }
            rest = tail;
        }
    }

    // Large shared-entity queries (User/Preset/Deck): single AMX GEMM outside Rayon!
    for (e, h, outputs) in large_tasks {
        let row_indices = &order[ranges[e]..ranges[e + 1]];
        let m = row_indices.len();
        let h_off = h * k;
        let slot = store.get(keys[e]).unwrap();
        let matrix = &slot[at.matrix + h * head_bytes..at.matrix + (h + 1) * head_bytes];
        let mut s = [0.0f32; MAX_K * MAX_K];
        layout.read_rows(matrix, &mut s[..k * k]);
        let mut u_buf = vec![0.0f32; m * k];
        let mut betas = vec![0.0f32; m];
        let mut vv_rows: Vec<&[f32]> = Vec::with_capacity(m);
        for (t, &row_u32) in row_indices.iter().enumerate() {
            let base = row_u32 as usize * d + h_off;
            let r = &prep.r[base..base + k];
            let kk = &prep.kk[base..base + k];
            let vv = &prep.vv[base..base + k];
            let w = &prep.w[base..base + k];
            let a = &prep.a[base..base + k];
            let mut beta = 0.0f32;
            for j in 0..k {
                beta += kk[j] * a[j] * r[j];
            }
            betas[t] = beta;
            let u = &mut u_buf[t * k..(t + 1) * k];
            for j in 0..k {
                u[j] = w[j] * r[j] - beta * kk[j];
            }
            vv_rows.push(vv);
        }
        wkv_query_head_batched(
            &s[..k * k],
            &u_buf,
            &betas,
            &vv_rows,
            outputs,
            m,
            k,
            variant,
        );
    }

    // Small per-card/note queries: pure NEON/scalar parallelized across Rayon (ZERO AMX/GCD!)
    let run_small = |(e, h, outputs): (usize, usize, &mut [f32])| {
        let row_indices = &order[ranges[e]..ranges[e + 1]];
        let h_off = h * k;
        if !stored[e] {
            for (t, &row_u32) in row_indices.iter().enumerate() {
                let base = row_u32 as usize * d + h_off;
                wkv_query_zero_state(
                    &prep.r[base..base + k],
                    &prep.kk[base..base + k],
                    &prep.vv[base..base + k],
                    &prep.a[base..base + k],
                    &mut outputs[t * k..(t + 1) * k],
                );
            }
            return;
        }
        let slot = store.get(keys[e]).unwrap();
        let matrix = &slot[at.matrix + h * head_bytes..at.matrix + (h + 1) * head_bytes];
        let mut s = [0.0f32; MAX_K * MAX_K];
        layout.read_rows(matrix, &mut s[..k * k]);
        for (t, &row_u32) in row_indices.iter().enumerate() {
            let base = row_u32 as usize * d + h_off;
            wkv_query_head(
                &s[..k * k],
                &prep.r[base..base + k],
                &prep.kk[base..base + k],
                &prep.vv[base..base + k],
                &prep.w[base..base + k],
                &prep.a[base..base + k],
                &mut outputs[t * k..(t + 1) * k],
                k,
                variant,
            );
        }
    };
    if use_par && small_tasks.len() >= 16 {
        small_tasks.into_par_iter().for_each(run_small);
    } else {
        small_tasks.into_iter().for_each(run_small);
    }
}

/// Zero-allocation single-row commit fast path (Variant C): bypasses
/// `StreamPlan`, `HashMap`, `Vec` allocations, and Rayon barriers completely!
fn step_one_commit(
    net: &Net,
    layouts: &[Layout; STREAMS],
    stores: &mut [SlotStore; STREAMS],
    features: &[f32; CARD_FEATURES],
    keys: [i64; STREAMS],
    variant: EngineVariant,
) {
    let d = net.d;
    let k = net.k;
    let fc = net.fc;

    let mut f = *features;
    if net.zero_feature_22 {
        f[ZERO_FEATURE] = 0.0;
    }
    let mut hidden = [0.0f32; MAX_FC];
    let mut normed = [0.0f32; MAX_FC];
    let mut x = [0.0f32; MAX_D];
    net.features_0.apply_one(&f, &mut hidden[..fc], variant);
    for v in &mut hidden[..fc] {
        *v *= sigmoid(*v);
    }
    net.features_norm
        .apply(&hidden[..fc], &mut normed[..fc], variant);
    net.features_3
        .apply_one(&normed[..fc], &mut x[..d], variant);
    for v in &mut x[..d] {
        *v *= sigmoid(*v);
    }

    let mut had_prior = [false; STREAMS];
    for s in 0..STREAMS {
        had_prior[s] = stores[s].get(keys[s]).is_some();
    }

    let mut v0 = [[0.0f32; MAX_D]; STREAMS];
    let mut xl = [0.0f32; MAX_D];
    let mut xs = [0.0f32; MAX_D];
    let mut mixed = [0.0f32; MAX_D];
    let mut r_buf = [0.0f32; MAX_D];
    let mut k_buf = [0.0f32; MAX_D];
    let mut v_buf = [0.0f32; MAX_D];
    let mut kk_buf = [0.0f32; MAX_D];
    let mut vv_buf = [0.0f32; MAX_D];
    let mut a_buf = [0.0f32; MAX_D];
    let mut g_buf = [0.0f32; MAX_D];
    let mut w_buf = [0.0f32; MAX_D];
    let mut tmp = [0.0f32; MAX_D];
    let mut out = [0.0f32; MAX_D];
    let mut delta = [0.0f32; MAX_D];
    let mut wkv = [0.0f32; MAX_D];
    let mut lora = [0.0f32; MAX_LORA_RANK];
    let mut wide = [0.0f32; MAX_CHANNEL_HIDDEN];
    let mut k_scale = [0.0f32; HEADS];
    let mut v_scale = [0.0f32; HEADS];
    let mut s_mat = [0.0f32; MAX_K * MAX_K];

    for &(stream, layer_id) in &net.steps {
        let layer = &net.streams[stream][layer_id];
        let tm = &layer.time;
        let layout = &layouts[stream];
        let at = layout.layers[layer_id];
        let slot = stores[stream].get_or_insert(keys[stream]);

        // Time mixer
        tm.norm.apply(&x[..d], &mut xl[..d], variant);
        if had_prior[stream] {
            layout.read_shift(slot, at.shift, &mut xs[..d]);
        } else {
            xs[..d].copy_from_slice(&xl[..d]);
        }

        let mix_into = |j: usize, dst: &mut [f32]| {
            let lw = &tm.lerp[j * d..(j + 1) * d];
            for c in 0..d {
                dst[c] = net.lerp(xl[c], xs[c], lw[c]);
            }
        };

        mix_into(0, &mut mixed[..d]);
        tm.w_r.apply_one(&mixed[..d], &mut r_buf[..d], variant);
        mix_into(1, &mut mixed[..d]);
        tm.w_k.apply_one(&mixed[..d], &mut k_buf[..d], variant);
        mix_into(6, &mut mixed[..d]);
        tm.k_scale.apply_one(&mixed[..d], &mut k_scale, variant);
        mix_into(7, &mut mixed[..d]);
        tm.v_scale.apply_one(&mixed[..d], &mut v_scale, variant);
        for h in 0..HEADS {
            k_scale[h] = sigmoid(k_scale[h]);
            v_scale[h] = sigmoid(v_scale[h]);
        }

        mix_into(2, &mut mixed[..d]);
        tm.w_v.apply_one(&mixed[..d], &mut v_buf[..d], variant);
        match &tm.v_lora {
            None => v0[stream][..d].copy_from_slice(&v_buf[..d]),
            Some((first, second)) => {
                let rank = first.output;
                first.apply_one(&mixed[..d], &mut lora[..rank], variant);
                second.apply_one(&lora[..rank], &mut tmp[..d], variant);
                for c in 0..d {
                    v_buf[c] = net.lerp(v_buf[c], v0[stream][c], sigmoid(tmp[c]));
                }
            }
        }

        mix_into(4, &mut mixed[..d]);
        {
            let rank = tm.a_lora.0.output;
            tm.a_lora
                .0
                .apply_one(&mixed[..d], &mut lora[..rank], variant);
            tm.a_lora
                .1
                .apply_one(&lora[..rank], &mut a_buf[..d], variant);
            for c in 0..d {
                a_buf[c] = sigmoid(a_buf[c]);
            }
        }
        mix_into(5, &mut mixed[..d]);
        {
            let rank = tm.g_lora.0.output;
            tm.g_lora
                .0
                .apply_one(&mixed[..d], &mut lora[..rank], variant);
            for v in &mut lora[..rank] {
                *v = sigmoid(*v);
            }
            tm.g_lora
                .1
                .apply_one(&lora[..rank], &mut g_buf[..d], variant);
        }
        mix_into(3, &mut mixed[..d]);
        {
            let rank = tm.d_lora.0.output;
            tm.d_lora
                .0
                .apply_one(&mixed[..d], &mut lora[..rank], variant);
            for v in &mut lora[..rank] {
                *v = v.tanh();
            }
            tm.d_lora
                .1
                .apply_one(&lora[..rank], &mut w_buf[..d], variant);
            for c in 0..d {
                w_buf[c] = decay_scalar(w_buf[c]);
            }
        }

        for h in 0..HEADS {
            let sl = h * k..(h + 1) * k;
            normalize_scaled(&k_buf[sl.clone()], k_scale[h], &mut kk_buf[sl.clone()]);
            normalize_scaled(&v_buf[sl.clone()], v_scale[h], &mut vv_buf[sl]);
        }

        // WKV per head in place
        let head_bytes = layout.head_bytes();
        for h in 0..HEADS {
            let mat_slice = &mut slot[at.matrix + h * head_bytes..at.matrix + (h + 1) * head_bytes];
            let s_slice = &mut s_mat[..k * k];
            if had_prior[stream] {
                layout.read_rows(mat_slice, s_slice);
            } else {
                s_slice.fill(0.0);
            }
            let sl = h * k..(h + 1) * k;
            wkv_commit_head(
                s_slice,
                &r_buf[sl.clone()],
                &kk_buf[sl.clone()],
                &vv_buf[sl.clone()],
                &w_buf[sl.clone()],
                &a_buf[sl.clone()],
                &mut wkv[sl],
                k,
                variant,
            );
            layout.write_rows(s_slice, mat_slice);
        }
        layout.write_shift(&xl[..d], slot, at.shift);

        // Finish time mixer
        tm.group_norm.apply(&wkv[..d], &mut out[..d], variant);
        for h in 0..HEADS {
            let hb = h * k;
            let mut bonus = 0.0f32;
            for j in hb..hb + k {
                bonus += r_buf[j] * tm.bonus[j] * kk_buf[j] * a_buf[j];
            }
            for i in hb..hb + k {
                out[i] = g_buf[i] * (out[i] + bonus * vv_buf[i]);
            }
        }
        tm.w_o.apply_one(&out[..d], &mut delta[..d], variant);
        for c in 0..d {
            x[c] += delta[c];
        }

        // Channel mixer
        if let (Some(ch), Some(ch_at)) = (&layer.channel, at.channel) {
            ch.norm.apply(&x[..d], &mut xl[..d], variant);
            if had_prior[stream] {
                layout.read_shift(slot, ch_at, &mut xs[..d]);
            } else {
                xs[..d].copy_from_slice(&xl[..d]);
            }
            for c in 0..d {
                mixed[c] = net.lerp(xl[c], xs[c], ch.lerp[c]);
            }
            let ch_hidden = ch.w_k.output;
            ch.w_k
                .apply_one(&mixed[..d], &mut wide[..ch_hidden], variant);
            for v in &mut wide[..ch_hidden] {
                let r = v.max(0.0);
                *v = r * r;
            }
            ch.w_v
                .apply_one(&wide[..ch_hidden], &mut delta[..d], variant);
            for c in 0..d {
                x[c] += delta[c];
            }
            layout.write_shift(&xl[..d], slot, ch_at);
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Model, Undo, and Inference
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Model {
    net: Arc<Net>,
    fingerprint: u64,
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let weights = Weights::parse(bytes)?;
        let net = Net::load(weights)?;
        Ok(Self {
            net: Arc::new(net),
            fingerprint: fnv1a(bytes),
        })
    }

    pub fn kind(&self) -> ModelKind {
        self.net.kind
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

pub(crate) struct UndoEntry {
    keys: [i64; STREAMS],
    prior: [Option<Vec<u8>>; STREAMS],
    features: FeatureUndo,
}

impl UndoEntry {
    pub fn bytes(&self) -> usize {
        self.prior.iter().flatten().map(Vec::len).sum::<usize>() + 256
    }
}

pub(crate) struct UnifiedInference {
    model: Model,
    precision: StatePrecision,
    variant: EngineVariant,
    layouts: [Layout; STREAMS],
    stores: [SlotStore; STREAMS],
    features: FeatureState,
    ws: BatchWorkspace,
}

impl UnifiedInference {
    pub fn new(model: &Model, precision: StatePrecision, variant: EngineVariant) -> Self {
        let layouts: [Layout; STREAMS] =
            std::array::from_fn(|s| model.net.layout(s, stream_precision(s, precision)));
        let stores = std::array::from_fn(|s| SlotStore::new(layouts[s].slot_len));
        Self {
            model: model.clone(),
            precision,
            variant,
            layouts,
            stores,
            features: FeatureState::default(),
            ws: BatchWorkspace::default(),
        }
    }

    pub fn set_variant(&mut self, variant: EngineVariant) {
        self.variant = variant;
    }

    pub fn precision(&self) -> StatePrecision {
        self.precision
    }

    pub fn last_day_offset(&self) -> Option<i64> {
        Some(self.features.first_day_offset? + self.features.previous_day_offset?)
    }

    pub fn replay(
        &mut self,
        reviews: &[ReviewInput],
        record_predictions: bool,
    ) -> Vec<(usize, f32)> {
        let answered: Vec<(usize, &ReviewInput)> = reviews
            .iter()
            .enumerate()
            .filter(|(_, r)| r.ease.is_some())
            .collect();
        let mut predictions = Vec::new();
        for chunk in answered.chunks(CHUNK_REVIEWS) {
            let lanes = if record_predictions { 2 } else { 1 };
            let rows = chunk.len() * lanes;
            let mut features = vec![0.0f32; rows * CARD_FEATURES];
            let mut keys = Vec::with_capacity(rows);
            let mut commit = Vec::with_capacity(rows);
            let mut row_idx = 0;
            for &(_, input) in chunk {
                if record_predictions {
                    let mut query = input.clone();
                    query.is_query = true;
                    query.ease = None;
                    query.duration_millis = None;
                    self.features.write_features_into(
                        &query,
                        &mut features[row_idx * CARD_FEATURES..(row_idx + 1) * CARD_FEATURES],
                    );
                    keys.push(stream_keys(input));
                    commit.push(false);
                    row_idx += 1;
                }
                self.features.write_features_into(
                    input,
                    &mut features[row_idx * CARD_FEATURES..(row_idx + 1) * CARD_FEATURES],
                );
                self.features.store_review(input);
                keys.push(stream_keys(input));
                commit.push(true);
                row_idx += 1;
            }
            let out = run_batch(
                &self.model.net,
                &self.layouts,
                &mut self.stores,
                &mut self.ws,
                &features,
                &keys,
                &commit,
                record_predictions,
                self.variant,
            );
            if record_predictions {
                for (&(index, _), pair) in chunk.iter().zip(out.chunks_exact(2)) {
                    predictions.push((index, pair[0]));
                }
            }
        }
        predictions
    }

    pub fn query(&mut self, inputs: &[ReviewInput]) -> Vec<f32> {
        let mut out = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(2 * CHUNK_REVIEWS) {
            let mut features = vec![0.0f32; chunk.len() * CARD_FEATURES];
            let mut keys = Vec::with_capacity(chunk.len());
            for (i, input) in chunk.iter().enumerate() {
                self.features.write_features_into(
                    input,
                    &mut features[i * CARD_FEATURES..(i + 1) * CARD_FEATURES],
                );
                keys.push(stream_keys(input));
            }
            let commit = vec![false; chunk.len()];
            out.extend(run_batch(
                &self.model.net,
                &self.layouts,
                &mut self.stores,
                &mut self.ws,
                &features,
                &keys,
                &commit,
                true,
                self.variant,
            ));
        }
        out
    }

    pub fn append_journaled(&mut self, input: &ReviewInput) -> UndoEntry {
        let keys = stream_keys(input);
        let prior: [Option<Vec<u8>>; STREAMS] =
            std::array::from_fn(|s| self.stores[s].get(keys[s]).map(<[u8]>::to_vec));
        let mut features_undo = self.features.checkpoint(input);
        let mut feat = [0.0f32; CARD_FEATURES];
        self.features.write_features_into(input, &mut feat);
        self.features.store_review(input);

        if self.variant == EngineVariant::VariantC {
            step_one_commit(
                &self.model.net,
                &self.layouts,
                &mut self.stores,
                &feat,
                keys,
                self.variant,
            );
        } else {
            run_batch(
                &self.model.net,
                &self.layouts,
                &mut self.stores,
                &mut self.ws,
                &feat,
                &[keys],
                &[true],
                false,
                self.variant,
            );
        }
        self.features.seal(&mut features_undo);
        UndoEntry {
            keys,
            prior,
            features: features_undo,
        }
    }

    pub fn rewind(&mut self, undo: UndoEntry) {
        for (stream, prior) in undo.prior.into_iter().enumerate() {
            let id = undo.keys[stream];
            match prior {
                Some(bytes) => self.stores[stream]
                    .get_or_insert(id)
                    .copy_from_slice(&bytes),
                None => {
                    self.stores[stream].take(id);
                }
            }
        }
        self.features.rewind(undo.features);
    }

    pub fn reset(&mut self) {
        self.stores.iter_mut().for_each(SlotStore::clear);
        self.features = FeatureState::default();
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let state_bytes: usize = self
            .stores
            .iter()
            .map(|s| s.len() * (8 + s.slot_len()))
            .sum();
        let feat_len = b"ARWKVPROCSTATE2".len() + self.features.cache_state_len() + 4;
        let mut out = Vec::with_capacity(64 + state_bytes + feat_len);
        self.write_snapshot(&mut out)
            .expect("writing to a Vec cannot fail");
        out
    }

    pub fn write_snapshot(&self, out: &mut impl io::Write) -> io::Result<()> {
        out.write_all(SNAPSHOT_MAGIC)?;
        out.write_all(&[precision_code(self.precision)])?;
        out.write_all(&self.model.fingerprint.to_le_bytes())?;
        for store in &self.stores {
            write_u32(out, store.slot_len())?;
            let ids = store.ids();
            write_u32(out, ids.len())?;
            for id in ids {
                out.write_all(&id.to_le_bytes())?;
                out.write_all(store.get(id).unwrap())?;
            }
        }
        let feature_len = b"ARWKVPROCSTATE2".len() + self.features.cache_state_len() + 4;
        write_u32(out, feature_len)?;
        out.write_all(b"ARWKVPROCSTATE2")?;
        self.features.write_cache_state_to(out)?;
        out.write_all(&0u32.to_le_bytes())
    }

    pub fn read_snapshot(&mut self, input: &mut impl io::Read, len: u64) -> io::Result<()> {
        let mut cursor = SnapshotReader::new(input, len);
        cursor.expect_magic(SNAPSHOT_MAGIC)?;
        if cursor.u8()? != precision_code(self.precision) {
            return Err(invalid("RWKV snapshot precision mismatch"));
        }
        let fp = u64::from_le_bytes(cursor.bytes(8)?.try_into().unwrap());
        if fp != self.model.fingerprint {
            return Err(invalid("RWKV snapshot model weights mismatch"));
        }
        let mut stores: [SlotStore; STREAMS] =
            std::array::from_fn(|s| SlotStore::new(self.layouts[s].slot_len));
        for (stream, store) in stores.iter_mut().enumerate() {
            let layout = &self.layouts[stream];
            if cursor.u32()? as usize != layout.slot_len {
                return Err(invalid("RWKV snapshot slot size mismatch"));
            }
            let count = cursor.count(8 + layout.slot_len)?;
            let mut prev = None;
            for _ in 0..count {
                let id = cursor.i64()?;
                if prev.is_some_and(|p| id <= p) {
                    return Err(invalid("RWKV snapshot ids are not ascending"));
                }
                prev = Some(id);
                let state = cursor.bytes(layout.slot_len)?;
                layout.validate(state)?;
                store.get_or_insert(id).copy_from_slice(state);
            }
        }
        let flen = cursor.u32()? as usize;
        let features = FeatureState::read_runtime_feature_state(cursor.bytes(flen)?)?;
        cursor.expect_end()?;
        self.stores = stores;
        self.features = features;
        Ok(())
    }

    pub fn stats(&self) -> RwkvStats {
        let [card, deck, note, preset, user] = &self.stores;
        RwkvStats {
            reviews: self.features.review_index,
            cards: card.len(),
            notes: note.len(),
            decks: deck.len(),
            presets: preset.len(),
            card_state_bytes: card.state_bytes(),
            note_state_bytes: note.state_bytes(),
            shared_state_bytes: deck.state_bytes() + preset.state_bytes() + user.state_bytes(),
            feature_state_bytes: b"ARWKVPROCSTATE2".len() + self.features.cache_state_len() + 4,
        }
    }

    pub fn stream_peak(&self, stream: usize) -> f32 {
        let store = &self.stores[stream];
        store
            .ids()
            .into_iter()
            .filter_map(|id| store.get(id))
            .flat_map(|bytes| self.layouts[stream].matrix_peaks(bytes))
            .fold(0.0, f32::max)
    }
}

#[inline]
fn stream_keys(input: &ReviewInput) -> [i64; STREAMS] {
    [
        input.card_id,
        input.deck_id.unwrap_or(ID_PLACEHOLDER),
        input.note_id.unwrap_or(ID_PLACEHOLDER + input.card_id),
        input.preset_id.unwrap_or(ID_PLACEHOLDER),
        0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_never_lengthens_a_row_for_k16_and_k32() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        for (d, k) in [(64, 16), (128, 32)] {
            for precision in [StatePrecision::Int8, StatePrecision::Int4] {
                let layout = Layout {
                    d,
                    k,
                    precision,
                    layers: Vec::new(),
                    slot_len: 0,
                };
                let mut bytes = vec![0u8; row_bytes(k, precision)];
                for case in 0..5_000 {
                    let mut row = vec![0.0f32; k];
                    let big = (next() - 0.5) * 10f32.powi((case % 7) as i32 - 3);
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = if j == case % k {
                            big
                        } else {
                            let step = big.abs() / quant_limit(precision);
                            (0.5 + next()) * step * if next() < 0.5 { -1.0 } else { 1.0 }
                        };
                    }
                    let before: f32 = row.iter().map(|v| v * v).sum();
                    let mut stored = row.clone();
                    layout.write_rows(&mut stored, &mut bytes);
                    let after: f32 = stored.iter().map(|v| v * v).sum();
                    assert!(after <= before * (1.0 + 1e-5));
                    let mut decoded = vec![0.0f32; k];
                    layout.read_rows(&bytes, &mut decoded);
                    assert_eq!(decoded, stored);
                }
            }
        }
    }

    #[test]
    fn f16_shift_overflow_clamps_instead_of_corrupting_snapshot() {
        let layout = Layout {
            d: 64,
            k: 16,
            precision: StatePrecision::Int8,
            layers: vec![LayerLayout {
                shift: 0,
                matrix: 128,
                channel: None,
            }],
            slot_len: 128 + matrix_bytes(16, StatePrecision::Int8),
        };
        let mut slot = vec![0u8; layout.slot_len];
        let mut shift = [0.0f32; 64];
        shift[0] = 100_000.0;
        shift[1] = -100_000.0;
        shift[2] = f32::NAN;
        layout.write_shift(&shift, &mut slot, 0);
        let mut read = [0.0f32; 64];
        layout.read_shift(&slot, 0, &mut read);
        assert!(read.iter().all(|v| v.is_finite()));
        assert_eq!(read[0], F16_MAX);
        assert_eq!(read[1], -F16_MAX);
        assert_eq!(read[2], 0.0);
    }
}
