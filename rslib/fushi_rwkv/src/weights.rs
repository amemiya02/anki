// Copyright: Fushi & Hayaki contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Unified weight container parser for `ARWKVWEIGHTS1` (f32: Big/Small/Tiny)
//! and `ARWKVWEIGHTS8PC1` (int8 per-row: Small/Tiny), with bounds checking,
//! non-finite rejection, and automatic skipping of unused curve-head tensors.

use std::collections::HashMap;
use std::io;

use crate::features::Cursor;

pub(crate) const MAGIC_F32: &[u8] = b"ARWKVWEIGHTS1";
pub(crate) const MAGIC_INT8: &[u8] = b"ARWKVWEIGHTS8PC1";

pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

pub(crate) struct Weights {
    tensors: HashMap<String, Tensor>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Curve-head tensors are unused by Hayaki's immediate-recall scheduler;
/// skipping them at load time saves ~1.11 MB RAM on Big (sm99) and ~50 KB on Small.
fn is_unused_curve_tensor(name: &str) -> bool {
    name.starts_with("head_w.")
        || name.starts_with("w_linear.")
        || name.starts_with("head_ahead_logits.")
        || name.starts_with("ahead_linear.")
        || name.starts_with("gru_")
}

impl Weights {
    pub fn parse(data: &[u8]) -> io::Result<Self> {
        if data.starts_with(MAGIC_INT8) {
            Self::parse_with(data, MAGIC_INT8, true)
        } else {
            Self::parse_with(data, MAGIC_F32, false)
        }
    }

    fn parse_with(data: &[u8], magic: &[u8], int8: bool) -> io::Result<Self> {
        let mut cursor = Cursor::new(data);
        cursor.expect_magic(magic)?;
        let count = cursor.count(4)?;
        let mut tensors = HashMap::with_capacity(count);
        for _ in 0..count {
            let name_len = cursor.u16()? as usize;
            let name = cursor.string(name_len)?;
            let kind = if int8 { cursor.u8()? } else { 0 };
            let rank = cursor.u8()? as usize;
            let mut shape = Vec::with_capacity(rank);
            let mut len = 1_usize;
            for _ in 0..rank {
                let dim = cursor.u32()? as usize;
                len = len
                    .checked_mul(dim)
                    .ok_or_else(|| invalid("tensor is too large"))?;
                shape.push(dim);
            }
            let skip_only = is_unused_curve_tensor(&name);
            match kind {
                0 => {
                    let byte_len = len
                        .checked_mul(4)
                        .ok_or_else(|| invalid("tensor is too large"))?;
                    let raw = cursor.bytes(byte_len)?;
                    if skip_only {
                        continue;
                    }
                    let values = f32s(raw);
                    if values.iter().any(|v| !v.is_finite()) {
                        return Err(invalid(format!("tensor {name} has non-finite values")));
                    }
                    if tensors
                        .insert(name.clone(), Tensor { shape, values })
                        .is_some()
                    {
                        return Err(invalid(format!("duplicate tensor {name}")));
                    }
                }
                1 => {
                    if rank != 2 {
                        return Err(invalid(format!("int8 tensor {name} is not 2-D")));
                    }
                    let (rows, columns) = (shape[0], shape[1]);
                    let scale_bytes = rows
                        .checked_mul(4)
                        .ok_or_else(|| invalid("tensor is too large"))?;
                    let scales_raw = cursor.bytes(scale_bytes)?;
                    let codes = cursor.bytes(len)?;
                    if skip_only {
                        continue;
                    }
                    let scales = f32s(scales_raw);
                    let mut values = Vec::with_capacity(len);
                    for (row, &scale) in scales.iter().enumerate() {
                        if !scale.is_finite() {
                            return Err(invalid(format!("tensor {name} has non-finite scale")));
                        }
                        for &code in &codes[row * columns..(row + 1) * columns] {
                            values.push(code as i8 as f32 * scale);
                        }
                    }
                    if tensors
                        .insert(name.clone(), Tensor { shape, values })
                        .is_some()
                    {
                        return Err(invalid(format!("duplicate tensor {name}")));
                    }
                }
                other => return Err(invalid(format!("unknown tensor kind {other} for {name}"))),
            }
        }
        cursor.expect_end()?;
        Ok(Self { tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    pub fn take(&mut self, name: &str, len: usize) -> io::Result<Vec<f32>> {
        let tensor = self
            .tensors
            .remove(name)
            .ok_or_else(|| invalid(format!("missing weight: {name}")))?;
        if tensor.values.len() != len {
            return Err(invalid(format!(
                "weight {name} has shape {:?}, expected {len} values",
                tensor.shape
            )));
        }
        Ok(tensor.values)
    }

    pub fn matrix(&mut self, name: &str, rows: usize, columns: usize) -> io::Result<Vec<f32>> {
        match self.shape(name) {
            Some(shape) if shape == [rows, columns] => self.take(name, rows * columns),
            Some(shape) => Err(invalid(format!(
                "weight {name} has shape {shape:?}, expected [{rows}, {columns}]"
            ))),
            None => Err(invalid(format!("missing weight: {name}"))),
        }
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}
