//! Weight packing for AX8860P W4A8, Code2, and LUT4 kernels.

use ax_tinyc::compile::CodeTable;

/// Canonical 16-level NF4 centroids on `[-1, 1]`.
pub const NF4_CENTROIDS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// Packed `W4A8` weight tensor `[outputs, inputs / 2]` and scale.
#[derive(Clone, Debug)]
pub struct PackedW4 {
    pub bytes: Vec<u8>,
    pub scale: f32,
    pub rows: usize,
    pub cols: usize,
}

/// Quantize `f32` matrix `[rows, cols]` into signed 4-bit nibbles.
pub fn pack_w4_s4(weights: &[f32], rows: usize, cols: usize) -> Result<PackedW4, String> {
    if !cols.is_multiple_of(2) {
        return Err(format!("W4A8 cols {cols} must be even"));
    }
    let expect = rows
        .checked_mul(cols)
        .ok_or_else(|| "W4A8 matrix size overflow".to_string())?;
    if weights.len() != expect {
        return Err(format!(
            "W4A8 weight length mismatch: got {}, expected {expect}",
            weights.len()
        ));
    }
    let mut amax = 0.0f32;
    for &w in weights {
        if !w.is_finite() {
            return Err("non-finite weight in W4A8 matrix".to_string());
        }
        amax = amax.max(w.abs());
    }
    let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut bytes = vec![0u8; expect / 2];
    for idx in 0..expect {
        let q = (weights[idx] * inv).round().clamp(-8.0, 7.0) as i8;
        let nib = (q as u8) & 0x0f;
        if idx.is_multiple_of(2) {
            bytes[idx / 2] |= nib;
        } else {
            bytes[idx / 2] |= nib << 4;
        }
    }
    Ok(PackedW4 {
        bytes,
        scale,
        rows,
        cols,
    })
}

/// Unpack signed 4-bit nibbles back to `f32`.
pub fn unpack_w4_s4(packed: &PackedW4) -> Vec<f32> {
    let total = packed.rows * packed.cols;
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let byte = packed.bytes[idx / 2];
        let raw = if idx.is_multiple_of(2) {
            byte & 0x0f
        } else {
            byte >> 4
        };
        let signed = if (raw & 0x08) != 0 {
            (raw | 0xf0) as i8
        } else {
            raw as i8
        };
        out.push(f32::from(signed) * packed.scale);
    }
    out
}

/// Quantize `f32` activations into symmetric `i8` with scale.
pub fn quant_s8(acts: &[f32]) -> Result<(Vec<i8>, f32), String> {
    let mut amax = 0.0f32;
    for &x in acts {
        if !x.is_finite() {
            return Err("non-finite activation in S8 quant".to_string());
        }
        amax = amax.max(x.abs());
    }
    let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut out = Vec::with_capacity(acts.len());
    for &x in acts {
        out.push((x * inv).round().clamp(-127.0, 127.0) as i8);
    }
    Ok((out, scale))
}

fn nearest_level(val: f32, levels: &[f32; 16]) -> u8 {
    let mut best_i = 0u8;
    let mut best_d = f32::INFINITY;
    for (i, &lv) in levels.iter().enumerate() {
        let d = (val - lv).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u8;
        }
    }
    best_i
}

/// Quantize weights into 4-bit LUT codes and group scales.
pub fn quant_lut4(
    weights: &[f32],
    levels: &[f32; 16],
    group_size: usize,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    if group_size == 0 {
        return Err("LUT4 group_size must be positive".to_string());
    }
    let n_groups = weights.len().div_ceil(group_size);
    let mut scales = Vec::with_capacity(n_groups);
    let mut packed = vec![0u8; weights.len().div_ceil(2)];
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let mut amax = 0.0f32;
        for &w in &weights[start..end] {
            amax = amax.max(w.abs());
        }
        scales.push(amax);
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        for (off, &w) in weights[start..end].iter().enumerate() {
            let idx = start + off;
            let code = nearest_level(w * inv, levels);
            if idx.is_multiple_of(2) {
                packed[idx / 2] |= code;
            } else {
                packed[idx / 2] |= code << 4;
            }
        }
    }
    Ok((packed, scales))
}

/// Build a 256-entry `CodeTable` for 2-bit codes.
fn build_code2_table(levels: [i8; 4]) -> CodeTable {
    let mut table = [0u16; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        let mut word = 0u16;
        for lane in 0..4 {
            let idx = (byte >> (2 * lane)) & 0x03;
            let nib = (levels[idx] as u8) & 0x0f;
            word |= u16::from(nib) << (4 * lane);
        }
        *slot = word;
    }
    CodeTable(table)
}

/// Pack `f32` weights into 2-bit code bytes.
pub fn pack_code2(
    weights: &[f32],
    rows: usize,
    cols: usize,
    levels: [i8; 4],
) -> Result<(Vec<u8>, CodeTable, f32), String> {
    if !cols.is_multiple_of(4) {
        return Err(format!("Code2 cols {cols} must be divisible by 4"));
    }
    let expect = rows
        .checked_mul(cols)
        .ok_or_else(|| "Code2 matrix size overflow".to_string())?;
    if weights.len() != expect {
        return Err(format!(
            "Code2 weight length mismatch: got {}, expected {expect}",
            weights.len()
        ));
    }
    let mut amax = 0.0f32;
    for &w in weights {
        amax = amax.max(w.abs());
    }
    let max_lv = levels.iter().map(|&v| v.abs()).max().unwrap_or(1).max(1) as f32;
    let scale = if amax > 0.0 { amax / max_lv } else { 1.0 };
    let inv = 1.0 / scale;
    let mut bytes = vec![0u8; expect / 4];
    for idx in 0..expect {
        let v = weights[idx] * inv;
        let mut best_i = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &lv) in levels.iter().enumerate() {
            let d = (v - f32::from(lv)).abs();
            if d < best_d {
                best_d = d;
                best_i = i as u8;
            }
        }
        bytes[idx / 4] |= best_i << (2 * (idx % 4));
    }
    Ok((bytes, build_code2_table(levels), scale))
}

/// Signal-to-quantization-noise ratio in decibels.
pub fn sqnr_db(reference: &[f32], approx: &[f32]) -> f32 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = f64::from(r);
        let df = rf - f64::from(a);
        sig += rf * rf;
        err += df * df;
    }
    if err == 0.0 {
        return f32::INFINITY;
    }
    (10.0 * (sig / err).log10()) as f32
}
