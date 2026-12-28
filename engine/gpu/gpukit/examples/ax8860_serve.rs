//! Pure-Rust OpenAI-compatible HTTP server backed by AX8860P Qwen4-35B.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_gpukit::ax8860::bpe::{Vocab, drain_utf8};
#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_gpukit::ax8860::selector::{CodebookOrder, Selector, parse_order, select_argmax};
#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_gpukit::ax8860::stage::{
    BankMeta, DEFAULT_PLE_CACHE, DFL_RUNTIME_INPUTS, DflSlot, HeadOutput, HeadSlot, PLE_BF16_BYTES,
    PLE_ROW_BYTES, PleCache, VER_HEAD_INPUTS, classify_head, decode_head, finish_reason,
    head_read_bytes, plan_dfl_inputs, plan_ver_head,
};

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_OFFSET: u64 = 39_891_066_880;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_ROW_BYTES: u64 = 4096;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_VOCAB: u64 = 248_320;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_POSITIONS: usize = 32_768;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_ROW_F32_BYTES: usize = 128;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_HALF_BYTES: usize = ROPE_POSITIONS * ROPE_ROW_F32_BYTES;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const BOS_TOKEN_ID: u32 = 248_044;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const EOS_TOKEN_ID: u32 = 248_046;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl<'a> CmmPool<'a> {
    fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const PLE_OFFSET: u64 = 18_130_579_456;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct PleConfig {
    heads_per_ngram: usize,
    row_elems: usize,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    vocab_sizes: Vec<i64>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl PleConfig {
    fn from_json(path: &std::path::Path) -> Option<Self> {
        let val: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let ple = val.get("ple").unwrap_or(&val);
        let heads_per_ngram = ple
            .get("heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;
        let row_elems = ple.get("row_elems").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let parse_i64_vec = |key: &str| -> Vec<i64> {
            ple.get(key)
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default()
        };
        let multipliers = parse_i64_vec("layer_multipliers");
        let offsets = parse_i64_vec("head_offsets");
        let vocab_sizes = parse_i64_vec("head_vocab_sizes");
        if multipliers.len() < 2 || offsets.is_empty() || offsets.len() != vocab_sizes.len() {
            return None;
        }
        Some(Self {
            heads_per_ngram,
            row_elems,
            multipliers,
            offsets,
            vocab_sizes,
        })
    }

    fn fill_row_ids(&self, history: &[u32], out: &mut Vec<u64>) {
        out.clear();
        let cur = i64::from(*history.last().unwrap_or(&0));
        let prev1 = if history.len() >= 2 {
            i64::from(history[history.len() - 2])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let prev2 = if history.len() >= 3 {
            i64::from(history[history.len() - 3])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let two = cur.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let m2 = self.multipliers.get(2).copied().unwrap_or(0);
        let three = two ^ prev2.wrapping_mul(m2);
        for (h, (&off, &vsz)) in self.offsets.iter().zip(self.vocab_sizes.iter()).enumerate() {
            let raw = if h < self.heads_per_ngram { two } else { three } as u64;
            let idx = (off as u64).wrapping_add(raw % (vsz.max(1) as u64));
            out.push(idx);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct StepSlots {
    res_in: Option<(u64, usize)>,
    ple_embd: Option<(u64, usize)>,
    state_active: Option<(u64, usize)>,
    positions: Option<(u64, usize)>,
    prefix: Option<(u64, usize)>,
    kv_length: Option<(u64, usize)>,
    query_count: Option<(u64, usize)>,
    valid_tokens: Option<(u64, usize)>,
    q_cos: Option<(u64, usize)>,
    q_sin: Option<(u64, usize)>,
    gdn_state: Option<(u64, usize)>,
    gdn_state_fold: Option<(u64, usize)>,
    gdn_state_idx: Option<usize>,
    gdn_state_fold_idx: Option<usize>,
    gdn_accept: Option<(u64, usize)>,
    gdn_conv: Option<(u64, usize)>,
    ple_state: Option<(u64, usize)>,
    gdn_state_sel: Option<(u64, usize)>,
    gdn_conv_sel: Option<(u64, usize)>,
    qsa_raw_tail: Option<(u64, usize)>,
    qsa_tail_rows_out: Option<(u64, usize)>,
    cos_block_base: Option<(u64, usize)>,
    index_cos: Option<(u64, usize)>,
    index_sin: Option<(u64, usize)>,
    ple_tmp: Option<(u64, usize)>,
    feat_out: Option<(u64, usize)>,
    feat_rows_out: Option<(u64, usize)>,
    ple_state_rows_out: Option<(u64, usize)>,
    gdn_conv_rows: [Option<(u64, usize)>; 8],
    gdn_rec_in: Option<(u64, usize)>,
    gdn_rec_out: Option<(u64, usize)>,
    gdn_rec_in_idx: Option<usize>,
    gdn_rec_out_idx: Option<usize>,
    cache_location: Option<(u64, usize)>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f32_row_to_bf16_bytes(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, chunk) in src.as_chunks::<4>().0.iter().take(32).enumerate() {
        let bits = u32::from_le_bytes(*chunk);
        let lsb = (bits >> 16) & 1;
        let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
        let bytes = bf16.to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
    }
    out
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct Engine {
    ctx: tessera_gpukit::ax8860::Context,
    dflash: bool,
    state_active_zero: bool,
    diag: bool,
    dflash_trace: bool,
    swap_gdn_rec: bool,
    rope: Vec<u8>,
    ple: Option<PleConfig>,
    ple_cache: PleCache,
    ple_row_ids: Vec<u64>,
    gguf_file: Option<std::fs::File>,
    slots: StepSlots,
    loop_model: tessera_gpukit::ax8860::Kernel,
    loop_in: Vec<u64>,
    loop_out: Vec<u64>,
    head_model: tessera_gpukit::ax8860::Kernel,
    head_in: Vec<u64>,
    head_out: Vec<u64>,
    head_out_kind: HeadOutput,
    dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
    dfl_in: Vec<u64>,
    dfl_out: Vec<u64>,
    dfl_selector: Option<Selector>,
    dfl_cands_buf: Vec<i32>,
    dfl_scores_buf: Vec<f32>,
    dfl_proj_buf: Vec<f32>,
    ver_probe: Vec<(String, u64, usize)>,
    _pool: CmmPool<'static>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Engine {
    fn reset_state(&self) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        for (ptr, sz) in [
            self.slots.gdn_state,
            self.slots.gdn_state_fold,
            self.slots.gdn_accept,
            self.slots.gdn_conv,
            self.slots.ple_state,
            self.slots.gdn_state_sel,
            self.slots.gdn_conv_sel,
            self.slots.qsa_raw_tail,
            self.slots.qsa_tail_rows_out,
            self.slots.ple_tmp,
            self.slots.feat_out,
            self.slots.feat_rows_out,
            self.slots.ple_state_rows_out,
            self.slots.gdn_rec_in,
            self.slots.gdn_rec_out,
        ]
        .into_iter()
        .flatten()
        {
            self.ctx.zero(ptr, sz)?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        for slot in self.slots.gdn_conv_rows.into_iter().flatten() {
            self.ctx.zero(slot.0, slot.1)?;
            self.ctx.flush_cache(slot.0, slot.1)?;
        }
        if self.dfl_in.len() >= 9 {
            for &idx in &[7usize, 8usize] {
                let sz = 5 * 2 * 2048 * 128 * 2;
                let _ = self.ctx.zero(self.dfl_in[idx], sz);
                self.ctx.flush_cache(self.dfl_in[idx], sz)?;
            }
        }
        Ok(())
    }

    fn commit_verify_state(
        &mut self,
        base_pos: i32,
        accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let n_acc = accepted.clamp(1, 8);
        let k = n_acc - 1;
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_conv_rows[k], self.slots.gdn_conv)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.ple_state_rows_out, self.slots.ple_state)
        {
            let stride = dsz;
            let off = k * stride;
            if off + stride <= ssz {
                self.ctx.invalidate_cache(src + off as u64, stride)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(src, ssz), self.ctx.mapped(dst, stride))
                {
                    unsafe {
                        std::ptr::copy_nonoverlapping(sm.as_ptr().add(off), dm.as_ptr(), stride)
                    };
                    self.ctx.flush_cache(dst, stride)?;
                }
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.qsa_tail_rows_out, self.slots.qsa_raw_tail)
        {
            let row_bytes = 10 * 4 * 128 * 2;
            if ssz >= 8 * row_bytes && dsz >= 4096 * row_bytes {
                self.ctx.invalidate_cache(src, 8 * row_bytes)?;
                if let (Some(sm), Some(dm)) = (
                    self.ctx.mapped(src, 8 * row_bytes),
                    self.ctx.mapped(dst, dsz),
                ) {
                    let s = unsafe { std::slice::from_raw_parts(sm.as_ptr(), 8 * row_bytes) };
                    let d = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dsz) };
                    for r in 0..n_acc {
                        let page = ((base_pos + r as i32).max(0) / 256) as usize % 4096;
                        let s_off = r * row_bytes;
                        let d_off = page * row_bytes;
                        d[d_off..d_off + row_bytes].copy_from_slice(&s[s_off..s_off + row_bytes]);
                        self.ctx.flush_cache(dst + d_off as u64, row_bytes)?;
                    }
                }
            }
        }
        // Swap gdn_state and gdn_state_fold pointers in O(1).
        if let (Some(si), Some(fi)) = (self.slots.gdn_state_idx, self.slots.gdn_state_fold_idx) {
            self.loop_in.swap(si, fi);
            std::mem::swap(&mut self.slots.gdn_state, &mut self.slots.gdn_state_fold);
        }
        if self.swap_gdn_rec
            && let (Some(ri), Some(ro)) = (self.slots.gdn_rec_in_idx, self.slots.gdn_rec_out_idx)
        {
            self.loop_in.swap(ri, ro);
            std::mem::swap(&mut self.slots.gdn_rec_in, &mut self.slots.gdn_rec_out);
        } else if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_rec_out, self.slots.gdn_rec_in)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        Ok(())
    }

    fn write_token_embds(&self, toks: &[u32]) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let Some(ref file) = self.gguf_file else {
            return Ok(());
        };
        let Some((ptr, sz)) = self.slots.res_in else {
            return Ok(());
        };
        let row_bytes = 4 * 2048 * 4;
        let max_rows = (sz / row_bytes).max(1);
        let n_rows = toks.len().min(max_rows);
        let write_len = (n_rows * row_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("res_in unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let mut bf16_row = [0u8; TOKEN_EMBD_ROW_BYTES as usize];
        for (r, &tok_id) in toks.iter().take(n_rows).enumerate() {
            let clamped = u64::from(tok_id).min(TOKEN_EMBD_VOCAB - 1);
            file.read_exact_at(
                &mut bf16_row,
                TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
            )?;
            let row_base = r * row_bytes;
            for (i, pair) in bf16_row.as_chunks::<2>().0.iter().enumerate() {
                let f_bits = (u16::from_le_bytes(*pair) as u32) << 16;
                let fb = f_bits.to_le_bytes();
                for branch in 0..4usize {
                    let off = row_base + (branch * 2048 + i) * 4;
                    if off + 4 <= write_len {
                        dst[off..off + 4].copy_from_slice(&fb);
                    }
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    fn write_ple_embds(
        &mut self,
        history: &[u32],
        q: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let (Some(ple), Some(file), Some((ptr, sz))) =
            (&self.ple, &self.gguf_file, self.slots.ple_embd)
        else {
            return Ok(());
        };
        let row_out_bytes = ple.offsets.len() * ple.row_elems * 2;
        let write_len = (q * row_out_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("ple_embd unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let row_copy = (ple.row_elems * 2).min(PLE_BF16_BYTES);
        let mut cursor = 0usize;
        let base_len = history.len().saturating_sub(q);
        for slot in 0..q {
            let end = (base_len + slot + 1).min(history.len());
            ple.fill_row_ids(&history[..end], &mut self.ple_row_ids);
            for &rid in &self.ple_row_ids {
                let bf16 = self.ple_cache.get_or_load(rid, |id, raw| {
                    file.read_exact_at(raw, PLE_OFFSET + id * (PLE_ROW_BYTES as u64))
                })?;
                let take = row_copy.min(write_len.saturating_sub(cursor));
                if take > 0 {
                    dst[cursor..cursor + take].copy_from_slice(&bf16[..take]);
                    cursor += take;
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    fn write_step_state(
        &mut self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        self.write_token_embds(toks)?;
        let q: i32 = if self.dflash {
            toks.len().clamp(1, 8) as i32
        } else {
            1
        };
        self.write_ple_embds(history, q as usize)?;
        if pos < 0 || kv_len < 1 {
            return Err(format!("invalid state: pos={pos} kv_len={kv_len} q={q}").into());
        }
        if let Some((ptr, sz)) = self.slots.state_active {
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            let bytes = active.to_le_bytes();
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.prefix {
            self.ctx.upload(ptr, &pos.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.kv_length {
            let eff_kv = (pos + q).max(kv_len);
            self.ctx.upload(ptr, &eff_kv.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.query_count {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.valid_tokens {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.gdn_accept {
            let mut bytes = [0u8; 32];
            if prev_accepted > 0 {
                let k = (prev_accepted - 1).min(7);
                bytes[k * 4..k * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.positions {
            let n_pos = if self.dflash { 8i32 } else { 1i32 };
            let mut bytes = [0u8; 32];
            for off in 0..n_pos {
                let base = (off as usize) * 4;
                bytes[base..base + 4].copy_from_slice(&(pos + off.min(q - 1)).to_le_bytes());
            }
            let take = ((n_pos as usize) * 4).min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cache_location {
            let page = pos.max(0) / 256;
            let page_off = pos.max(0) % 256;
            let mut bytes = [0u8; 8];
            bytes[0..4].copy_from_slice(&page.to_le_bytes());
            bytes[4..8].copy_from_slice(&page_off.to_le_bytes());
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cos_block_base {
            let blk = pos.max(0) / 4;
            let bytes = blk.to_le_bytes();
            self.ctx.upload(ptr, &bytes)?;
            self.ctx.flush_cache(ptr, sz.min(64))?;
        }
        if self.rope.len() >= 2 * ROPE_HALF_BYTES {
            let blk = (pos.max(0) / 4) as usize;
            let idx_len = 4 * 64;
            for (slot, is_sin) in [(self.slots.index_cos, false), (self.slots.index_sin, true)] {
                if let Some((ptr, sz)) = slot {
                    let take = idx_len.min(sz);
                    if let Some(m) = self.ctx.mapped(ptr, take) {
                        let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                        for off in 0..4usize {
                            let base = off * 64;
                            if base + 64 <= take {
                                let row = ((blk + off) * 4) % ROPE_POSITIONS;
                                let r_off = if is_sin { ROPE_HALF_BYTES } else { 0 }
                                    + row * ROPE_ROW_F32_BYTES;
                                dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                    &self.rope[r_off..r_off + ROPE_ROW_F32_BYTES],
                                ));
                            }
                        }
                        self.ctx.flush_cache(ptr, take)?;
                    }
                }
            }
            let n_rope = if self.dflash { 8i32 } else { 1i32 };
            let write_len = (n_rope as usize) * 64;
            if let Some((ptr, sz)) = self.slots.q_cos {
                let take = write_len.min(sz);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                    for off in 0..n_rope {
                        let base = (off as usize) * 64;
                        if base + 64 <= take {
                            let row = ((pos + off.min(q - 1)).max(0) as usize) % ROPE_POSITIONS;
                            let c_off = row * ROPE_ROW_F32_BYTES;
                            dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                &self.rope[c_off..c_off + ROPE_ROW_F32_BYTES],
                            ));
                        }
                    }
                    self.ctx.flush_cache(ptr, take)?;
                }
            }
            if let Some((ptr, sz)) = self.slots.q_sin {
                let take = write_len.min(sz);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                    for off in 0..n_rope {
                        let base = (off as usize) * 64;
                        if base + 64 <= take {
                            let row = ((pos + off.min(q - 1)).max(0) as usize) % ROPE_POSITIONS;
                            let s_off = ROPE_HALF_BYTES + row * ROPE_ROW_F32_BYTES;
                            dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                &self.rope[s_off..s_off + ROPE_ROW_F32_BYTES],
                            ));
                        }
                    }
                    self.ctx.flush_cache(ptr, take)?;
                }
            }
        }
        Ok(())
    }

    fn read_draft_score0(&self) -> f32 {
        use tessera_gpukit::device::Device;
        let Some(&ptr) = self.dfl_out.get(5) else {
            return 0.0;
        };
        let _ = self.ctx.invalidate_cache(ptr, 4);
        if let Some(m) = self.ctx.mapped(ptr, 4) {
            let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), 4) };
            return f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        }
        0.0
    }

    fn read_draft_tokens(&mut self, anchor_tok: u32, mask_id: u32) -> [u32; 7] {
        use tessera_gpukit::device::Device;
        let mut out = [mask_id; 7];
        let (Some(dfl), Some(&id_ptr)) = (self.dfl_model.as_ref(), self.dfl_out.get(4)) else {
            return out;
        };
        let Some(id_sp) = dfl.outputs().get(4) else {
            return out;
        };
        let n_slots = 7usize;
        let top_k = if let Some(&k) = id_sp.shape.get(1).filter(|&&k| k > 0) {
            k as usize
        } else if id_sp.bytes >= (n_slots * 4) as u64 {
            (id_sp.bytes as usize) / (n_slots * 4)
        } else {
            16usize
        };
        let count = n_slots * top_k;
        let sz = count * 4;
        if (id_sp.bytes as usize) < sz {
            return out;
        }
        let _ = self.ctx.invalidate_cache(id_ptr, sz);
        let Some(id_m) = self.ctx.mapped(id_ptr, sz) else {
            return out;
        };
        let ids_raw = unsafe { std::slice::from_raw_parts(id_m.as_ptr(), sz) };
        self.dfl_cands_buf.clear();
        for c in ids_raw.as_chunks::<4>().0 {
            self.dfl_cands_buf.push(i32::from_le_bytes(*c));
        }
        let has_scores = if let Some(&sp) = self.dfl_out.get(5) {
            let _ = self.ctx.invalidate_cache(sp, sz);
            if let Some(m) = self.ctx.mapped(sp, sz) {
                let raw = unsafe { std::slice::from_raw_parts(m.as_ptr(), sz) };
                self.dfl_scores_buf.clear();
                for c in raw.as_chunks::<4>().0 {
                    self.dfl_scores_buf.push(f32::from_le_bytes(*c));
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if let (Some(sel), true, Some(&proj_ptr), Some(proj_sp)) = (
            self.dfl_selector.as_ref(),
            has_scores,
            self.dfl_out.get(3),
            dfl.outputs().get(3),
        ) {
            let proj_bytes = proj_sp.bytes as usize;
            if proj_bytes >= n_slots * sel.rank() * 4 && proj_bytes.is_multiple_of(4) {
                let _ = self.ctx.invalidate_cache(proj_ptr, proj_bytes);
                if let Some(pm) = self.ctx.mapped(proj_ptr, proj_bytes) {
                    let raw = unsafe { std::slice::from_raw_parts(pm.as_ptr(), proj_bytes) };
                    self.dfl_proj_buf.clear();
                    for c in raw.as_chunks::<4>().0 {
                        self.dfl_proj_buf.push(f32::from_le_bytes(*c));
                    }
                    match sel.select_chain(
                        anchor_tok,
                        &self.dfl_proj_buf,
                        &self.dfl_cands_buf,
                        &self.dfl_scores_buf,
                        n_slots,
                        top_k,
                        mask_id,
                    ) {
                        Ok(chosen) => {
                            out.copy_from_slice(&chosen[..n_slots]);
                            return out;
                        }
                        Err(err) => {
                            eprintln!("  [warn] dflash selector error: {err}; falling back");
                        }
                    }
                }
            }
        }
        let scores_slice = has_scores.then_some(self.dfl_scores_buf.as_slice());
        if let Ok(chosen) = select_argmax(
            &self.dfl_cands_buf,
            scores_slice,
            n_slots,
            top_k,
            TOKEN_EMBD_VOCAB as usize,
            mask_id,
        ) {
            out.copy_from_slice(&chosen[..n_slots]);
        }
        out
    }

    fn run_dflash_draft(
        &mut self,
        inj_pos: i32,
        inj_len: usize,
        anchor_tok: u32,
        mask_id: u32,
    ) -> Result<[u32; 7], Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let Some(ref dfl) = self.dfl_model else {
            return Ok([mask_id; 7]);
        };
        if self.dfl_in.len() >= 9 {
            // [00] feats: transpose [5, 8, 2048] -> [8, 10240] bf16
            if let Some((fp, fsz)) = self.slots.feat_rows_out {
                let _ = self.ctx.invalidate_cache(fp, fsz);
                let dst_ptr = self.dfl_in[0];
                let dst_sz = 8 * 10240 * 2;
                if fsz >= dst_sz
                    && let (Some(sm), Some(dm)) = (
                        self.ctx.mapped(fp, dst_sz),
                        self.ctx.mapped(dst_ptr, dst_sz),
                    )
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), dst_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let row_bytes = 2048 * 2;
                    let valid_r = inj_len.clamp(1, 8);
                    for l in 0..5usize {
                        for r in 0..8usize {
                            let d_off = (r * 5 + l) * row_bytes;
                            if r < valid_r {
                                let s_off = (l * 8 + r) * row_bytes;
                                dst[d_off..d_off + row_bytes]
                                    .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            } else {
                                dst[d_off..d_off + row_bytes].fill(0);
                            }
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [01] emb: BF16 embeddings for [newly_accepted_anchor, MASK x 7]
            if let Some(ref file) = self.gguf_file {
                use std::os::unix::fs::FileExt;
                let dst_ptr = self.dfl_in[1];
                let dst_sz = 8 * 2048 * 2;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let mut draft_emb = [mask_id; 8];
                    draft_emb[0] = anchor_tok;
                    for (r, &tid) in draft_emb.iter().enumerate() {
                        let clamped = u64::from(tid).min(TOKEN_EMBD_VOCAB - 1);
                        let off = r * (TOKEN_EMBD_ROW_BYTES as usize);
                        let _ = file.read_exact_at(
                            &mut dst[off..off + TOKEN_EMBD_ROW_BYTES as usize],
                            TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
                        );
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [02] bias: [8, 2064] f32 with Mask::Back(2047) sliding-window eviction
            {
                let dst_ptr = self.dfl_in[2];
                let dst_sz = 8 * 2064 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let neg = (-1.0e4f32).to_le_bytes();
                    let zero = 0.0f32.to_le_bytes();
                    let inj_u = inj_pos.max(0) as usize;
                    let inj_valid = inj_len.clamp(1, 8);
                    let ring_full = inj_u >= 2048;
                    let ring_head = inj_u % 2048;
                    for r in 0..8usize {
                        let mask_oldest = inj_valid + r + 1;
                        let q_pos = inj_u + inj_valid + r;
                        for c in 0..2064usize {
                            let valid = if c < 2048 {
                                if ring_full {
                                    let age = (c + 2048 - ring_head) % 2048;
                                    age >= mask_oldest
                                } else {
                                    c < inj_u && q_pos - c < 2048
                                }
                            } else if c < 2056 {
                                c < 2048 + inj_valid
                            } else {
                                (c - 2056) <= r
                            };
                            let off = (r * 2064 + c) * 4;
                            dst[off..off + 4].copy_from_slice(if valid { &zero } else { &neg });
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [03..06] DFlash2 head_dim=128 RoPE (64 distinct freqs, theta=1e7)
            let pos_after = inj_pos + inj_len.clamp(1, 8) as i32;
            for (slot, (base_pos, is_sin)) in [
                (3usize, (inj_pos, false)),
                (4usize, (inj_pos, true)),
                (5usize, (pos_after, false)),
                (6usize, (pos_after, true)),
            ] {
                let dst_ptr = self.dfl_in[slot];
                let dst_sz = 8 * 64 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    for r in 0..8usize {
                        let p = (base_pos + r as i32).max(0) as f64;
                        let d_off = r * 64 * 4;
                        for i in 0..64usize {
                            let inv = 10_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
                            let angle = p * inv;
                            let val = (if is_sin { angle.sin() } else { angle.cos() }) as f32;
                            dst[d_off + i * 4..d_off + i * 4 + 4]
                                .copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    self.ctx.flush_cache(dst_ptr, dst_sz)?;
                }
            }
        }
        self.ctx.run_sync(dfl, &self.dfl_in, &self.dfl_out)?;
        // Copy accepted rows 0..inj_len with % 2048 ring wrap.
        if self.dfl_in.len() >= 9 && self.dfl_out.len() >= 2 {
            let n_rows = inj_len.clamp(1, 8);
            let row_bytes = 128 * 2;
            for (out_i, in_i) in [(0usize, 7usize), (1usize, 8usize)] {
                let s_ptr = self.dfl_out[out_i];
                let d_ptr = self.dfl_in[in_i];
                let s_sz = 5 * 2 * 8 * row_bytes;
                let d_sz = 5 * 2 * 2048 * row_bytes;
                self.ctx.invalidate_cache(s_ptr, s_sz)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(s_ptr, s_sz), self.ctx.mapped(d_ptr, d_sz))
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), s_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), d_sz) };
                    for r in 0..n_rows {
                        let win_pos = ((inj_pos + r as i32).max(0) as usize) % 2048;
                        for h in 0..10usize {
                            let s_off = (h * 8 + r) * row_bytes;
                            let d_off = (h * 2048 + win_pos) * row_bytes;
                            dst[d_off..d_off + row_bytes]
                                .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            self.ctx.flush_cache(d_ptr + d_off as u64, row_bytes)?;
                        }
                    }
                }
            }
        }
        if self.diag && inj_pos <= 6 {
            for (i, (&ptr, sp)) in self.dfl_out.iter().zip(dfl.outputs()).enumerate() {
                let take = (sp.bytes as usize).clamp(4, 64);
                let _ = self.ctx.invalidate_cache(ptr, take);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), take) };
                    let vals: Vec<i32> = s
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .take(8)
                        .map(|c| i32::from_le_bytes(*c))
                        .collect();
                    eprintln!("  [dfl_out {i:02}] i32={vals:?}");
                }
            }
        }
        Ok(self.read_draft_tokens(anchor_tok, mask_id))
    }

    fn prefill_batch(
        &mut self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        Ok(())
    }

    fn step_batch(
        &mut self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(f64, Vec<i32>), Box<dyn std::error::Error>> {
        use std::time::Instant;
        use tessera_gpukit::device::Device;

        let tok_id = *toks.first().unwrap_or(&0);
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        let t0 = Instant::now();
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        self.ctx
            .run_sync(&self.head_model, &self.head_in, &self.head_out)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if self.diag && pos == 0 && self.dflash {
            for (name, ptr, sz) in &self.ver_probe {
                let _ = self.ctx.invalidate_cache(*ptr, *sz);
                if let Some(m) = self.ctx.mapped(*ptr, *sz) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), *sz) };
                    let nz_bytes = s.iter().filter(|&&b| b != 0).count();
                    if nz_bytes > 0 {
                        eprintln!("  [probe pos=0] {name} bytes={sz} nz_bytes={nz_bytes}");
                    }
                }
            }
        }
        if self.diag && pos <= 6 {
            let mut in_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((in0, sz)) = self.slots.res_in {
                let mut raw = vec![0u8; sz];
                self.ctx.download(in0, &mut raw)?;
                in_stat = f32_stats(&raw);
            }
            let mut res_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some(&loop_out0) = self.loop_out.first() {
                let sz = self.loop_model.outputs()[0].bytes.max(64) as usize;
                self.ctx.invalidate_cache(loop_out0, sz)?;
                let mut raw = vec![0u8; sz];
                self.ctx.download(loop_out0, &mut raw)?;
                res_stat = f32_stats(&raw);
            }
            let mut gdn_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((gp, gsz)) = self.slots.gdn_state {
                let take = gsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(gp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(gp, &mut raw).is_ok() {
                    gdn_stat = f32_stats(&raw);
                }
            }
            let mut fold_nz = 0usize;
            if let Some((fp, fsz)) = self.slots.gdn_state_fold {
                let take = fsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(fp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(fp, &mut raw).is_ok() {
                    fold_nz = f32_stats(&raw).3;
                }
            }
            let mut conv_nz = 0usize;
            if let Some((cp, csz)) = self.slots.gdn_conv {
                let take = csz.min(256 * 1024);
                let _ = self.ctx.invalidate_cache(cp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(cp, &mut raw).is_ok() {
                    conv_nz = f32_stats(&raw).3;
                }
            }
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            eprintln!(
                "  [diag] pos={pos} kv_len={kv_len} tok={tok_id} active={active} res_in=({:.3},{:.3},nan={},nz={}) res_out=({:.3},{:.3},nan={},nz={}) gdn=({:.3},{:.3},nan={},nz={}) fold_nz={fold_nz} conv_nz={conv_nz}",
                in_stat.0,
                in_stat.1,
                in_stat.2,
                in_stat.3,
                res_stat.0,
                res_stat.1,
                res_stat.2,
                res_stat.3,
                gdn_stat.0,
                gdn_stat.1,
                gdn_stat.2,
                gdn_stat.3
            );
        }

        let mut argmaxes = Vec::new();
        if let Some(&out0) = self.head_out.first() {
            let inv_sz = head_read_bytes(self.head_out_kind).max(64);
            self.ctx.invalidate_cache(out0, inv_sz)?;
            let mapped = self.ctx.mapped(out0, inv_sz).ok_or("head_out unmapped")?;
            let raw = unsafe { std::slice::from_raw_parts(mapped.as_ptr(), inv_sz) };
            argmaxes = decode_head(self.head_out_kind, raw)?;
            if self.diag && pos <= 6 {
                match self.head_out_kind {
                    HeadOutput::LogitsF32 { vocab, .. } => {
                        let st = f32_stats(&raw[..vocab * 4]);
                        eprintln!(
                            "  [diag] pos={pos} q={} logits=(min={:.4},max={:.4},nan={},nz={}) argmax={}",
                            toks.len(),
                            st.0,
                            st.1,
                            st.2,
                            st.3,
                            argmaxes.first().copied().unwrap_or(0)
                        );
                    }
                    HeadOutput::TokenIds { .. } | HeadOutput::LogitsBf16 { .. } => {
                        eprintln!(
                            "  [diag] pos={pos} q={} head_out={:?} ids={:?}",
                            toks.len(),
                            self.head_out_kind,
                            argmaxes
                        );
                    }
                }
            }
        }
        if argmaxes.is_empty() {
            argmaxes.push(0);
        }
        Ok((elapsed_ms, argmaxes))
    }

    fn step(
        &mut self,
        pos: i32,
        kv_len: i32,
        tok_id: u32,
        history: &[u32],
    ) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        let prev = if pos > 0 { 1 } else { 0 };
        let (ms, v) = self.step_batch(pos, kv_len, &[tok_id], history, prev)?;
        Ok((ms, v[0]))
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f32_stats(raw: &[u8]) -> (f32, f32, usize, usize) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut nan = 0usize;
    let mut nz = 0usize;
    for c in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*c);
        if v.is_nan() {
            nan += 1;
        } else {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            if v != 0.0 {
                nz += 1;
            }
        }
    }
    (mn, mx, nan, nz)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn load_pack_banks(
    json_path: &std::path::Path,
    default_bin: &str,
) -> Result<
    (
        serde_json::Value,
        std::collections::HashMap<String, BankMeta>,
    ),
    Box<dyn std::error::Error>,
> {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let base_dir = json_path.parent().unwrap_or(Path::new("."));
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or(default_bin);
    let mut map = HashMap::new();
    if let Some(obj) = val
        .get("banks")
        .or_else(|| val.get("tensors"))
        .and_then(|v| v.as_object())
    {
        for (name, entry) in obj {
            let rel = entry
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(default_file);
            let raw_path = PathBuf::from(rel);
            let path = if raw_path.is_absolute() {
                raw_path
            } else {
                base_dir.join(raw_path)
            };
            let offset = entry
                .get("off")
                .or_else(|| entry.get("offset"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("missing off for bank {name} in {}", json_path.display()))?;
            let bytes = entry
                .get("bytes")
                .or_else(|| entry.get("nbytes"))
                .or_else(|| entry.get("size"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    format!("missing bytes for bank {name} in {}", json_path.display())
                })?;
            if bytes > 0 {
                map.insert(
                    name.clone(),
                    BankMeta {
                        path,
                        offset,
                        bytes,
                    },
                );
            }
        }
    }
    Ok((val, map))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn discover_ver_pack(
    explicit: Option<&std::path::Path>,
    ver_head: Option<&std::path::Path>,
    kdir: &std::path::Path,
) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let head_path = ver_head?;
    let dir = head_path.parent()?;
    let stem = head_path.file_stem()?.to_string_lossy();
    let kdir_banks = kdir.join("qwen4exp-banks.json");
    let candidates = [
        dir.join(format!("{stem}.json")),
        dir.join(format!("{stem}_pack.json")),
        dir.join("ver_head_pack.json"),
        dir.join("qwen4exp-banks.json"),
    ];
    for cand in candidates {
        if cand.exists() && cand != kdir_banks {
            return Some(cand);
        }
    }
    None
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn alloc_stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut CmmPool<'_>,
    name: &str,
    meta: &BankMeta,
    alloc_bytes: usize,
) -> Result<u64, Box<dyn std::error::Error>> {
    use tessera_gpukit::device::Device;
    if !meta.path.exists() {
        return Err(format!(
            "bank tensor {name} backing file missing: {}",
            meta.path.display()
        )
        .into());
    }
    let ptr = pool.alloc_cached(alloc_bytes)?;
    let raw_bytes = meta.bytes as usize;
    if raw_bytes < alloc_bytes {
        ctx.zero(ptr, alloc_bytes)?;
    }
    stream_bank(ctx, &meta.path, meta.offset, raw_bytes, ptr)?;
    if raw_bytes < alloc_bytes {
        ctx.flush_cache(ptr, alloc_bytes)?;
    }
    Ok(ptr)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use tessera_gpukit::device::Device;

    let mapped = ctx.mapped(dst_ptr, bytes).ok_or("mapped pointer missing")?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let chunk_cap = 64usize * 1024 * 1024;
    let mut done = 0usize;
    while done < bytes {
        let step = (bytes - done).min(chunk_cap);
        let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr().add(done), step) };
        file.read_exact(slice)?;
        done += step;
    }
    ctx.flush_cache(dst_ptr, bytes)?;
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn load_selector(
    explicit: Option<&std::path::Path>,
    pack_val: Option<&serde_json::Value>,
    pack_dir: &std::path::Path,
    banks_dir: Option<&std::path::Path>,
    model_rank: Option<usize>,
) -> Result<Option<Selector>, Box<dyn std::error::Error>> {
    use std::path::PathBuf;

    let sel_meta = pack_val.and_then(|v| v.get("selector"));
    let meta_rank = sel_meta
        .and_then(|s| s.get("rank"))
        .and_then(|v| v.as_u64())
        .map(|r| r as usize);
    let meta_order = if let Some(arr) = sel_meta
        .and_then(|s| s.get("order"))
        .and_then(|v| v.as_array())
    {
        if arr.len() != 2 {
            return Err("selector order in dflash_pack.json must have 2 entries".into());
        }
        let a = arr[0].as_str().ok_or("selector order[0] must be string")?;
        let b = arr[1].as_str().ok_or("selector order[1] must be string")?;
        parse_order(a, b)?
    } else {
        CodebookOrder::PredFirst
    };

    let target: Option<(PathBuf, u64, Option<usize>, usize, CodebookOrder, &str)> =
        if let Some(path) = explicit {
            let rank = meta_rank
                .or(model_rank)
                .ok_or("cannot determine selector rank for --dflash-selector")?;
            Some((path.to_path_buf(), 0, None, rank, meta_order, ""))
        } else if let Some(meta) = sel_meta
            && let Some(raw_file) = meta.get("file").and_then(|v| v.as_str())
        {
            if let Some(dt) = meta.get("dtype").and_then(|v| v.as_str())
                && dt != "f16"
            {
                return Err(format!("unsupported selector dtype {dt} (expected f16)").into());
            }
            let p = PathBuf::from(raw_file);
            let resolved = if p.is_absolute() {
                p
            } else if pack_dir.join(&p).exists() {
                pack_dir.join(&p)
            } else if let Some(bdir) = banks_dir
                && bdir.join(&p).exists()
            {
                bdir.join(&p)
            } else {
                pack_dir.join(&p)
            };
            if !resolved.exists() {
                eprintln!(
                    "  [init] dflash_selector missing at {}, falling back to dfl_out[05] argmax",
                    resolved.display()
                );
                return Ok(None);
            }
            let off = meta.get("off").and_then(|v| v.as_u64()).unwrap_or(0);
            let rows = meta
                .get("rows")
                .and_then(|v| v.as_u64())
                .map(|r| r as usize);
            let rank = meta_rank
                .or(model_rank)
                .ok_or("missing selector rank in dflash_pack.json")?;
            Some((resolved, off, rows, rank, meta_order, ""))
        } else {
            let mut found = None;
            for dir in banks_dir.into_iter().chain(std::iter::once(pack_dir)) {
                let candidate = dir.join("dflash2-selector-f16.bin");
                if candidate.exists() {
                    let rank = model_rank
                        .ok_or("cannot determine selector rank from dfl_step output[03] shape")?;
                    found = Some((
                        candidate,
                        0,
                        None,
                        rank,
                        CodebookOrder::PredFirst,
                        " auto-discovered",
                    ));
                    break;
                }
            }
            found
        };

    let Some((path, off, rows, rank, order, tag)) = target else {
        eprintln!("  [init] dflash_selector not found, falling back to dfl_out[05] argmax");
        return Ok(None);
    };
    let sel = Selector::from_file(&path, off, rows, rank, order)?;
    if let Some(mr) = model_rank
        && sel.rank() != mr
    {
        return Err(format!(
            "selector rank {} does not match model output[03] rank {mr}",
            sel.rank()
        )
        .into());
    }
    eprintln!(
        "  [init] dflash_selector{tag}={} rows={} rank={} order={:?}",
        path.display(),
        sel.vocab(),
        sel.rank(),
        sel.order()
    );
    Ok(Some(sel))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn manifest_names(manifest: &serde_json::Value, key: &str) -> Vec<String> {
    manifest["kernels"][key]["in"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_http_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err("connection closed before headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err("request headers too large".into());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn write_http(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const IM_START_ID: u32 = 248_045;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const IM_END_ID: u32 = 248_046;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const THINK_START_ID: u32 = 248_068;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const THINK_END_ID: u32 = 248_069;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn encode_chat_prompt(req: &serde_json::Value, vocab: &Vocab) -> Vec<u32> {
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        let mut out = Vec::new();
        for msg in arr {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            out.push(IM_START_ID);
            out.extend(vocab.encode(&format!("{role}\n{content}")));
            out.push(IM_END_ID);
            out.extend(vocab.encode("\n"));
        }
        out.push(IM_START_ID);
        out.extend(vocab.encode("assistant\n"));
        out.push(THINK_START_ID);
        out.extend(vocab.encode("\n\n"));
        out.push(THINK_END_ID);
        out.extend(vocab.encode("\n\n"));
        return out;
    }
    let raw = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    vocab.encode(raw)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct ChatStats {
    n_gen: usize,
    round_ms: f64,
    tps: f64,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn send_error_json(stream: &mut std::net::TcpStream, headers_sent: bool, message: &str) {
    use std::io::Write;
    let payload = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error"
        }
    })
    .to_string();
    if headers_sent {
        let _ = stream.write_all(format!("data: {payload}\n\ndata: [DONE]\n\n").as_bytes());
        let _ = stream.flush();
    } else {
        let _ = write_http(
            stream,
            "500 Internal Server Error",
            "application/json",
            &payload,
        );
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn handle_chat(
    engine: &mut Engine,
    vocab: &Vocab,
    stream: &mut std::net::TcpStream,
    body: &[u8],
    prefill_chunk: usize,
    headers_sent: &mut bool,
) -> Result<ChatStats, Box<dyn std::error::Error>> {
    use std::io::Write;
    use std::time::Instant;

    let req: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .max(1) as usize;
    let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let prompt_ids = encode_chat_prompt(&req, vocab);
    let vocab_size = vocab.len();
    let dflash = engine.dflash;
    let mode = if dflash { "dflash" } else { "decode" };

    engine.reset_state()?;
    let mut pos = 0i32;
    let mut cur_tok = BOS_TOKEN_ID;
    let step_inc = if dflash { 8i32 } else { 1i32 };
    let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens);

    const MASK_TOKEN_ID: u32 = 248_077;
    let mut prev_accepted = 0usize;
    let mut next_draft = [MASK_TOKEN_ID; 7];
    let t_prefill = Instant::now();
    if prompt_ids.len() > 1 {
        let pre = &prompt_ids[..prompt_ids.len() - 1];
        cur_tok = *prompt_ids.last().unwrap_or(&BOS_TOKEN_ID);
        if dflash {
            let n_chunks = pre.len().div_ceil(prefill_chunk);
            for (ci, chunk) in pre.chunks(prefill_chunk).enumerate() {
                let is_last = ci + 1 == n_chunks;
                history.extend_from_slice(chunk);
                let q = chunk.len();
                engine.prefill_batch(pos, pos + q as i32, chunk, &history, prev_accepted)?;
                engine.commit_verify_state(pos, q)?;
                let anchor = if is_last {
                    cur_tok
                } else {
                    *chunk.last().unwrap_or(&BOS_TOKEN_ID)
                };
                let draft = engine.run_dflash_draft(pos, q, anchor, MASK_TOKEN_ID)?;
                if is_last {
                    next_draft = draft;
                }
                pos += q as i32;
                prev_accepted = q;
            }
        } else {
            // Skip dec_head and logits scan on non-final prompt tokens.
            for &pt in pre {
                history.push(pt);
                engine.prefill_batch(pos, pos + 1, &[pt], &history, prev_accepted)?;
                pos += 1;
                prev_accepted = 1;
            }
        }
    } else if let Some(&first) = prompt_ids.first() {
        cur_tok = first;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    if stream_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.flush();
        *headers_sent = true;
    }

    let t_decode_wall = Instant::now();
    let mut total_ms = 0.0f64;
    let mut ids = Vec::with_capacity(max_tokens);
    let mut stream_buf = Vec::new();
    let mut hit_eos = false;
    let mut client_closed = false;
    let mut round_idx = 0usize;
    while ids.len() < max_tokens && !hit_eos && !client_closed {
        let (ms, accepted_toks) = if dflash {
            let mut draft = [MASK_TOKEN_ID; 8];
            draft[0] = cur_tok;
            draft[1..8].copy_from_slice(&next_draft);
            for &dt in &draft {
                history.push(dt);
            }
            let (ms, verify_ids) =
                engine.step_batch(pos, pos + 1, &draft, &history, prev_accepted)?;
            history.truncate(history.len().saturating_sub(8));
            let mut accepted = Vec::with_capacity(8);
            let first = verify_ids[0].max(0) as u32;
            accepted.push(first);
            for k in 1..verify_ids.len().min(8) {
                if draft[k] == verify_ids[k - 1].max(0) as u32 {
                    accepted.push(verify_ids[k].max(0) as u32);
                } else {
                    break;
                }
            }
            let n_acc = accepted.len();
            let new_anchor = accepted[n_acc - 1];
            prev_accepted = n_acc;
            engine.commit_verify_state(pos, n_acc)?;
            let t_dfl = Instant::now();
            next_draft = engine.run_dflash_draft(pos, n_acc, new_anchor, MASK_TOKEN_ID)?;
            let ms = ms + t_dfl.elapsed().as_secs_f64() * 1e3;
            if engine.dflash_trace {
                let s0 = engine.read_draft_score0();
                let v4: Vec<i32> = verify_ids.iter().copied().take(4).collect();
                let d4: &[u32] = &draft[..4];
                eprintln!(
                    "  [trace] round={round_idx} pos={pos} acc={n_acc}/8 tok={new_anchor} score={s0:.2} ver={v4:?} draft={d4:?}"
                );
            } else if round_idx <= 3 {
                eprintln!("  [dflash] round={round_idx} draft={draft:?} ver={verify_ids:?}");
            }
            eprintln!("  [dflash] round={round_idx} pos={pos} accepted={n_acc}/8 ms={ms:.2}");
            round_idx += 1;
            (ms, accepted)
        } else {
            history.push(cur_tok);
            let (ms, next_id) = engine.step(pos, pos + 1, cur_tok, &history)?;
            (ms, vec![next_id.max(0) as u32])
        };
        total_ms += ms;
        let n_acc = accepted_toks.len();
        for (idx, next_u) in accepted_toks.into_iter().enumerate() {
            if ids.len() >= max_tokens {
                break;
            }
            if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                hit_eos = true;
                break;
            }
            if dflash {
                if idx == 0 {
                    history.push(cur_tok);
                }
                if idx + 1 < n_acc {
                    history.push(next_u);
                }
            }
            ids.push(next_u);
            if stream_mode {
                let piece = if vocab_size > 0 {
                    vocab.decode_bytes(next_u, &mut stream_buf);
                    drain_utf8(&mut stream_buf)
                } else {
                    format!(" {next_u}")
                };
                if !piece.is_empty() {
                    let chunk = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                    })
                    .to_string();
                    if stream
                        .write_all(format!("data: {chunk}\n\n").as_bytes())
                        .is_err()
                    {
                        client_closed = true;
                        break;
                    }
                    let _ = stream.flush();
                }
            }
            cur_tok = next_u;
        }
        pos += if dflash { n_acc as i32 } else { step_inc };
    }

    let wall_ms = t_decode_wall.elapsed().as_secs_f64() * 1e3;
    let n_gen = ids.len();
    let denom = n_gen.max(1) as f64;
    let round_ms = total_ms / denom;
    let tps = denom * 1e3 / total_ms.max(0.001);
    let wall_tps = denom * 1e3 / wall_ms.max(0.001);
    let wall_ms_per_tok = wall_ms / denom;
    let reason = finish_reason(hit_eos);
    eprintln!(
        "  [wall] mode={mode} prompt={} prefill_ms={prefill_ms:.2} gen={n_gen} finish={reason} wall_ms={wall_ms:.2} tok/s={wall_tps:.2} ms/tok={wall_ms_per_tok:.2} npu_ms={total_ms:.2} npu_tok/s={tps:.2}",
        prompt_ids.len()
    );

    if stream_mode {
        if !client_closed {
            if !stream_buf.is_empty() {
                let tail = String::from_utf8_lossy(&stream_buf).into_owned();
                let chunk = serde_json::json!({
                    "id": "chatcmpl-ax8860",
                    "object": "chat.completion.chunk",
                    "model": "qwen4-35b-a3b-nvfp4",
                    "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                })
                .to_string();
                let _ = stream.write_all(format!("data: {chunk}\n\n").as_bytes());
            }
            let done_chunk = serde_json::json!({
                "id": "chatcmpl-ax8860",
                "object": "chat.completion.chunk",
                "model": "qwen4-35b-a3b-nvfp4",
                "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
            })
            .to_string();
            let _ = stream.write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
            let _ = stream.flush();
        }
    } else {
        let text = if vocab_size > 0 {
            vocab.decode(&ids)
        } else {
            format!(
                "ax8860:{mode}:tokens={n_gen}:last_id={}",
                ids.last().copied().unwrap_or(0)
            )
        };
        let resp = serde_json::json!({
            "id": "chatcmpl-ax8860",
            "object": "chat.completion",
            "model": "qwen4-35b-a3b-nvfp4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
            "token_ids": ids,
            "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
            "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
        })
        .to_string();
        let _ = write_http(stream, "200 OK", "application/json", &resp);
    }
    Ok(ChatStats {
        n_gen,
        round_ms,
        tps,
    })
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut host = "127.0.0.1".to_string();
    let mut port = 18190u16;
    let mut kdir = PathBuf::from("/mnt/models/release_35b_v2_1228/kdir");
    let mut gguf_arg = PathBuf::from("/mnt/models/deploy_1223/35b/1m/Qwen4-35B-A3B-NVFP4.gguf");
    let mut dflash = false;
    let mut state_active_zero = false;
    let mut diag = false;
    let mut dflash_trace = false;
    let mut swap_gdn_rec = false;
    let mut prefill_chunk = 1usize;
    let mut ple_cache_entries = DEFAULT_PLE_CACHE;
    let mut dfl_axmodel =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dfl_step_fused_mxfp8.axmodel");
    let mut dfl_axmodel_explicit = false;
    let mut dflash_pack =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dflash_pack.json");
    let mut dflash_pack_explicit = false;
    let mut dflash_selector_arg: Option<PathBuf> = None;
    let mut ver_head_axmodel: Option<PathBuf> = None;
    let mut ver_head_pack: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => host = args.next().ok_or("missing value for --host")?,
            "--port" => port = args.next().ok_or("missing value for --port")?.parse()?,
            "--kdir" => kdir = PathBuf::from(args.next().ok_or("missing value for --kdir")?),
            "--gguf" => gguf_arg = PathBuf::from(args.next().ok_or("missing value for --gguf")?),
            "--dflash" => dflash = true,
            "--state-active-zero" => state_active_zero = true,
            "--diag" => diag = true,
            "--dflash-trace" => dflash_trace = true,
            "--swap-gdn-rec" => swap_gdn_rec = true,
            "--prefill-chunk" => {
                prefill_chunk = args
                    .next()
                    .ok_or("missing value for --prefill-chunk")?
                    .parse::<usize>()?
                    .clamp(1, 8);
            }
            "--ple-cache-entries" => {
                ple_cache_entries = args
                    .next()
                    .ok_or("missing value for --ple-cache-entries")?
                    .parse::<usize>()?;
            }
            "--dfl-axmodel" => {
                dfl_axmodel = PathBuf::from(args.next().ok_or("missing value for --dfl-axmodel")?);
                dfl_axmodel_explicit = true;
            }
            "--dflash-pack" => {
                dflash_pack = PathBuf::from(args.next().ok_or("missing value for --dflash-pack")?);
                dflash_pack_explicit = true;
            }
            "--dflash-selector" => {
                dflash_selector_arg = Some(PathBuf::from(
                    args.next().ok_or("missing value for --dflash-selector")?,
                ))
            }
            "--dfl-inject-axmodel" => {
                let _ = args
                    .next()
                    .ok_or("missing value for --dfl-inject-axmodel")?;
            }
            "--ver-head-axmodel" => {
                ver_head_axmodel = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-axmodel")?,
                ))
            }
            "--ver-head-pack" => {
                ver_head_pack = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-pack")?,
                ))
            }
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    if dfl_axmodel_explicit
        && !dflash_pack_explicit
        && let Some(dir) = dfl_axmodel.parent()
    {
        let sidecar = dir.join("dflash_pack.json");
        if sidecar.exists() {
            dflash_pack = sidecar;
        }
    }

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(kdir.join("manifest.json"))?)?;
    let (_, banks) = load_pack_banks(&kdir.join("qwen4exp-banks.json"), "qwen4exp-banks.bin")?;
    if banks.is_empty() {
        return Err("missing banks object in qwen4exp-banks.json".into());
    }
    let ver_pack_banks: HashMap<String, BankMeta> = if let Some(pack_path) =
        discover_ver_pack(ver_head_pack.as_deref(), ver_head_axmodel.as_deref(), &kdir)
    {
        let (_, map) = load_pack_banks(&pack_path, "qwen4exp-banks.bin")?;
        eprintln!(
            "  [init] ver_head_pack={} entries={}",
            pack_path.display(),
            map.len()
        );
        map
    } else {
        HashMap::new()
    };
    let rope_path = kdir.join("rope.bin");
    let rope = if rope_path.exists() {
        fs::read(&rope_path)?
    } else {
        Vec::new()
    };
    let gguf_path = gguf_arg.exists().then_some(gguf_arg);
    let vocab = if let Some(ref p) = gguf_path {
        Vocab::from_gguf(p)?
    } else {
        Vocab::empty()
    };
    let has_gguf = gguf_path.is_some();
    let vocab_size = vocab.len();
    let ple = PleConfig::from_json(&kdir.join("qwen4exp.json"));
    let has_ple = ple.is_some();

    let ctx_ref: &'static Context = Box::leak(Box::new(Context::new(0)?));
    let mut pool = CmmPool::new(ctx_ref);
    let mut shared: HashMap<String, (u64, usize)> = HashMap::new();
    let mut slots = StepSlots {
        res_in: None,
        ple_embd: None,
        state_active: None,
        positions: None,
        prefix: None,
        kv_length: None,
        query_count: None,
        valid_tokens: None,
        q_cos: None,
        q_sin: None,
        gdn_state: None,
        gdn_state_fold: None,
        gdn_state_idx: None,
        gdn_state_fold_idx: None,
        gdn_accept: None,
        gdn_conv: None,
        ple_state: None,
        gdn_state_sel: None,
        gdn_conv_sel: None,
        qsa_raw_tail: None,
        qsa_tail_rows_out: None,
        cos_block_base: None,
        index_cos: None,
        index_sin: None,
        ple_tmp: None,
        feat_out: None,
        feat_rows_out: None,
        ple_state_rows_out: None,
        gdn_conv_rows: [None; 8],
        gdn_rec_in: None,
        gdn_rec_out: None,
        gdn_rec_in_idx: None,
        gdn_rec_out_idx: None,
        cache_location: None,
    };

    let t_load = Instant::now();
    let (loop_file, loop_key) = if dflash {
        ("verify8_loop40_1m.axmodel", "ver_loop40")
    } else {
        ("dec_loop40_1m.axmodel", "dec_loop40")
    };
    let loop_blob = fs::read(kdir.join(loop_file))?;
    let loop_model = ctx_ref.load_axmodel(&loop_blob)?;
    drop(loop_blob);
    let loop_names = manifest_names(&manifest, loop_key);
    let mut loop_in = Vec::with_capacity(loop_model.inputs().len());
    let mut ver_probe: Vec<(String, u64, usize)> = Vec::new();
    for (i, spec) in loop_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = loop_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = alloc_stream_bank(ctx_ref, &mut pool, name, b, bytes)?;
            shared.insert(name.to_string(), (ptr, b.bytes as usize));
            loop_in.push(ptr);
            continue;
        }
        let ptr = if bytes > 256 * 1024 * 1024 {
            let p = pool.alloc_uncached(bytes)?;
            let zero_len = if name == "qsa_index_cache" {
                bytes
            } else {
                bytes.min(256 * 1024 * 1024)
            };
            if let Some(m) = ctx_ref.mapped(p, zero_len) {
                unsafe { std::ptr::write_bytes(m.as_ptr(), 0, zero_len) };
                eprintln!(
                    "  [init] zeroed {name} {}/{bytes} bytes (uncached)",
                    zero_len
                );
            }
            p
        } else {
            let p = pool.alloc_cached(bytes)?;
            ctx_ref.zero(p, bytes)?;
            if name == "pages" {
                let n = (bytes / 4).min(4096);
                let mut pg = Vec::with_capacity(n * 4);
                for idx in 0..n {
                    pg.extend_from_slice(&(idx as i32).to_le_bytes());
                }
                ctx_ref.upload(p, &pg)?;
            }
            ctx_ref.flush_cache(p, bytes)?;
            if dflash {
                eprintln!(
                    "  [ver_in {i:02}] {name} bytes={bytes} shape={:?}",
                    spec.shape
                );
                if bytes <= 128 * 1024 * 1024 {
                    ver_probe.push((name.to_string(), p, bytes));
                }
            }
            match name {
                "res_in" => slots.res_in = Some((p, bytes)),
                "ple_embd" => slots.ple_embd = Some((p, bytes)),
                "state_active" => slots.state_active = Some((p, bytes)),
                "positions" => slots.positions = Some((p, bytes)),
                "prefix" => slots.prefix = Some((p, bytes)),
                "kv_length" => slots.kv_length = Some((p, bytes)),
                "query_count" => slots.query_count = Some((p, bytes)),
                "valid_tokens" => slots.valid_tokens = Some((p, bytes)),
                "q_cos" => slots.q_cos = Some((p, bytes)),
                "q_sin" => slots.q_sin = Some((p, bytes)),
                "gdn_state" => {
                    slots.gdn_state = Some((p, bytes));
                    slots.gdn_state_idx = Some(i);
                }
                "gdn_state_fold" => {
                    slots.gdn_state_fold = Some((p, bytes));
                    slots.gdn_state_fold_idx = Some(i);
                }
                "gdn_accept" => slots.gdn_accept = Some((p, bytes)),
                "gdn_conv" => slots.gdn_conv = Some((p, bytes)),
                "ple_state" => slots.ple_state = Some((p, bytes)),
                "gdn_state_sel" => slots.gdn_state_sel = Some((p, bytes)),
                "gdn_conv_sel" => slots.gdn_conv_sel = Some((p, bytes)),
                "qsa_raw_tail" => {
                    eprintln!("  [init] qsa_raw_tail bytes={bytes} shape={:?}", spec.shape);
                    slots.qsa_raw_tail = Some((p, bytes));
                }
                "qsa_tail_rows_out" => {
                    eprintln!(
                        "  [init] qsa_tail_rows_out bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.qsa_tail_rows_out = Some((p, bytes));
                }
                "cos_block_base" => {
                    eprintln!(
                        "  [init] cos_block_base bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.cos_block_base = Some((p, bytes));
                }
                "index_cos" => {
                    eprintln!("  [init] index_cos bytes={bytes} shape={:?}", spec.shape);
                    slots.index_cos = Some((p, bytes));
                }
                "index_sin" => {
                    eprintln!("  [init] index_sin bytes={bytes} shape={:?}", spec.shape);
                    slots.index_sin = Some((p, bytes));
                }
                "ple_tmp" => slots.ple_tmp = Some((p, bytes)),
                "feat_out" => slots.feat_out = Some((p, bytes)),
                "feat_rows_out" => slots.feat_rows_out = Some((p, bytes)),
                "ple_state_rows_out" => slots.ple_state_rows_out = Some((p, bytes)),
                "gdn_rec_in" => {
                    slots.gdn_rec_in = Some((p, bytes));
                    slots.gdn_rec_in_idx = Some(i);
                }
                "gdn_rec_out" => {
                    slots.gdn_rec_out = Some((p, bytes));
                    slots.gdn_rec_out_idx = Some(i);
                }
                "gdn_conv_row0" => slots.gdn_conv_rows[0] = Some((p, bytes)),
                "gdn_conv_row1" => slots.gdn_conv_rows[1] = Some((p, bytes)),
                "gdn_conv_row2" => slots.gdn_conv_rows[2] = Some((p, bytes)),
                "gdn_conv_row3" => slots.gdn_conv_rows[3] = Some((p, bytes)),
                "gdn_conv_row4" => slots.gdn_conv_rows[4] = Some((p, bytes)),
                "gdn_conv_row5" => slots.gdn_conv_rows[5] = Some((p, bytes)),
                "gdn_conv_row6" => slots.gdn_conv_rows[6] = Some((p, bytes)),
                "gdn_conv_row7" => slots.gdn_conv_rows[7] = Some((p, bytes)),
                "cache_location" => {
                    eprintln!("  [init] cache_location bytes={bytes}");
                    slots.cache_location = Some((p, bytes));
                }
                _ => {}
            }
            p
        };
        loop_in.push(ptr);
    }
    let loop_out_sz = loop_model.outputs()[0].bytes.max(64) as usize;
    let loop_out0 = pool.alloc_cached(loop_out_sz)?;
    ctx_ref.zero(loop_out0, loop_out_sz)?;
    ctx_ref.flush_cache(loop_out0, loop_out_sz)?;
    let loop_out = vec![loop_out0];

    let head_path: PathBuf = if dflash {
        ver_head_axmodel.unwrap_or_else(|| kdir.join("verify8_head.axmodel"))
    } else {
        kdir.join("dec_head.axmodel")
    };
    let head_blob = fs::read(&head_path)?;
    let head_model = ctx_ref.load_axmodel(&head_blob)?;
    drop(head_blob);
    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    if dflash && head_model.inputs().len() == VER_HEAD_INPUTS.len() {
        let plan = plan_ver_head(
            head_model.inputs(),
            &shared,
            &ver_pack_banks,
            &banks,
            loop_out_sz,
        )?;
        for slot in plan {
            let ptr = match slot {
                HeadSlot::LoopOut => loop_out0,
                HeadSlot::Shared(ptr) => ptr,
                HeadSlot::Scratch(bytes) => {
                    let p = pool.alloc_cached(bytes)?;
                    ctx_ref.zero(p, bytes)?;
                    ctx_ref.flush_cache(p, bytes)?;
                    p
                }
                HeadSlot::Bank {
                    name,
                    meta,
                    alloc_bytes,
                } => {
                    let p = alloc_stream_bank(ctx_ref, &mut pool, &name, &meta, alloc_bytes)?;
                    shared.insert(name, (p, meta.bytes as usize));
                    p
                }
            };
            head_in.push(ptr);
        }
        eprintln!(
            "  [init] ver_head_2stage={} inputs={}",
            head_path.display(),
            head_in.len()
        );
    } else {
        let head_names = manifest_names(&manifest, if dflash { "ver_head" } else { "dec_head" });
        for (i, spec) in head_model.inputs().iter().enumerate() {
            let bytes = spec.bytes.max(64) as usize;
            if i == 0 && bytes <= loop_out_sz {
                head_in.push(loop_out0);
                continue;
            }
            let name = head_names.get(i).map(String::as_str).unwrap_or("");
            if let Some(&(ptr, _)) = shared.get(name) {
                head_in.push(ptr);
                continue;
            }
            if let Some(b) = ver_pack_banks.get(name).or_else(|| banks.get(name))
                && b.bytes as usize <= bytes
            {
                let ptr = alloc_stream_bank(ctx_ref, &mut pool, name, b, bytes)?;
                shared.insert(name.to_string(), (ptr, b.bytes as usize));
                head_in.push(ptr);
                continue;
            }
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            head_in.push(ptr);
        }
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
    }
    let head_out_kind = classify_head(
        head_model
            .outputs()
            .first()
            .ok_or("head_model has no outputs")?,
        dflash,
        TOKEN_EMBD_VOCAB as usize,
    )?;
    eprintln!("  [init] head_out={head_out_kind:?}");

    let mut dfl_model = None;
    let mut dfl_in = Vec::new();
    let mut dfl_out = Vec::new();
    let mut dfl_selector = None;
    if dflash {
        let pack_dir = dflash_pack.parent().unwrap_or(kdir.as_path());
        if dflash_pack_explicit && !dflash_pack.exists() {
            return Err(format!("missing --dflash-pack file: {}", dflash_pack.display()).into());
        }
        let (pack_val, dfl_pack_banks) = if dflash_pack.exists() {
            let (v, m) = load_pack_banks(&dflash_pack, "dflash2-banks-mxfp8.bin")?;
            (Some(v), m)
        } else {
            (None, HashMap::new())
        };
        let banks_dir = dfl_pack_banks.values().find_map(|e| {
            let name = e.path.file_name()?.to_string_lossy();
            if name.contains("dflash2-banks") {
                e.path.parent().map(PathBuf::from)
            } else {
                None
            }
        });
        let db = fs::read(&dfl_axmodel)?;
        let dm = ctx_ref.load_axmodel(&db)?;
        drop(db);
        let plan = plan_dfl_inputs(
            dm.inputs(),
            DFL_RUNTIME_INPUTS,
            &dfl_pack_banks,
            &ver_pack_banks,
            &shared,
            &banks,
        )?;
        let mut bound = 0usize;
        let mut reused = 0usize;
        for slot in plan {
            let ptr = match slot {
                DflSlot::Runtime(bytes) => {
                    if bytes > 256 * 1024 * 1024 {
                        pool.alloc_uncached(bytes)?
                    } else {
                        let p = pool.alloc_cached(bytes)?;
                        ctx_ref.zero(p, bytes)?;
                        ctx_ref.flush_cache(p, bytes)?;
                        p
                    }
                }
                DflSlot::Shared(ptr) => {
                    reused += 1;
                    ptr
                }
                DflSlot::Bank {
                    name,
                    meta,
                    alloc_bytes,
                } => {
                    bound += 1;
                    alloc_stream_bank(ctx_ref, &mut pool, &name, &meta, alloc_bytes)?
                }
            };
            dfl_in.push(ptr);
        }
        eprintln!(
            "  [init] dfl_model={} pack={} bound={bound} shared={reused} runtime={DFL_RUNTIME_INPUTS} inputs={}",
            dfl_axmodel.display(),
            dflash_pack.display(),
            dm.inputs().len()
        );
        for (i, sp) in dm.outputs().iter().enumerate() {
            let bytes = sp.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            eprintln!("  [dfl_out {i:02}] bytes={} shape={:?}", sp.bytes, sp.shape);
            dfl_out.push(ptr);
        }
        let model_rank = dm.outputs().get(3).and_then(|sp| {
            if sp.shape.len() >= 2 && sp.shape[1] > 0 {
                Some(sp.shape[1] as usize)
            } else if sp.bytes > 0 && (sp.bytes as usize).is_multiple_of(8 * 4) {
                Some((sp.bytes as usize) / (8 * 4))
            } else {
                None
            }
        });
        dfl_selector = load_selector(
            dflash_selector_arg.as_deref(),
            pack_val.as_ref(),
            pack_dir,
            banks_dir.as_deref(),
            model_rank,
        )?;
        dfl_model = Some(dm);
    }

    let has_selector = dfl_selector.is_some();
    let rope_bytes = rope.len();
    let gguf_file = gguf_path.as_ref().and_then(|p| fs::File::open(p).ok());
    let ple_heads = ple.as_ref().map_or(0, |p| p.offsets.len());
    let mut engine = Engine {
        ctx: ctx_ref.clone(),
        dflash,
        state_active_zero,
        diag,
        dflash_trace,
        swap_gdn_rec,
        rope,
        ple,
        ple_cache: PleCache::new(ple_cache_entries),
        ple_row_ids: Vec::with_capacity(ple_heads),
        gguf_file,
        slots,
        loop_model,
        loop_in,
        loop_out,
        head_model,
        head_in,
        head_out,
        head_out_kind,
        dfl_model,
        dfl_in,
        dfl_out,
        dfl_selector,
        dfl_cands_buf: Vec::new(),
        dfl_scores_buf: Vec::new(),
        dfl_proj_buf: Vec::new(),
        ver_probe,
        _pool: pool,
    };

    let mode = if dflash { "dflash" } else { "decode" };
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "ax8860_serve ready on http://{bind_addr} mode={mode} vocab={vocab_size} rope_bytes={rope_bytes} gguf_embd={has_gguf} ple={has_ple} ple_cache={ple_cache_entries} selector={has_selector} load={:.2}s",
        t_load.elapsed().as_secs_f64()
    );

    let mut req_total = 0u64;
    let mut tok_total = 0u64;
    let mut last_round_ms = 0.0f64;
    let mut last_tps = 0.0f64;

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let Ok((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let resp = format!(
                    "{{\"status\":\"ok\",\"backend\":\"ax8860\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"mode\":\"{mode}\",\"vocab\":{vocab_size},\"rope_bytes\":{rope_bytes},\"gguf_embd\":{has_gguf},\"selector\":{has_selector}}}"
                );
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("GET", "/v1/models") => {
                let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b-nvfp4\",\"object\":\"model\",\"owned_by\":\"tessera-ax8860\"}]}";
                let _ = write_http(&mut stream, "200 OK", "application/json", resp);
            }
            ("GET", "/metrics") => {
                let resp = format!(
                    "ax8860_requests_total {req_total}\nax8860_tokens_total {tok_total}\nax8860_last_round_ms {last_round_ms:.3}\nax8860_last_tok_per_sec {last_tps:.2}\nax8860_ple_cache_hits {}\nax8860_ple_cache_misses {}\nax8860_ple_cache_entries {}\n",
                    engine.ple_cache.hits(),
                    engine.ple_cache.misses(),
                    engine.ple_cache.len()
                );
                let _ = write_http(&mut stream, "200 OK", "text/plain", &resp);
            }
            ("POST", "/tokenize") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let text = req
                    .get("content")
                    .or_else(|| req.get("prompt"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let tokens = vocab.encode(text);
                let resp = serde_json::json!({ "tokens": tokens }).to_string();
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("POST", "/v1/chat/completions") => {
                let mut headers_sent = false;
                match handle_chat(
                    &mut engine,
                    &vocab,
                    &mut stream,
                    &body,
                    prefill_chunk,
                    &mut headers_sent,
                ) {
                    Ok(stats) => {
                        req_total += 1;
                        tok_total += stats.n_gen as u64;
                        last_round_ms = stats.round_ms;
                        last_tps = stats.tps;
                    }
                    Err(err) => {
                        eprintln!("  [error] /v1/chat/completions: {err}");
                        send_error_json(&mut stream, headers_sent, &err.to_string());
                    }
                }
            }
            _ => {
                let _ = write_http(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"not found\"}",
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
