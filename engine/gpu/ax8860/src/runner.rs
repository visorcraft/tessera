//! Shared bank, CMM pool, and timing helpers for AX8860P.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

/// Bank entry in a `qwen4exp-banks.json` manifest.
pub struct BankEntry {
    pub file: String,
    pub offset: u64,
    pub bytes: u64,
}

/// Loads a bank offset manifest from JSON.
pub fn load_bank_map(json_path: &Path) -> Result<HashMap<String, BankEntry>, Box<dyn Error>> {
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4exp-banks.bin")
        .to_string();
    let banks = val
        .get("banks")
        .and_then(|v| v.as_object())
        .ok_or("missing banks object in qwen4exp-banks.json")?;
    let mut map = HashMap::with_capacity(banks.len());
    for (name, entry) in banks {
        let file = entry
            .get("file")
            .and_then(|v| v.as_str())
            .unwrap_or(&default_file)
            .to_string();
        let offset = entry
            .get("off")
            .or_else(|| entry.get("offset"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing off for bank {name}"))?;
        let bytes = entry
            .get("bytes")
            .or_else(|| entry.get("nbytes"))
            .or_else(|| entry.get("size"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing bytes for bank {name}"))?;
        map.insert(
            name.clone(),
            BankEntry {
                file,
                offset,
                bytes,
            },
        );
    }
    Ok(map)
}

/// Microsecond timing summary for repeated NPU runs.
pub struct Timing {
    pub min_us: f64,
    pub med_us: f64,
    pub p95_us: f64,
    pub max_us: f64,
}

/// Runs warmup and timed iterations, returning latency percentiles in microseconds.
pub fn bench_sync<F>(warmup: usize, iters: usize, mut step: F) -> Result<Timing, Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
    for _ in 0..warmup {
        step()?;
    }
    let n = iters.max(1);
    let mut times_us = Vec::with_capacity(n);
    for _ in 0..n {
        let t0 = Instant::now();
        step()?;
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    Ok(Timing {
        min_us: times_us[0],
        med_us: times_us[times_us.len() / 2],
        p95_us: times_us[(times_us.len() * 95) / 100],
        max_us: times_us[times_us.len() - 1],
    })
}

/// Owned pool of AX8860P CMM allocations freed on drop.
#[cfg(feature = "ax8860")]
pub struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

#[cfg(feature = "ax8860")]
impl<'a> CmmPool<'a> {
    pub fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    pub fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    pub fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    pub fn alloc_zeroed(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.alloc_cached(bytes)?;
        self.ctx.zero(ptr, bytes)?;
        self.ctx.flush_cache(ptr, bytes)?;
        Ok(ptr)
    }
}

#[cfg(feature = "ax8860")]
impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

/// Frees all input and output CMM buffers.
#[cfg(feature = "ax8860")]
pub fn free_io(ctx: &tessera_gpukit::ax8860::Context, inputs: &[u64], outputs: &[u64]) {
    use tessera_gpukit::device::Device;
    for &ptr in inputs.iter().chain(outputs) {
        ctx.free(ptr);
    }
}

/// Streams `bytes` from `path` at `offset` into mapped CMM `dst_ptr`.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn Error>> {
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

/// Loads `path` and prints its input and output tensor specs.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn inspect_axmodel(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    let data = std::fs::read(path)?;
    let model = ctx.load_axmodel(&data)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.axmodel");
    println!(
        "AXMODEL {label} file_bytes={} inputs={} outputs={}",
        data.len(),
        model.inputs().len(),
        model.outputs().len()
    );
    for (i, spec) in model.inputs().iter().enumerate() {
        println!(
            "  in[{i:02}]  bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    for (i, spec) in model.outputs().iter().enumerate() {
        println!(
            "  out[{i:02}] bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    Ok(())
}
