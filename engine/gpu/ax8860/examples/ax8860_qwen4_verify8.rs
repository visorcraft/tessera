//! Benchmarks Qwen4 `verify8` spec-decode and inspects `dfl_step` IO specs.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_ax8860::runner::{CmmPool, inspect_axmodel, load_bank_map, stream_bank};

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn find_kernel_inputs(
    manifest: &serde_json::Value,
    candidates: &[&str],
) -> Result<(String, Vec<String>), Box<dyn std::error::Error>> {
    let kernels = manifest
        .get("kernels")
        .and_then(|v| v.as_object())
        .ok_or("missing kernels object in manifest.json")?;
    for &key in candidates {
        if let Some(k) = kernels.get(key) {
            let inputs = k
                .get("in")
                .or_else(|| k.get("inputs"))
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing inputs array for kernel {key}"))?;
            let mut out = Vec::with_capacity(inputs.len());
            for inp in inputs {
                out.push(
                    inp.get("name")
                        .and_then(|v| v.as_str())
                        .ok_or("input missing name")?
                        .to_string(),
                );
            }
            return Ok((key.to_string(), out));
        }
    }
    Err(format!("kernel missing from manifest: {candidates:?}").into())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut kdir: Option<String> = None;
    let mut iters = 10usize;
    let mut warmup = 2usize;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
            "--warmup" => warmup = args.next().ok_or("missing value for --warmup")?.parse()?,
            other if kdir.is_none() => kdir = Some(other.to_string()),
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }
    let kdir = kdir.ok_or("usage: ax8860_qwen4_verify8 <kdir> [--iters N] [--warmup W]")?;
    let root = Path::new(&kdir);

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let banks = load_bank_map(&root.join("qwen4exp-banks.json"))?;
    let (ver_key, ver_names) = find_kernel_inputs(&manifest, &["ver_loop40", "verify8_loop40_1m"])?;
    let (head_key, head_names) = find_kernel_inputs(&manifest, &["ver_head", "verify8_head"])?;

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let mut pool = CmmPool::new(&ctx);
    let mut shared_banks: HashMap<String, u64> = HashMap::new();

    let t_load = Instant::now();
    let ver_blob = fs::read(root.join("verify8_loop40_1m.axmodel"))?;
    let ver_model = ctx.load_axmodel(&ver_blob)?;
    drop(ver_blob);
    let head_blob = fs::read(root.join("verify8_head.axmodel"))?;
    let head_model = ctx.load_axmodel(&head_blob)?;
    drop(head_blob);

    let mut ver_in = Vec::with_capacity(ver_model.inputs().len());
    let mut bank_count = 0usize;
    let mut bank_bytes = 0u64;
    let mut cache_bytes = 0u64;
    for (i, spec) in ver_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = &ver_names[i];
        if let Some(bank) = banks.get(name) {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                &ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            shared_banks.insert(name.clone(), ptr);
            bank_count += 1;
            bank_bytes += bank.bytes;
            ver_in.push(ptr);
        } else {
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                pool.alloc_cached(bytes)?
            };
            if bytes <= 256 * 1024 * 1024 {
                ctx.zero(ptr, bytes)?;
                if name == "valid_tokens" || name == "query_count" {
                    ctx.upload(ptr, &8i32.to_le_bytes())?;
                } else if name == "kv_length" {
                    ctx.upload(ptr, &1i32.to_le_bytes())?;
                } else if name == "positions" {
                    let pos: Vec<u8> = (0i32..8).flat_map(|v| v.to_le_bytes()).collect();
                    let take = pos.len().min(bytes);
                    ctx.upload(ptr, &pos[..take])?;
                } else if name == "res_in" {
                    let mapped = ctx.mapped(ptr, bytes).ok_or("mapped pointer missing")?;
                    let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), bytes) };
                    for (j, slot) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *slot = (0.01f32 * (((j % 17) as f32) - 8.0)).to_le_bytes();
                    }
                }
                ctx.flush_cache(ptr, bytes)?;
            }
            cache_bytes += bytes as u64;
            ver_in.push(ptr);
        }
    }

    let ver_out0_sz = ver_model.outputs()[0].bytes.max(64) as usize;
    let ver_out0 = pool.alloc_cached(ver_out0_sz)?;
    ctx.zero(ver_out0, ver_out0_sz)?;
    ctx.flush_cache(ver_out0, ver_out0_sz)?;
    let ver_out = vec![ver_out0];

    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    for (i, spec) in head_model.inputs().iter().enumerate() {
        let name = &head_names[i];
        if i == 0 {
            head_in.push(ver_out0);
        } else if let Some(&ptr) = shared_banks.get(name) {
            head_in.push(ptr);
        } else if let Some(bank) = banks.get(name) {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                &ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            bank_count += 1;
            bank_bytes += bank.bytes;
            head_in.push(ptr);
        } else {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx.zero(ptr, bytes)?;
            ctx.flush_cache(ptr, bytes)?;
            head_in.push(ptr);
        }
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    let mut head_out_sizes = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
        head_out_sizes.push(bytes);
    }

    eprintln!(
        "loaded {ver_key}+{head_key} banks={bank_count} ({:.2} GiB) runtime_cache={:.2} GiB in {:.2}s",
        (bank_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        (cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        t_load.elapsed().as_secs_f64()
    );

    for _ in 0..warmup {
        ctx.run_sync(&ver_model, &ver_in, &ver_out)?;
    }
    let mut times_us = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        ctx.run_sync(&ver_model, &ver_in, &ver_out)?;
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let min_ms = times_us[0] / 1e3;
    let med_ms = times_us[times_us.len() / 2] / 1e3;
    let p95_ms = times_us[(times_us.len() * 95) / 100] / 1e3;

    let th0 = Instant::now();
    ctx.run_sync(&head_model, &head_in, &head_out)?;
    let head_ms = th0.elapsed().as_secs_f64() * 1e3;
    let round_ms = med_ms + head_ms;

    println!(
        "VERIFY8 device={} | loop40 min={min_ms:.2}ms med={med_ms:.2}ms p95={p95_ms:.2}ms | head={head_ms:.2}ms | round={round_ms:.2}ms",
        plat.name
    );
    for accept in [1.95f64, 2.5, 3.0, 4.0, 8.0] {
        println!(
            "  at {accept:.2} tok/round -> {:.2} tok/s ({:.2} ms/tok)",
            accept * 1e3 / round_ms,
            round_ms / accept
        );
    }
    if head_out.len() >= 2 {
        let sz = head_out_sizes[1];
        ctx.invalidate_cache(head_out[1], sz)?;
        let mut raw = vec![0u8; sz];
        ctx.download(head_out[1], &mut raw)?;
        let ids: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .take(8)
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        println!("  top_ids={ids:?}");
    }

    if let Some(parent) = root.parent() {
        let dfl_path = parent.join("pack_fused/dfl_step_fused_mxfp8.axmodel");
        if dfl_path.exists() {
            inspect_axmodel(&ctx, &dfl_path)?;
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
