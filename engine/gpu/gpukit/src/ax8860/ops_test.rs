use ax_tinyc::compile::CodeTable;

use super::compiler::{Compiler, TinycCompiler, compile_asm};
use super::kernel_ir::{CMM_ALIGN, Dtype, EuOp, KernelDesc, QuantFormat, TensorSpec};
use super::ops::{
    LayerConfig, PREFILL_TILE_M, gdn_step_kernel, layer_kernels, linear_kernel, qsa_attn_kernel,
    rope_kernel, select_tile, silu_mul_kernel,
};
use super::split_launch_ptrs;
use crate::Error;
use crate::launch::KernelArgs;

struct MockCompiler;

impl Compiler for MockCompiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, Error> {
        desc.validate()?;
        Ok(desc.encode_text().into_bytes())
    }
}

#[test]
fn validates_hardware_constraints() {
    let ok = linear_kernel("mm", 2048, 4096, 2048, QuantFormat::Vq3, Dtype::Bf16, true);
    assert!(ok.validate().is_ok());
    assert_eq!(ok.cmm_bytes().unwrap() % CMM_ALIGN, 0);

    let mut bad_cores = ok.clone();
    bad_cores.core_count = 5;
    assert!(bad_cores.validate().is_err());

    let mut bad_rope = rope_kernel("r", 8, 16, 128, 64, 1e7);
    assert!(bad_rope.validate().is_ok());
    if let EuOp::Rope { n_freqs, .. } = &mut bad_rope.ops[0] {
        *n_freqs = 65;
    }
    assert!(bad_rope.validate().is_err());

    let bad_shape = TensorSpec::new("z", Dtype::F32, vec![usize::MAX, 2]);
    assert!(bad_shape.bytes().is_err());
    assert!(silu_mul_kernel("act", 8, 2048).validate().is_ok());
}

#[test]
fn prefers_2048_prefill_tile() {
    assert_eq!(select_tile(1), 1);
    assert_eq!(select_tile(1024), 1024);
    assert_eq!(select_tile(2048), PREFILL_TILE_M);
    assert_eq!(select_tile(4096), PREFILL_TILE_M);
}

#[test]
fn checks_attention_contracts() {
    let mut gdn = gdn_step_kernel("g", 8, 32, 128, QuantFormat::NvFp4);
    assert!(gdn.validate().is_ok());
    if let EuOp::GdnStep { one_hot_accept, .. } = &mut gdn.ops[0] {
        *one_hot_accept = false;
    }
    assert!(gdn.validate().is_err());

    let qsa = qsa_attn_kernel("q", 8, 10, 16, 2, 128, 256, 4096);
    assert!(qsa.validate().is_ok());
    let tail = qsa
        .inputs
        .iter()
        .find(|t| t.name == "qsa_raw_tail")
        .unwrap();
    assert_eq!(tail.shape, vec![4096, 10, 4, 128]);
}

#[test]
fn compiles_layer_plan() {
    let cfg = LayerConfig {
        hidden: 2048,
        ffn: 6144,
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 128,
        rope_freqs: 32,
        n_experts: 64,
        top_k: 8,
        page_size: 256,
        pages: 4096,
        quant: QuantFormat::Vq3,
        eps: 1e-6,
    };
    let gdn_layer = layer_kernels("l0", 8, false, cfg);
    let qsa_layer = layer_kernels("l3", 4096, true, cfg);
    assert_eq!(gdn_layer.len(), 5);
    assert_eq!(qsa_layer.len(), 6);
    let compiler = MockCompiler;
    for k in gdn_layer.iter().chain(qsa_layer.iter()) {
        let blob = compiler.compile(k).unwrap();
        assert!(!blob.is_empty());
    }
}

#[test]
fn compiles_w4a8_linear() {
    let tinyc = TinycCompiler::default();
    let mm = linear_kernel("w4a8", 64, 4096, 2048, QuantFormat::W4A8, Dtype::U8, false);
    let asm = tinyc.emit_asm(&mm).unwrap();
    assert!(asm.starts_with(".axasm 1\n"));
    assert_eq!(compile_asm(&asm).unwrap(), tinyc.compile(&mm).unwrap());

    let c2_compiler = TinycCompiler {
        scale: 1.0,
        codes: Some(CodeTable([0x1234; 256])),
    };
    let c2 = linear_kernel("c2", 64, 4096, 2048, QuantFormat::Code2, Dtype::U8, false);
    assert!(c2_compiler.compile(&c2).unwrap().len() > 1024);

    let vq3 = linear_kernel("vq3", 64, 4096, 2048, QuantFormat::Vq3, Dtype::Bf16, false);
    assert!(tinyc.compile(&vq3).is_err() && compile_asm("bad").is_err());
    let mut args = KernelArgs::new();
    args.device_ptr(1).device_ptr(2).device_ptr(3).u32(64);
    assert_eq!(
        split_launch_ptrs(&args, 2, 1).unwrap(),
        (vec![1, 2], vec![3])
    );
    assert!(split_launch_ptrs(&args, 2, 2).is_err());
}
