//! In-process AX8860P compiler backed by `ax-tinyc` (`open-ax6680`).

use ax_tinyc::compile::MatMulW4A8;

use super::kernel_ir::{EuOp, KernelDesc, QuantFormat};
use crate::Error;

/// Compiles a validated `KernelDesc` into Neutron v7 `.axmodel` bytes.
pub trait Compiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, Error>;
}

/// Direct library compiler calling `ax-tinyc` in memory.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct TinycCompiler {
    pub scale: f32,
}

impl Default for TinycCompiler {
    fn default() -> Self {
        Self { scale: 1.0 }
    }
}

impl Compiler for TinycCompiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, Error> {
        desc.validate()?;
        if desc.ops.len() != 1 {
            return Err(Error::Ax8860(format!(
                "kernel '{}' has {} ops; ax-tinyc compiles single-op kernels",
                desc.name,
                desc.ops.len()
            )));
        }
        match desc.ops[0] {
            EuOp::Linear {
                m,
                n,
                k,
                quant: QuantFormat::W4A8,
                residual: false,
                ..
            } => {
                let job = MatMulW4A8 {
                    cores: u32::from(desc.core_count),
                    batch: m as u32,
                    inputs: k as u32,
                    outputs: n as u32,
                    scale: self.scale,
                };
                job.compile()
                    .map_err(|e| Error::Ax8860(format!("ax-tinyc failed for '{}': {e}", desc.name)))
            }
            ref other => Err(Error::Ax8860(format!(
                "ax-tinyc does not yet lower {other:?} in '{}'",
                desc.name
            ))),
        }
    }
}
