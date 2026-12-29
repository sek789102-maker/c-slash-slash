//! The header-only C++ runtime embedded at the top of every generated translation unit.
//!
//! Constraints: no exceptions, no RTTI, no iostreams; heap memory only for objects the
//! program owns (dynamic tensors, device buffers, the thread pool's workers).
//! Sections: `core` (print, half floats, checks, hardware simulation), `pool` (persistent
//! thread pool), `alloc` (caching allocator), `tensor` (storage, views, slicing, I/O), `gemm`, `nn`, `model` (einsum, gather / scatter, patches), `ext`, `gpu`, `vulkan` (also the HIP header).

mod alloc;
mod core;
mod ext;
mod gemm;
mod gpu;
mod model;
mod nn;
mod pool;
mod profile;
mod sys;
mod tensor;
mod vulkan;

pub use profile::PROFILE;
pub use sys::NET;

/// Builds the prelude; `gpu` selects the GPU section (CPU emulation, CUDA, HIP, Vulkan).
pub fn prelude(gpu: crate::codegen::Gpu) -> String {
    use crate::codegen::Gpu;
    let mut s = String::with_capacity(64 * 1024);
    s.push_str("// ---- C// runtime prelude (v0.3) ----\n");
    s.push_str(core::CORE);
    s.push_str(pool::POOL);
    s.push_str(alloc::ALLOC);
    s.push_str(tensor::TENSOR);
    s.push_str(gemm::GEMM);
    s.push_str(nn::NN);
    s.push_str(model::MODEL);
    s.push_str(ext::EXT);
    s.push_str(sys::SYS);
    match gpu {
        Gpu::Cuda => s.push_str(gpu::GPU_CUDA),
        Gpu::Hip => {
            s.push_str(vulkan::HIP_HEADER);
            s.push_str(gpu::GPU_CUDA);
        }
        Gpu::Vulkan => s.push_str(vulkan::GPU_VULKAN),
        Gpu::Emulated | Gpu::Metal => s.push_str(gpu::GPU_EMU),
    }
    s.push_str("// ---- end prelude ----\n");
    s
}
