//! High-level GPU memory, kernel dispatch, and safetensors weight loader.

mod hsa;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, ensure};
use hsa::{dispatch, flush_gpu, lookup, start_gpu, transfer, vram};
use memmap2::Mmap;
use serde_json::Value;
use std::{collections::HashMap, ffi::CStr, fs::File, path::Path};

unsafe extern "C" {
    fn hsa_amd_memory_pool_free(addr: u64) -> u32;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Kernel {
    object: u64,
    group: u32,
    private: u32,
}

impl Kernel {
    pub fn get(name: &CStr) -> Self {
        lookup(name)
    }

    pub fn run_lds(mut self, groups: u32, waves: u16, bytes: u32, args: &[u64]) {
        self.group += bytes;
        dispatch(self, groups, waves * 32, args)
    }

    pub fn run(self, groups: u32, args: &[u64]) {
        dispatch(self, groups, 32, args)
    }
}

/// Initialize the single-thread HSA context and load the embedded gfx1100 HSACO.
pub fn init() {
    let code = include_bytes!(concat!(env!("OUT_DIR"), "/mgip.hsaco"));
    start_gpu(code)
}

pub fn alloc(n: usize) -> u64 {
    vram(n)
}

pub fn flush() {
    flush_gpu()
}

pub fn copy(dst: u64, src: u64, n: usize) {
    unsafe { transfer(dst, src, n) }
}

pub fn upload(ptr: u64, src: &[f32]) {
    unsafe { transfer(ptr, src.as_ptr() as u64, std::mem::size_of_val(src)) }
}

pub fn read(ptr: u64, out: &mut [f32]) {
    unsafe { transfer(out.as_mut_ptr() as u64, ptr, std::mem::size_of_val(out)) }
}

struct Tensor {
    ptr: u64,
    dtype: String,
    shape: Vec<usize>,
}

pub struct Weights(HashMap<String, Tensor>);

impl Weights {
    pub fn load(dir: &Path, shards: std::ops::RangeInclusive<u8>) -> Result<Self> {
        let mut tensors = HashMap::new();
        let mut bytes = 0;

        for shard in shards {
            let path = if shard == 0 {
                dir.join("model.safetensors")
            } else {
                dir.join(format!("model-{shard:05}-of-00004.safetensors"))
            };
            let f = File::open(path)?;
            let file = unsafe { Mmap::map(&f)? };
            let len = usize::from_le_bytes(file.get(..8).context("missing header")?.try_into()?);
            ensure!(
                len < 32 << 20 && len + 8 <= file.len(),
                "invalid safetensors header"
            );

            let header: Value = serde_json::from_slice(&file[8..8 + len])?;
            let data = &file[8 + len..];
            let base = alloc(data.len());
            bytes += data.len();

            for (i, chunk) in data.chunks(32 << 20).enumerate() {
                unsafe {
                    transfer(
                        base + ((i as u64) << 25),
                        chunk.as_ptr() as u64,
                        chunk.len(),
                    )
                }
            }

            for (name, v) in header.as_object().context("invalid header")? {
                if name == "__metadata__" {
                    continue;
                }
                let [start, end]: [usize; 2] = serde_json::from_value(v["data_offsets"].clone())?;
                let dtype = v["dtype"].as_str().context("dtype")?.to_owned();
                let shape: Vec<usize> = serde_json::from_value(v["shape"].clone())?;
                let size = match dtype.as_str() {
                    "U8" | "I8" => 1usize,
                    "F16" | "BF16" => 2,
                    _ => anyhow::bail!("unexpected type: {dtype}"),
                };
                ensure!(
                    end <= data.len()
                        && start <= end
                        && start % 4 == 0
                        && shape.iter().copied().try_fold(size, usize::checked_mul)
                            == Some(end - start),
                    "invalid tensor {name}"
                );
                ensure!(
                    tensors
                        .insert(
                            name.clone(),
                            Tensor {
                                ptr: base + start as u64,
                                dtype,
                                shape,
                            }
                        )
                        .is_none(),
                    "duplicate tensor"
                );
            }
        }

        eprintln!("{} tensors, {} MiB weights", tensors.len(), bytes >> 20);
        Ok(Self(tensors))
    }

    /// Re-layout packed Q4 linear weights and their scales/offsets into 16x256 GPU tiles in-place.
    pub fn tile(&self) -> Result<()> {
        const TEMP: usize = 64 << 20;
        let scratch = alloc(TEMP);
        let pack = Kernel::get(c"tile_w.kd");
        let meta = Kernel::get(c"tile_meta.kd");

        for (name, t) in &self.0 {
            let Some(base) = name.strip_suffix(".weight_packed") else {
                continue;
            };
            if base.ends_with("embed_tokens") {
                continue;
            }
            let &[rows, cols] = t.shape.as_slice() else {
                anyhow::bail!("invalid shape {name}")
            };
            ensure!(
                rows % 32 == 0 && cols % 128 == 0 && cols > 0 && cols <= 16640 && t.dtype == "U8",
                "invalid matrix {name}"
            );
            let groups = cols / 128;

            for (ptr, stride, kernel, unit) in [
                (t.ptr, cols, pack, 8),
                (
                    self.get(&format!("{base}.weight_scale"), "F16", &[rows, groups])?,
                    groups * 2,
                    meta,
                    2,
                ),
                (
                    self.get(&format!("{base}.weight_offset"), "F16", &[rows, groups])?,
                    groups * 2,
                    meta,
                    2,
                ),
            ] {
                let chunk = TEMP / stride / 32 * 32;
                for row in (0..rows).step_by(chunk) {
                    let bytes = (rows - row).min(chunk) * stride;
                    let src = ptr + (row * stride) as u64;
                    kernel.run((bytes / unit / 32) as u32, &[src, scratch, groups as u64]);
                    flush();
                    unsafe { transfer(src, scratch, bytes) }
                }
            }
        }

        ensure!(
            unsafe { hsa_amd_memory_pool_free(scratch) } == 0,
            "HSA free failed"
        );
        Ok(())
    }

    pub fn get(&self, name: &str, ty: &str, dims: &[usize]) -> Result<u64> {
        let t = self
            .0
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dtype == ty && t.shape == dims,
            "invalid {name}: {} {:?}",
            t.dtype,
            t.shape
        );
        Ok(t.ptr)
    }
}
