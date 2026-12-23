//! Fused multi-wave workgroup kernels: residual+RMSNorm+INT8, SwiGLU+INT8, and attention merges.

use super::*;

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.s.barrier"]
    fn barrier();
}

/// Cross-wave reduction in LDS; callers pass distinct `slot` indices so no extra barrier is needed.
#[inline(always)]
unsafe fn across<const MAX: bool, const WAVES: usize>(v: f32, slot: usize) -> f32 {
    let scratch = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<f32>().add(slot * 32);
    let local = tid() as usize;
    let l = local % 32;
    let part = if MAX { max(v) } else { sum(v) };
    if l == 0 {
        *scratch.add(local / 32) = part;
    }
    barrier();
    let x = if l < WAVES { *scratch.add(l) } else { 0. };
    if MAX { max(x) } else { sum(x) }
}

#[inline(always)]
unsafe fn merge_range(src: *const f32, n: usize, l: usize) -> ([f32; 4], f32, f32) {
    let mut acc = [0.; 4];
    let mut total = 0.;
    let mut m = -1e30f32;
    unroll!(16, s, {
        let p = src.add(s.min(n - 1) * 132);
        let v = *p.add(128);
        let next = m.max(v);
        let r = ex(m - next);
        let w = if s < n { ex(v - next) } else { 0. };
        total = fma(total, r, w * *p.add(129));
        m = next;
        unroll!(4, j, {
            acc[j] = fma(acc[j], r, w * *p.add(l + j * 32));
        });
    });
    (acc, m, total)
}

/// Two-stage 16-wave merge for long NoPE contexts (up to 256 attention splits per head).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn merge_long(parts: *const f32, gate: *mut f32, splits: usize) {
    assume(splits >= 16 && splits <= 256);
    let l = tid() as usize % 32;
    let wave = tid() as usize / 32;
    let start = wave * splits / 16;
    let n = (wave + 1) * splits / 16 - start;
    let (acc, m, total) = merge_range(parts.add((group() * splits + start) * 132), n, l);

    let scratch = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<f32>();
    let out = scratch.add(wave * 132);
    unroll!(4, j, {
        *out.add(l + j * 32) = acc[j];
    });
    if l == 0 {
        *out.add(128) = m;
        *out.add(129) = total;
    }
    barrier();

    if wave == 0 {
        let (acc, _, total) = merge_range(scratch, 16, l);
        unroll!(4, j, {
            let p = gate.add(group() * 128 + l + j * 32);
            *p = sigmoid(*p) * acc[j] / total;
        });
    }
}

#[inline(always)]
unsafe fn ss(x: [f32; 8]) -> f32 {
    let mut a = 0.;
    unroll!(8, j, {
        a = fma(x[j], x[j], a);
    });
    a
}

#[inline(always)]
unsafe fn store(x: [f32; 8], d: f32, a: *mut U2, sums: *mut f32, g: usize, single: usize) {
    let mut packed = [0i8; 8];
    let mut s = 0.;
    // Refine `x / d` with one FMA residual step before round-to-even to match IEEE division.
    let inv = 1. / d;
    unroll!(8, j, {
        let q = x[j] * inv;
        let v = rint(fma(fma(-q, d, x[j]), inv, q)).max(-127.).min(127.);
        packed[j / 2 + j % 2 * 4] = v.to_int_unchecked();
        s += v;
    });

    let t = group();
    let l = tid() as usize % 32;
    if single != 0 {
        *a.add(g * 32 + l) = transmute(packed);
    } else {
        *a.add((g * 16 + l / 2) * 32 + t * 2 + l % 2) = transmute(packed);
    }
    s = sum(s);
    if l == 0 {
        *sums.add(g * 16 + t) = s;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn residual_quant(
    src: *const f32,
    post: *const u16,
    hidden: *mut f32,
    pre: *const u16,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    splits: usize,
    single: usize,
) {
    let id = tid() as usize;
    let i = group() * 6656 + id * 8;
    let load = |part: usize| *src.add(i + part * 16 * 6656).cast::<F8>();
    let v = if splits > 1 {
        load(0) + load(1) + load(2) + load(3)
    } else {
        load(0)
    }
    .to_array();
    let prev = *hidden.add(i).cast::<F8>();
    let post = *post.add(id * 8).cast::<Simd<u16, 8>>();
    let pre = *pre.add(id * 8).cast::<Simd<u16, 8>>();

    let r = rsq(fma(across::<false, 26>(ss(v), 0), 1. / 6656., 1e-8));
    let mut h = [0.; 8];
    unroll!(8, j, {
        h[j] = fma(v[j] * r, 1. + bf(post[j]), prev[j]);
    });
    *hidden.add(i).cast::<F8>() = F8::from_array(h);

    let r = rsq(fma(across::<false, 26>(ss(h), 1), 1. / 6656., 1e-5));
    let mut m = 0f32;
    unroll!(8, j, {
        h[j] = h[j] * r * (1. + bf(pre[j]));
        m = m.max(h[j].abs());
    });
    // Clamp to smallest f16 subnormal (2^-24) so scale never underflows to zero.
    let d = (across::<true, 26>(m, 2) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(group()) = d;
    }
    store(h, d, a, sums, id / 32, single);
}

/// DFlash projections use tiled INT8 even for single-row prefill tails.
/// The feature projection spans five hidden states, one per pass.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn draft_quant(
    x: *const f32,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    groups: usize,
) {
    let id = tid() as usize;
    let waves = if groups == 16 { 16 } else { 26 };
    let passes = if groups == 130 { 5 } else { 1 };
    let mut peak = 0f32;
    let mut rows = [[0.; 8]; 5];
    for b in 0..passes {
        let base = group() * groups * 256 + b * waves * 256 + id * 8;
        let input = *x.add(base).cast::<F8>();
        unroll!(8, j, {
            peak = peak.max(input[j].abs());
            rows[b][j] = input[j];
        });
    }
    let peak = if waves == 16 {
        across::<true, 16>(peak, 0)
    } else {
        across::<true, 26>(peak, 0)
    };
    let d = (peak / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(group()) = d;
    }
    for b in 0..passes {
        store(rows[b], d, a, sums, b * waves + id / 32, 0);
    }
}

/// Input-side DFlash filter and per-token INT8 quantization in a single pass.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn conv_quant(
    x: *const f32,
    delta: *const f32,
    base: *const u16,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
) {
    let id = tid() as usize;
    let c = id * 8;
    let b = group();
    let i = b * 6656 + c;
    let delta = delta.add(b * 1664 + c / 16);
    let mut peak = 0f32;
    let mut y = [0.; 8];
    unroll!(8, j, {
        let mut v = *x.add(i + j) * (*delta + bf(*base.add(c + j)));
        if b != 0 {
            v = fma(
                *x.add(i - 6656 + j),
                *delta.add(416) + bf(*base.add(6656 + c + j)),
                v,
            );
        }
        peak = peak.max(v.abs());
        y[j] = v;
    });
    let d = (across::<true, 26>(peak, 0) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(b) = d;
    }
    store(y, d, a, sums, id / 32, 0);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn swiglu_quant(
    gate: *const f32,
    up: *const f32,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    single: usize,
) {
    let id = tid() as usize;
    let mut m = 0f32;
    let mut y = [[0.; 8]; 3];
    for b in 0..3 {
        let base = group() * 19968 + b * 6656 + id * 8;
        let gate = *gate.add(base).cast::<F8>();
        let up = *up.add(base).cast::<F8>();
        unroll!(8, j, {
            let v = gate[j];
            let x = v * sigmoid(v) * up[j];
            m = m.max(x.abs());
            y[b][j] = x;
        });
    }

    let d = (across::<true, 26>(m, 0) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(group()) = d;
    }
    for b in 0..3 {
        store(y[b], d, a, sums, b * 26 + id / 32, single);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn merge_quant(
    parts: *const f32,
    gate: *const f32,
    splits: usize,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    single: usize,
) {
    let id = tid() as usize;
    let row = group() * 32 + id / 16;
    let base = id % 16 * 8;
    let mut acc = [0.; 8];
    let mut m = -1e30f32;
    let mut total = 0.;

    let mut block = 0;
    while block < splits {
        unroll!(4, u, {
            let s = block + u;
            let p = parts.add((row * splits + s.min(splits - 1)) * 132);
            let v = *p.add(128);
            let next = m.max(v);
            let (r, w) = (ex(m - next), if s < splits { ex(v - next) } else { 0. });
            m = next;
            total = fma(total, r, w * *p.add(129));
            let lo = *p.add(base).cast::<Simd<f32, 4>>();
            let hi = *p.add(base + 4).cast::<Simd<f32, 4>>();
            unroll!(4, j, {
                acc[j] = fma(acc[j], r, w * lo[j]);
                acc[j + 4] = fma(acc[j + 4], r, w * hi[j]);
            });
        });
        block += 4;
    }

    let mut peak = 0f32;
    let gate = *gate.add(row * 128 + base).cast::<F8>();
    unroll!(8, j, {
        acc[j] = sigmoid(gate[j]) * acc[j] / total;
        peak = peak.max(acc[j].abs());
    });

    let d = (across::<true, 16>(peak, 0) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(group()) = d;
    }
    store(acc, d, a, sums, id / 32, single);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn merge_quant_var(
    parts: *const f32,
    gate: *const f32,
    pos: usize,
    max_splits: usize,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    depths: u64,
) {
    let id = tid() as usize;
    let row = group() * 32 + id / 16;
    let base = id % 16 * 8;
    let depth = ((depths >> (4 * group())) & 15) as usize;
    let splits = (pos + depth + 1).div_ceil(8);
    let mut acc = [0.; 8];
    let mut m = -1e30f32;
    let mut total = 0.;

    let mut block = 0;
    while block < splits {
        unroll!(4, u, {
            let s = block + u;
            let p = parts.add((row * max_splits + s.min(splits - 1)) * 132);
            let v = *p.add(128);
            let next = m.max(v);
            let (r, w) = (ex(m - next), if s < splits { ex(v - next) } else { 0. });
            m = next;
            total = fma(total, r, w * *p.add(129));
            let lo = *p.add(base).cast::<Simd<f32, 4>>();
            let hi = *p.add(base + 4).cast::<Simd<f32, 4>>();
            unroll!(4, j, {
                acc[j] = fma(acc[j], r, w * lo[j]);
                acc[j + 4] = fma(acc[j + 4], r, w * hi[j]);
            });
        });
        block += 4;
    }

    let mut peak = 0f32;
    let gate = *gate.add(row * 128 + base).cast::<F8>();
    unroll!(8, j, {
        acc[j] = sigmoid(gate[j]) * acc[j] / total;
        peak = peak.max(acc[j].abs());
    });

    let d = (across::<true, 16>(peak, 0) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale.add(group()) = d;
    }
    store(acc, d, a, sums, id / 32, 0);
}
