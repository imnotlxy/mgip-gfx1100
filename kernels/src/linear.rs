//! Q4 weight tiling, activation quantization, WMMA / dot4 GEMM/GEMV, and fused projections.

use super::*;

/// Re-layout packed Q4 weights into `[output/16, K/256, 16, 16]` tiles of 64-bit words.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn tile_w(src: *const u64, dst: *mut u64, groups: usize) {
    assume(groups > 0);
    let i = idx();
    let tile = i / 256;
    *dst.add(i) =
        *src.add(((tile / groups * 16 + i % 16) * groups + tile % groups) * 16 + i / 16 % 16);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn tile_meta(src: *const f16, dst: *mut f16, groups: usize) {
    assume(groups > 0);
    let i = idx();
    let tile = i / 16;
    *dst.add(i) = *src.add((tile / groups * 16 + i % 16) * groups + tile % groups);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn pack_a(x: *const f32, out: *mut H16, groups: usize) {
    let i = idx();
    let k = groups * 16;
    assume(k > 0);
    *out.add((i % k) * 16 + i / k) = H16::from_array(from_fn(|j| {
        *x.add(i * 16 + (j & 8) + (j % 2) * 4 + (j % 8) / 2) as f16
    }));
}

#[inline(always)]
unsafe fn deq(code: U2, d: f16, z: f16) -> H16 {
    let mut v = [0f16; 16];
    unroll!(8, j, {
        let bits = code[j / 4] >> (4 * (j % 4));
        // Convert 4-bit unsigned nibbles to f16 via the 1024.0 (0x6400) exponent-bias trick.
        let raw: Simd<f16, 2> = transmute((bits & 0x000f000f) | 0x64006400);
        let pair = (raw - Simd::splat(1024.) + Simd::splat(z)) * Simd::splat(d);
        v[2 * j] = pair[0];
        v[2 * j + 1] = pair[1];
    });
    H16::from_array(v)
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn matrix(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    x: *const H16,
    out: *mut f32,
    groups: usize,
    n: usize,
    splits: usize,
) {
    assume(splits > 0);
    let l = lane();
    let row = group() / splits * 16 + l % 16;
    let part = group() % splits;
    let mut acc = F8::splat(0.);
    let mut g = part;

    while g < groups {
        let tile = row / 16 * groups + g;
        let j = tile * 16 + l % 16;
        let (d, bias) = (*s.add(j), *z.add(j));
        let mut u = 0;
        while u < 16 {
            let mut block = [U2::splat(0); 4];
            let mut input = [H16::splat(0.); 4];
            unroll!(4, i, {
                input[i] = *x.add(g * 256 + (u + i) * 16 + l % 16);
                block[i] = *w.add(tile * 256 + (u + i) * 16 + l % 16);
            });
            sched(0);
            unroll!(4, i, {
                acc = mma(input[i], deq(block[i], d, bias), acc);
            });
            u += 4;
        }
        g += splits;
    }

    unroll!(8, j, {
        *out.add((part * 16 + 2 * j + l / 16) * n + row) = acc[j];
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn combine(
    parts: *const f32,
    dst: *mut f32,
    n: usize,
    splits: usize,
) {
    let i = idx();
    let mut x = 0.;
    let mut s = 0;
    while s + 4 <= splits {
        unroll!(4, j, {
            x += *parts.add(i + (s + j) * 16 * n);
        });
        s += 4;
    }
    while s < splits {
        x += *parts.add(i + s * 16 * n);
        s += 1;
    }
    *dst.add(i) = x;
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn argmax_tiles(
    logits: *const f32,
    scores: *mut f32,
    ids: *mut u32,
) {
    let g = group();
    let l = lane();
    let mut i = g % 128 * 32 + l;
    let mut best = -1e30;
    let mut id = 0;
    while i < 202048 {
        let x = *logits.add(g / 128 * 202048 + i);
        if x > best {
            best = x;
            id = i;
        }
        i += 4096;
    }
    let top = max(best);
    let winner = min(if best == top { id as f32 } else { 202048. });
    if l == 0 {
        *scores.add(g) = top;
        *ids.add(g) = winner as u32;
    }
}

/// Per-token dynamic INT8 activation scale rounded to FP16 to match QAT training.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn activation_scale(x: *const f32, scale: *mut f32, groups: usize) {
    let mut m = 0f32;
    let x = x.add(group() * groups * 256 + lane());
    for g in 0..groups {
        unroll!(8, j, {
            m = m.max((*x.add(g * 256 + j * 32)).abs());
        });
    }
    let d = (max(m) / 127.).max(5.9604645e-8);
    if lane() == 0 {
        *scale.add(group()) = d as f16 as f32;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn quantize_a(
    x: *const f32,
    a: *mut U2,
    sums: *mut f32,
    scale: *const f32,
    groups: usize,
    single: usize,
) {
    assume(groups > 0);
    let g = group() % groups;
    let t = group() / groups;
    let l = lane();
    let d = *scale.add(t);
    let mut packed = [0i8; 8];
    let mut ss = 0.;
    unroll!(8, j, {
        let v = rint(*x.add(idx() * 8 + j) / d).max(-127.).min(127.);
        packed[j / 2 + j % 2 * 4] = v.to_int_unchecked();
        ss += v;
    });
    if single != 0 {
        *a.add(g * 32 + l) = transmute(packed);
    } else {
        *a.add((g * 16 + l / 2) * 32 + t * 2 + l % 2) = transmute(packed);
    }
    ss = sum(ss);
    if l == 0 {
        *sums.add(g * 16 + t) = ss;
    }
}

#[inline(always)]
fn unpack(b: U2) -> I4 {
    I4::from_array([
        b[0] as i32,
        (b[0] >> 4) as i32,
        b[1] as i32,
        (b[1] >> 4) as i32,
    ]) & I4::splat(0x0f0f0f0f)
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn matrix_i8(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *const I4,
    sums: *const f32,
    scale: *const f32,
    out: *mut f32,
    groups: usize,
    n: usize,
    splits: usize,
) {
    assume(splits > 0);
    let l = lane();
    let row = group() / splits * 16 + l % 16;
    let part = group() % splits;
    let acc = wmma_i8::<false>(w, s, z, a, sums, groups, row, part, splits);
    unroll!(8, j, {
        *out.add((part * 16 + 2 * j + l / 16) * n + row) = acc[j] * *scale.add(2 * j + l / 16);
    });
}

#[inline(always)]
unsafe fn wmma_i8<const BUNDLE: bool>(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *const I4,
    sums: *const f32,
    groups: usize,
    row: usize,
    part: usize,
    splits: usize,
) -> [f32; 8] {
    let l = lane();
    let mut acc = [0.; 8];
    let mut g = part;
    while g < groups {
        let tile = row / 16 * groups + g;
        let meta = tile * 16 + l % 16;
        let d = *s.add(meta) as f32;
        let bias = *z.add(meta) as f32;
        let mut dot = I8::splat(0);
        macro_rules! pipeline {
            ($stages:tt,$chunk:tt) => {
                unroll!($stages, h, {
                    let mut codes = [U2::splat(0); $chunk];
                    let mut input = [I4::splat(0); $chunk];
                    unroll!($chunk, u, {
                        codes[u] = *w.add(tile * 256 + (h * $chunk + u) * 16 + l % 16);
                        input[u] = *a.add(g * 256 + (h * $chunk + u) * 16 + l % 16);
                    });
                    sched(0);
                    unroll!($chunk, u, {
                        dot = mma8(true, input[u], false, unpack(codes[u]), dot, false);
                    });
                })
            };
        }
        // Longer memory pipeline for fused QGKV; tighter register footprint for MLP.
        if BUNDLE {
            pipeline!(2, 8);
        } else {
            pipeline!(8, 2);
        }
        unroll!(8, j, {
            acc[j] = fma(
                fma(bias, *sums.add(g * 16 + 2 * j + l / 16), dot[j] as f32),
                d,
                acc[j],
            );
        });
        g += splits;
    }
    acc
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn mv_i8(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *const I4,
    sums: *const f32,
    scale: *const f32,
    out: *mut f32,
    groups: usize,
    n: usize,
    splits: usize,
) {
    assume(splits > 0);
    let l = lane();
    let row = group() / splits * 16 + l % 16;
    let part = group() % splits;
    let result = mv(w, s, z, a, sums, groups, row, part, splits) * *scale;
    if l < 16 {
        *out.add(part * 16 * n + row) = result;
    }
}

#[inline(always)]
unsafe fn mv_l(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *const I4,
    sums: *const f32,
    groups: usize,
    row: usize,
    part: usize,
    splits: usize,
    l: usize,
) -> f32 {
    let mut acc = 0.;
    let mut g = part;
    while g < groups {
        let tile = row / 16 * groups + g;
        let meta = tile * 16 + l % 16;
        let mut dot = 0;
        unroll!(8, u, {
            let b = unpack(*w.add(tile * 256 + u * 32 + l));
            let x = *a.add(g * 16 + u * 2 + l / 16);
            unroll!(4, j, {
                dot = dot4(true, x[j], false, b[j], dot, false);
            });
        });
        dot += perm(((l ^ 16) * 4) as u32, dot as u32) as i32;
        acc = fma(
            fma(*sums.add(g * 16), *z.add(meta) as f32, dot as f32),
            *s.add(meta) as f32,
            acc,
        );
        g += splits;
    }
    acc
}

#[inline(always)]
unsafe fn mv(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *const I4,
    sums: *const f32,
    groups: usize,
    row: usize,
    part: usize,
    splits: usize,
) -> f32 {
    mv_l(w, s, z, a, sums, groups, row, part, splits, lane())
}

/// Batched Q/G/K/V projection writing `[token, split, Q|G|K|V]` (8704 columns).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn qgkv_batch(
    q: *const U2,
    qs: *const f16,
    qz: *const f16,
    g: *const U2,
    gs: *const f16,
    gz: *const f16,
    k: *const U2,
    ks: *const f16,
    kz: *const f16,
    v: *const U2,
    vs: *const f16,
    vz: *const f16,
    a: *const I4,
    sums: *const f32,
    scale: *const f32,
    out: *mut f32,
) {
    let start = group() / 4 * 16;
    let part = group() % 4;
    let (w, d, z, base) = match start {
        0..4096 => (q, qs, qz, 0),
        4096..8192 => (g, gs, gz, 4096),
        8192..8448 => (k, ks, kz, 8192),
        _ => (v, vs, vz, 8448),
    };
    let row = start + lane() % 16;
    let acc = wmma_i8::<true>(w, d, z, a, sums, 26, row - base, part, 4);
    unroll!(8, j, {
        let t = 2 * j + lane() / 16;
        *out.add((t * 4 + part) * 8704 + row) = acc[j] * *scale.add(t);
    });
}

/// Fused single-token Q/G/K/V GEMV + `prepare_qgkv` via atomic grid-completion counter.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn qgkv(
    q: *const U2,
    qs: *const f16,
    qz: *const f16,
    g: *const U2,
    gs: *const f16,
    gz: *const f16,
    k: *const U2,
    ks: *const f16,
    kz: *const f16,
    v: *const U2,
    vs: *const f16,
    vz: *const f16,
    a: *const I4,
    sums: *const f32,
    scale: *const f32,
    out: *mut f32,
    q_out: *mut f32,
    g_out: *mut f32,
    cache: *mut u8,
    pos: usize,
    full: usize,
    counter: *const core::sync::atomic::AtomicU32,
) {
    use core::sync::atomic::{Ordering, fence};
    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.amdgcn.s.barrier"]
        fn s_barrier();
    }

    let id = tid() as usize;
    let wave = id / 32;
    let l = id % 32;
    let wg = group();
    let w_start = wg * 2176 / 96;
    let w_end = (wg + 1) * 2176 / 96;
    let widx = w_start + wave;
    if widx < w_end {
        let start = widx / 4 * 16;
        let part = widx % 4;
        let (w, d, z, base) = match start {
            0..4096 => (q, qs, qz, 0),
            4096..8192 => (g, gs, gz, 4096),
            8192..8448 => (k, ks, kz, 8192),
            _ => (v, vs, vz, 8448),
        };
        let row = start + l % 16;
        let val = mv_l(w, d, z, a, sums, 26, row - base, part, 4, l);
        if l < 16 {
            *out.add(part * 8704 + row) = val * *scale;
        }
    }

    s_barrier();
    fence(Ordering::Release);
    let flag = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<u32>();
    if id == 0 {
        let old = (*counter).fetch_add(1, Ordering::AcqRel);
        let is_last = (old == 95) as u32;
        if is_last != 0 {
            (*counter).store(0, Ordering::Relaxed);
        }
        *flag = is_last;
    }
    s_barrier();
    if *flag == 0 {
        return;
    }
    fence(Ordering::Acquire);

    attention::prepare_kv_q_g_wave(q_out, g_out, out, cache, pos, full, wave, l);
}

#[inline(always)]
unsafe fn mv2_l(
    w0: *const U2,
    s0: *const f16,
    z0: *const f16,
    w1: *const U2,
    s1: *const f16,
    z1: *const f16,
    a: *const I4,
    sums: *const f32,
    groups: usize,
    row: usize,
    l: usize,
) -> (f32, f32) {
    let mut acc0 = 0.;
    let mut acc1 = 0.;
    let mut g = 0;
    while g < groups {
        let tile = row / 16 * groups + g;
        let meta = tile * 16 + l % 16;
        let mut dot0 = 0;
        let mut dot1 = 0;
        unroll!(2, half, {
            let mut x = [I4::splat(0); 4];
            let mut b0 = [U2::splat(0); 4];
            let mut b1 = [U2::splat(0); 4];
            unroll!(4, u, {
                let uu = half * 4 + u;
                x[u] = *a.add(g * 16 + uu * 2 + l / 16);
                b0[u] = *w0.add(tile * 256 + uu * 32 + l);
                b1[u] = *w1.add(tile * 256 + uu * 32 + l);
            });
            sched(0);
            unroll!(4, u, {
                let u0 = unpack(b0[u]);
                let u1 = unpack(b1[u]);
                unroll!(4, j, {
                    dot0 = dot4(true, x[u][j], false, u0[j], dot0, false);
                    dot1 = dot4(true, x[u][j], false, u1[j], dot1, false);
                });
            });
        });
        dot0 += perm(((l ^ 16) * 4) as u32, dot0 as u32) as i32;
        dot1 += perm(((l ^ 16) * 4) as u32, dot1 as u32) as i32;
        let sa = *sums.add(g * 16);
        acc0 = fma(
            fma(sa, *z0.add(meta) as f32, dot0 as f32),
            *s0.add(meta) as f32,
            acc0,
        );
        acc1 = fma(
            fma(sa, *z1.add(meta) as f32, dot1 as f32),
            *s1.add(meta) as f32,
            acc1,
        );
        g += 1;
    }
    (acc0, acc1)
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gate_up_batch(
    g: *const U2,
    gs: *const f16,
    gz: *const f16,
    u: *const U2,
    us: *const f16,
    uz: *const f16,
    a: *const I4,
    sums: *const f32,
    scale: *const f32,
    gate: *mut f32,
    up: *mut f32,
) {
    let l = lane();
    let (w, d, z, out) = if group() < 1248 {
        (g, gs, gz, gate)
    } else {
        (u, us, uz, up)
    };
    let row = group() % 1248 * 16 + l % 16;
    let acc = wmma_i8::<false>(w, d, z, a, sums, 26, row, 0, 1);
    unroll!(8, j, {
        *out.add((2 * j + l / 16) * 19968 + row) = acc[j] * *scale.add(2 * j + l / 16);
    });
}

/// Fused single-token MLP gate/up GEMV + SwiGLU + INT8 quantization via atomic completion counter.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gate_up(
    g: *const U2,
    gs: *const f16,
    gz: *const f16,
    u: *const U2,
    us: *const f16,
    uz: *const f16,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    gate: *mut f32,
    _up: *mut f32,
    counter: *const core::sync::atomic::AtomicU32,
) {
    use core::sync::atomic::{Ordering, fence};
    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.amdgcn.s.barrier"]
        fn s_barrier();
    }

    let id = tid() as usize;
    let wave = id / 32;
    let l = id % 32;
    let widx = group() * 13 + wave;
    let row = widx * 16 + l % 16;
    let (v0, v1) = mv2_l(g, gs, gz, u, us, uz, a.cast(), sums, 26, row, l);
    if l < 16 {
        let sc = *scale;
        let gv = v0 * sc;
        let uv = v1 * sc;
        *gate.add(row) = gv * sigmoid(gv) * uv;
    }

    s_barrier();
    fence(Ordering::Release);
    let scratch = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<u32>();
    if id == 0 {
        let old = (*counter).fetch_add(1, Ordering::AcqRel);
        let is_last = (old == 95) as u32;
        if is_last != 0 {
            (*counter).store(0, Ordering::Relaxed);
        }
        *scratch = is_last;
    }
    s_barrier();
    if *scratch == 0 {
        return;
    }
    fence(Ordering::Acquire);

    let mut m = 0f32;
    let mut y = [[0.; 8]; 6];
    for b in 0..6 {
        let base = b * 3328 + id * 8;
        let xv = *gate.add(base).cast::<F8>();
        unroll!(8, j, {
            let x = xv[j];
            m = m.max(x.abs());
            y[b][j] = x;
        });
    }

    let scratch_f = scratch.cast::<f32>();
    let part = max(m);
    if l == 0 {
        *scratch_f.add(wave) = part;
    }
    s_barrier();
    let mx = if l < 13 { *scratch_f.add(l) } else { 0. };
    let sc = (max(mx) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale = sc;
    }

    let inv = 1. / sc;
    for b in 0..6 {
        let mut packed = [0i8; 8];
        let mut s = 0.;
        unroll!(8, j, {
            let q = y[b][j] * inv;
            let v = rint(fma(fma(-q, sc, y[b][j]), inv, q)).max(-127.).min(127.);
            packed[j / 2 + j % 2 * 4] = v.to_int_unchecked();
            s += v;
        });
        let grp = b * 13 + wave;
        *a.add(grp * 32 + l) = transmute(packed);
        s = sum(s);
        if l == 0 {
            *sums.add(grp * 16) = s;
        }
    }
}

/// Fused single-token `o_proj`/`down_proj` GEMV + `residual_quant` via atomic completion counter.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn mv_residual_quant(
    w: *const U2,
    s: *const f16,
    z: *const f16,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    parts: *mut f32,
    groups: usize,
    post: *const u16,
    hidden: *mut f32,
    pre: *const u16,
    counter: *const core::sync::atomic::AtomicU32,
) {
    use core::sync::atomic::{Ordering, fence};
    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.amdgcn.s.barrier"]
        fn s_barrier();
    }

    let id = tid() as usize;
    let wave = id / 32;
    let l = id % 32;
    let g = group();
    let start = g * 1664 / 96;
    let end = (g + 1) * 1664 / 96;
    let widx = start + wave;
    if widx < end {
        let row = widx / 4 * 16 + l % 16;
        let part = widx % 4;
        let result = mv_l(w, s, z, a.cast(), sums, groups, row, part, 4, l) * *scale;
        if l < 16 {
            *parts.add(part * 16 * 6656 + row) = result;
        }
    }

    s_barrier();
    fence(Ordering::Release);
    let lds = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<f32>();
    let flag = lds.add(96).cast::<u32>();
    if id == 0 {
        let old = (*counter).fetch_add(1, Ordering::AcqRel);
        let is_last = (old == 95) as u32;
        if is_last != 0 {
            (*counter).store(0, Ordering::Relaxed);
        }
        *flag = is_last;
    }
    s_barrier();
    if *flag == 0 {
        return;
    }
    fence(Ordering::Acquire);

    let i = id * 8;
    let load = |part: usize| *parts.add(i + part * 16 * 6656).cast::<F8>();
    let v = (load(0) + load(1) + load(2) + load(3)).to_array();
    let prev = *hidden.add(i).cast::<F8>();
    let post = *post.add(i).cast::<Simd<u16, 8>>();
    let pre = *pre.add(i).cast::<Simd<u16, 8>>();

    let mut ss0 = 0.;
    unroll!(8, j, {
        ss0 = fma(v[j], v[j], ss0);
    });
    let part0 = sum(ss0);
    if l == 0 {
        *lds.add(wave) = part0;
    }
    s_barrier();
    let tot0 = sum(if l < 26 { *lds.add(l) } else { 0. });
    let r = rsq(fma(tot0, 1. / 6656., 1e-8));

    let mut h = [0.; 8];
    let mut ss1 = 0.;
    unroll!(8, j, {
        h[j] = fma(v[j] * r, 1. + bf(post[j]), prev[j]);
        ss1 = fma(h[j], h[j], ss1);
    });
    *hidden.add(i).cast::<F8>() = F8::from_array(h);

    let part1 = sum(ss1);
    if l == 0 {
        *lds.add(32 + wave) = part1;
    }
    s_barrier();
    let tot1 = sum(if l < 26 { *lds.add(32 + l) } else { 0. });
    let r = rsq(fma(tot1, 1. / 6656., 1e-5));

    let mut m = 0f32;
    unroll!(8, j, {
        h[j] = h[j] * r * (1. + bf(pre[j]));
        m = m.max(h[j].abs());
    });
    let part2 = max(m);
    if l == 0 {
        *lds.add(64 + wave) = part2;
    }
    s_barrier();
    let mx = max(if l < 26 { *lds.add(64 + l) } else { 0. });
    let d = (mx / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale = d;
    }

    let inv = 1. / d;
    let mut packed = [0i8; 8];
    let mut qs = 0.;
    unroll!(8, j, {
        let q = h[j] * inv;
        let qv = rint(fma(fma(-q, d, h[j]), inv, q)).max(-127.).min(127.);
        packed[j / 2 + j % 2 * 4] = qv.to_int_unchecked();
        qs += qv;
    });
    *a.add(wave * 32 + l) = transmute(packed);
    qs = sum(qs);
    if l == 0 {
        *sums.add(wave * 16) = qs;
    }
}
