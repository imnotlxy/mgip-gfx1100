//! Embeddings, RMSNorm, SwiGLU, KV-cache preparation (FP16 local / Q4_1 global), and attention.

use super::*;

const RING: usize = 2064;

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn embed(
    w: *const u8,
    s: *const f16,
    z: *const f16,
    out: *mut f32,
    anchor: usize,
    candidates: *const u32,
) {
    let row = group() / 208;
    let token = if row == 0 {
        anchor
    } else if candidates.is_null() {
        // Draft mask token ID when proposing without candidate tokens.
        201818
    } else {
        (*candidates.add(row - 1) as usize).min(202047)
    };
    let i = token * 6656 + idx() % 6656;
    let code = (*w.add(i / 2) >> (4 * (i % 2))) & 15;
    *out.add(idx()) = round_bf((code as f32 + *z.add(i / 256) as f32) * *s.add(i / 256) as f32);
}

/// RMSNorm over `D = 6656`.
/// `mode`: 0 = unit scale, 1 = `1 + w`, 2 = residual add with `1 + w` (`eps = 1e-8`), 3 = `w`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn norm(x: *const f32, w: *const u16, out: *mut f32, mode: usize) {
    let base = group() / 16 * 6656;
    let x = x.add(base);
    let out = out.add(base);
    let mut a = 0.;
    for block in 0..13 {
        unroll!(16, j, {
            let v = *x.add((block * 16 + j) * 32 + lane());
            a = fma(v, v, a);
        });
    }
    let inv = rsq(fma(sum(a), 1. / 6656., if mode == 2 { 1e-8 } else { 1e-5 }));
    for stripe in 0..13 {
        let i = group() % 16 * 32 + lane() + stripe * 512;
        let scale = if mode == 0 {
            1.
        } else {
            bf(*w.add(i)) + if mode == 3 { 0. } else { 1. }
        };
        *out.add(i) = fma(
            *x.add(i) * inv,
            scale,
            if mode == 2 { *out.add(i) } else { 0. },
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn swiglu(gate: *mut f32, up: *const f32) {
    let i = idx();
    let v = *gate.add(i);
    *gate.add(i) = v * sigmoid(v) * *up.add(i);
}

/// Q4_1 block for global NoPE KV cache: 32 values with FP16 step, FP16 min, and 16 packed bytes.
#[repr(C)]
struct Block {
    d: f16,
    m: f16,
    q: [u8; 16],
}

const _: () = assert!(size_of::<Block>() == 20);

#[inline(always)]
unsafe fn store(p: *mut Block, x: f32) {
    let lo = min(x);
    let d = (max(x) - lo) / 15.;
    let q = if d > 0. {
        ((x - lo) / d + 0.5) as u32
    } else {
        0
    };
    let hi = perm((tid() ^ 16) * 4, q);
    if lane() == 0 {
        (*p).d = d as f16;
        (*p).m = lo as f16;
    }
    if lane() < 16 {
        (*p).q[lane()] = (q | (hi << 4)) as u8;
    }
}

#[inline(always)]
unsafe fn unpack(p: *const Block, i: usize) -> f32 {
    let p = p.add(i / 32);
    let q = ((*p).q[i % 16] >> ((i & 16) >> 2)) & 15;
    fma((*p).d as f32, q as f32, (*p).m as f32)
}

#[inline(always)]
pub(super) unsafe fn rotate(v: &mut [f32; 4], pos: usize) {
    unroll!(2, j, {
        let a = pos as f32
            * exp2(-18.93156857 * ((lane() + 32 * j) as f32) / 64.)
            * (0.5 * core::f32::consts::FRAC_1_PI);
        let a = a - floor(a);
        let (c, s) = (cos(a), sin(a));
        let (x, y) = (v[j], v[j + 2]);
        v[j] = fma(c, x, -s * y);
        v[j + 2] = fma(s, x, c * y);
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn prepare(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    cache: *mut u8,
    pos: usize,
    full: usize,
) {
    prepare_inner::<false>(q, k, v, cache, pos, full, pos);
}

#[inline(always)]
unsafe fn join(p: *const f32) -> f32 {
    *p + *p.add(8704) + *p.add(17408) + *p.add(26112)
}

/// Multi-wave Q/G/K/V normalization, RoPE, and KV store executed by the last workgroup of `qgkv`.
#[inline(always)]
pub(super) unsafe fn prepare_kv_q_g_wave(
    q_out: *mut f32,
    g_out: *mut f32,
    parts: *const f32,
    cache: *mut u8,
    pos: usize,
    full: usize,
    wave: usize,
    l: usize,
) {
    if wave < 2 {
        let h_base = wave * 128 + l;
        let mut kv = [0.; 4];
        let mut ss = 0.;
        unroll!(4, j, {
            let x = join(parts.add(8192 + h_base + j * 32));
            kv[j] = x;
            ss = fma(x, x, ss);
        });
        let factor = rsq(fma(sum(ss), 1. / 128., 1e-5));
        for x in &mut kv {
            *x *= factor;
        }
        if full == 0 {
            unroll!(2, j, {
                let a = pos as f32
                    * exp2(-18.93156857 * ((l + 32 * j) as f32) / 64.)
                    * (0.5 * core::f32::consts::FRAC_1_PI);
                let a = a - floor(a);
                let (c, s) = (cos(a), sin(a));
                let (x, y) = (kv[j], kv[j + 2]);
                kv[j] = fma(c, x, -s * y);
                kv[j + 2] = fma(s, x, c * y);
            });
        }
        unroll!(4, j, {
            let h = h_base + j * 32;
            let vv = join(parts.add(8448 + h));
            if full != 0 {
                let p = cache.cast::<Block>().add(pos * 16 + h / 32);
                let store_b = |pb: *mut Block, x: f32| {
                    let lo = min(x);
                    let d = (max(x) - lo) / 15.;
                    let q = if d > 0. {
                        ((x - lo) / d + 0.5) as u32
                    } else {
                        0
                    };
                    let hi = perm(((l ^ 16) * 4) as u32, q);
                    if l == 0 {
                        (*pb).d = d as f16;
                        (*pb).m = lo as f16;
                    }
                    if l < 16 {
                        (*pb).q[l] = (q | (hi << 4)) as u8;
                    }
                };
                store_b(p, kv[j]);
                store_b(p.add(8), vv);
            } else {
                let p = cache.cast::<f16>().add(pos % RING * 512 + h);
                *p = kv[j] as f16;
                *p.add(256) = vv as f16;
            }
        });
    }

    if wave < 16 {
        unroll!(2, h, {
            let q_base = (wave + h * 16) * 128 + l;
            let mut qv = [0.; 4];
            let mut ss = 0.;
            unroll!(4, j, {
                let x = join(parts.add(q_base + j * 32));
                qv[j] = x;
                ss = fma(x, x, ss);
                *g_out.add(q_base + j * 32) = join(parts.add(4096 + q_base + j * 32));
            });
            let factor = rsq(fma(sum(ss), 1. / 128., 1e-5)) * 3.87;
            for x in &mut qv {
                *x *= factor;
            }
            if full == 0 {
                unroll!(2, j, {
                    let a = pos as f32
                        * exp2(-18.93156857 * ((l + 32 * j) as f32) / 64.)
                        * (0.5 * core::f32::consts::FRAC_1_PI);
                    let a = a - floor(a);
                    let (c, s) = (cos(a), sin(a));
                    let (x, y) = (qv[j], qv[j + 2]);
                    qv[j] = fma(c, x, -s * y);
                    qv[j + 2] = fma(s, x, c * y);
                });
            }
            unroll!(4, j, {
                *q_out.add(q_base + j * 32) = qv[j];
            });
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn prepare_qgkv(
    q: *mut f32,
    g: *mut f32,
    parts: *const f32,
    cache: *mut u8,
    pos: usize,
    full: usize,
    depths: u64,
) {
    let b = group() / 162;
    let parts = parts.add(b * 4 * 8704);
    if group() % 162 >= 34 {
        let i = (group() % 162 - 34) * 32 + lane();
        *g.add(b * 4096 + i) = join(parts.add(4096 + i));
        return;
    }
    prepare_inner::<true>(
        q.add(b * 4096),
        parts,
        parts.add(8448),
        cache,
        pos + b,
        full,
        pos + ((depths >> (4 * b)) & 15) as usize,
    );
}

#[inline(always)]
unsafe fn prepare_inner<const SPLIT: bool>(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    cache: *mut u8,
    pos: usize,
    full: usize,
    rope_pos: usize,
) {
    let (b, r) = if SPLIT {
        (0, group() % 162)
    } else {
        (group() / 34, group() % 34)
    };
    let pos = pos + b;
    let i = if r < 32 {
        b * 4096 + r * 128 + lane()
    } else {
        b * 256 + (r - 32) * 128 + lane()
    };
    let src = if SPLIT {
        k.add(if r < 32 { 0 } else { 8192 })
    } else if r < 32 {
        q as *const f32
    } else {
        k
    };
    let load = |p: *const f32| if SPLIT { join(p) } else { *p };

    let mut vals = [0.; 4];
    let mut ss = 0.;
    unroll!(4, j, {
        let x = load(src.add(i + j * 32));
        vals[j] = x;
        ss = fma(x, x, ss);
    });
    let factor = rsq(fma(sum(ss), 1. / 128., 1e-5)) * if r < 32 { 3.87 } else { 1. };
    for x in &mut vals {
        *x *= factor;
    }
    if full == 0 {
        rotate(&mut vals, rope_pos + b);
    }

    unroll!(4, j, {
        let h = i + j * 32;
        if r < 32 {
            *q.add(h) = vals[j];
        } else if full != 0 {
            let p = cache.cast::<Block>().add(pos * 16 + h % 256 / 32);
            store(p, vals[j]);
            store(p.add(8), load(v.add(h)));
        } else {
            let p = cache.cast::<f16>().add(pos % RING * 512 + h % 256);
            *p = vals[j] as f16;
            *p.add(256) = load(v.add(h)) as f16;
        }
    });
}

#[inline(always)]
unsafe fn span(pos: usize, full: bool, part: usize, splits: usize) -> (usize, usize) {
    assume(splits > 0);
    let start = if full {
        0
    } else {
        (pos + 1).saturating_sub(2048)
    };
    let len = pos + 1 - start;
    (
        start + len * part / splits,
        start + len * (part + 1) / splits,
    )
}

#[inline(always)]
unsafe fn finish(gate: *mut f32, row: usize, acc: [f32; 4], total: f32) {
    unroll!(4, j, {
        let p = gate.add(row * 128 + lane() + j * 32);
        *p = sigmoid(*p) * acc[j] / total;
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn attention(
    q: *const f32,
    cache: *const u8,
    gate: *mut f32,
    pos: usize,
    full: usize,
    parts: *mut f32,
    splits: usize,
) {
    assume(splits > 0);
    let row = group() / splits;
    let head = row % 32 / 16;
    let (start, end) = span(pos + row / 32, full != 0, group() % splits, splits);
    if end - start <= 8 && splits > 1 {
        let out = parts.add(group() * 132);
        if full != 0 {
            short::<true>(q.add(row * 128), cache, out, head, start, end);
        } else {
            short::<false>(q.add(row * 128), cache, out, head, start, end);
        }
        return;
    }

    let mut acc = [0.; 4];
    let mut m = -1e30f32;
    let mut total = 0.;
    for t in start..end {
        let mut dot = 0.;
        let mut values = [0.; 4];
        unroll!(4, j, {
            let i = head * 128 + lane() + j * 32;
            let (k, v) = if full != 0 {
                let p = cache.cast::<Block>().add(t * 16);
                (unpack(p, i), unpack(p.add(8), i))
            } else {
                let p = cache.cast::<f16>().add(t % RING * 512 + i);
                (*p as f32, *p.add(256) as f32)
            };
            dot = fma(*q.add(row * 128 + lane() + 32 * j), k, dot);
            values[j] = v;
        });
        let score = sum(dot) * 0.08838834765;
        let next = m.max(score);
        let (r, p) = (ex(m - next), ex(score - next));
        unroll!(4, j, {
            acc[j] = fma(r, acc[j], p * values[j]);
        });
        m = next;
        total = fma(total, r, p);
    }

    if splits == 1 {
        finish(gate, row, acc, total);
    } else {
        let p = parts.add(group() * 132);
        if lane() == 0 {
            *p.add(128) = m;
            *p.add(129) = total;
        }
        unroll!(4, j, {
            *p.add(lane() + j * 32) = acc[j];
        });
    }
}

/// Map a logical position to the query's ancestor. Prefix KV is already contiguous.
#[inline(always)]
fn tree_slot(t: usize, base: usize, path: u64) -> usize {
    if t < base {
        t
    } else {
        base + ((path >> ((t - base) * 4)) & 15) as usize
    }
}

/// Evaluate up to 8 keys per split with all K/V loads hoisted before the softmax reductions.
#[inline(always)]
unsafe fn short_l<const FULL: bool>(
    q: *const f32,
    cache: *const u8,
    out: *mut f32,
    head: usize,
    start: usize,
    end: usize,
    l: usize,
    base: usize,
    path: u64,
) {
    let mut scores = [0.; 8];
    let mut values = [[0.; 4]; 8];
    unroll!(8, u, {
        let t = tree_slot((start + u).min(end - 1), base, path);
        let mut dot = 0.;
        unroll!(4, j, {
            let i = head * 128 + l + j * 32;
            let (k, v) = if FULL {
                let p = cache.cast::<Block>().add(t * 16);
                (unpack(p, i), unpack(p.add(8), i))
            } else {
                let p = cache.cast::<f16>().add(t % RING * 512 + i);
                (*p as f32, *p.add(256) as f32)
            };
            dot = fma(*q.add(l + 32 * j), k, dot);
            values[u][j] = v;
        });
        scores[u] = dot;
    });

    let mut m = -1e30f32;
    unroll!(8, u, {
        let x = sum(scores[u]) * 0.08838834765;
        scores[u] = if start + u < end { x } else { -1e30 };
        m = m.max(scores[u]);
    });

    let mut acc = [0.; 4];
    let mut total = 0.;
    unroll!(8, u, {
        let p = ex(scores[u] - m);
        total += p;
        unroll!(4, j, {
            acc[j] = fma(p, values[u][j], acc[j]);
        });
    });

    if l == 0 {
        *out.add(128) = m;
        *out.add(129) = total;
    }
    unroll!(4, j, {
        *out.add(l + j * 32) = acc[j];
    });
}

#[inline(always)]
unsafe fn short<const FULL: bool>(
    q: *const f32,
    cache: *const u8,
    out: *mut f32,
    head: usize,
    start: usize,
    end: usize,
) {
    short_l::<FULL>(q, cache, out, head, start, end, lane(), usize::MAX, 0);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn attention_var(
    q: *const f32,
    cache: *const u8,
    pos: usize,
    full: usize,
    parts: *mut f32,
    max_splits: usize,
    depths: u64,
    paths: *const u64,
) {
    assume(max_splits > 0);
    let row = group() / max_splits;
    let part = group() % max_splits;
    let row_pos = pos + ((depths >> (4 * (row / 32))) & 15) as usize;
    let row_splits = (row_pos + 1).div_ceil(8);
    if part >= row_splits {
        return;
    }
    let head = row % 32 / 16;
    let (start, end) = span(row_pos, full != 0, part, row_splits);
    let out = parts.add((row * max_splits + part) * 132);
    let path = if paths.is_null() || end <= pos {
        0xfedc_ba98_7654_3210
    } else {
        *paths.add(row / 32)
    };
    if full != 0 {
        short_l::<true>(
            q.add(row * 128),
            cache,
            out,
            head,
            start,
            end,
            lane(),
            pos,
            path,
        );
    } else {
        short_l::<false>(
            q.add(row * 128),
            cache,
            out,
            head,
            start,
            end,
            lane(),
            pos,
            path,
        );
    }
}

/// Fused single-token short attention + `merge_quant` using an atomic grid-completion counter.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn attention_merge_quant(
    q: *const f32,
    cache: *const u8,
    gate: *const f32,
    pos: usize,
    full: usize,
    parts: *mut f32,
    splits: usize,
    a: *mut U2,
    sums: *mut f32,
    scale: *mut f32,
    counter: *const core::sync::atomic::AtomicU32,
) {
    use core::sync::atomic::{Ordering, fence};
    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.amdgcn.s.barrier"]
        fn s_barrier();
    }

    assume(splits >= 2);
    let id = tid() as usize;
    let wave = id / 32;
    let l = id % 32;
    let wg = group();
    let part = wg % splits;
    let head = wg / splits;
    let row = head * 16 + wave;
    let (start, end) = span(pos, full != 0, part, splits);
    let out = parts.add((row * splits + part) * 132);
    if full != 0 {
        short_l::<true>(
            q.add(row * 128),
            cache,
            out,
            head,
            start,
            end,
            l,
            usize::MAX,
            0,
        );
    } else {
        short_l::<false>(
            q.add(row * 128),
            cache,
            out,
            head,
            start,
            end,
            l,
            usize::MAX,
            0,
        );
    }

    s_barrier();
    fence(Ordering::Release);
    let lds = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<f32>();
    let flag = lds.add(32).cast::<u32>();
    let target = (2 * splits - 1) as u32;
    if id == 0 {
        let old = (*counter).fetch_add(1, Ordering::AcqRel);
        let is_last = (old == target) as u32;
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

    let mrow = id / 16;
    let base = id % 16 * 8;
    let mut acc = [0.; 8];
    let mut m = -1e30f32;
    let mut total = 0.;
    let mut block = 0;
    while block < splits {
        unroll!(4, u, {
            let s = block + u;
            let p = parts.add((mrow * splits + s.min(splits - 1)) * 132);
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
    let gv = *gate.add(mrow * 128 + base).cast::<F8>();
    unroll!(8, j, {
        acc[j] = sigmoid(gv[j]) * acc[j] / total;
        peak = peak.max(acc[j].abs());
    });
    let wpeak = max(peak);
    if l == 0 {
        *lds.add(wave) = wpeak;
    }
    s_barrier();

    let mx = if l < 16 { *lds.add(l) } else { 0. };
    let d = (max(mx) / 127.).max(5.9604645e-8) as f16 as f32;
    if id == 0 {
        *scale = d;
    }

    let inv = 1. / d;
    let mut packed = [0i8; 8];
    let mut s = 0.;
    unroll!(8, j, {
        let qv = acc[j] * inv;
        let v = rint(fma(fma(-qv, d, acc[j]), inv, qv)).max(-127.).min(127.);
        packed[j / 2 + j % 2 * 4] = v.to_int_unchecked();
        s += v;
    });
    *a.add(wave * 32 + l) = transmute(packed);
    s = sum(s);
    if l == 0 {
        *sums.add(wave * 16) = s;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn merge_attention(
    parts: *const f32,
    gate: *mut f32,
    splits: usize,
) {
    merge::<false>(parts, gate, splits);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn draft_merge(parts: *const f32, out: *mut f32, splits: usize) {
    merge::<true>(parts, out, splits);
}

#[inline(always)]
unsafe fn merge<const DRAFT: bool>(parts: *const f32, gate: *mut f32, splits: usize) {
    let mut acc = [0.; 4];
    let mut m = -1e30f32;
    let mut total = 0.;
    for s in 0..splits {
        let p = parts.add((group() * splits + s) * 132);
        let v = *p.add(128);
        let next = m.max(v);
        let (r, w) = (ex(m - next), ex(v - next));
        m = next;
        total = fma(total, r, w * *p.add(129));
        unroll!(4, j, {
            acc[j] = fma(acc[j], r, w * *p.add(lane() + j * 32));
        });
    }
    if DRAFT {
        unroll!(4, j, {
            *gate.add(group() * 128 + lane() + 32 * j) = acc[j] / total;
        });
    } else {
        finish(gate, group(), acc, total);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa(
    q: *const f32,
    cache: *const u8,
    parts: *mut f32,
    pos: usize,
    full: usize,
    splits: usize,
) {
    assume(splits > 0);
    let pos = pos + group() / splits / 2;
    if full != 0 {
        gqa_body::<true, false>(q, cache, parts, pos, splits, usize::MAX, 0)
    } else {
        gqa_body::<false, false>(q, cache, parts, pos, splits, usize::MAX, 0)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn tree_gqa(
    q: *const f32,
    cache: *const u8,
    parts: *mut f32,
    base: usize,
    full: usize,
    splits: usize,
    depths: u64,
    paths: *const u64,
) {
    assume(splits > 0);
    let row = group() / splits / 2;
    let pos = base + ((depths >> (4 * row)) & 15) as usize;
    let path = *paths.add(row);
    if full != 0 {
        gqa_body::<true, false>(q, cache, parts, pos, splits, base, path)
    } else {
        gqa_body::<false, false>(q, cache, parts, pos, splits, base, path)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn draft_gqa(
    q: *const f32,
    cache: *const u8,
    parts: *mut f32,
    start: usize,
    splits: usize,
) {
    gqa_body::<false, true>(q, cache, parts, start, splits, usize::MAX, 0);
}

/// WMMA grouped-query attention: each wave evaluates 16 queries sharing one KV head,
/// with the two wave halves owning the even and odd rows of each 16x16 WMMA tile.
#[inline(always)]
unsafe fn gqa_body<const FULL: bool, const DRAFT: bool>(
    q: *const f32,
    cache: *const u8,
    parts: *mut f32,
    pos: usize,
    splits: usize,
    base: usize,
    path: u64,
) {
    assume(splits > 0);
    let g = group() / splits;
    let part = group() % splits;
    let head = if DRAFT { g / 4 } else { g % 2 };
    let stride = if DRAFT { 2048 } else { 512 };
    let (mut t, end) = if DRAFT {
        let base = pos.saturating_sub(2048);
        let len = pos + 16 - base;
        (base + len * part / splits, base + len * (part + 1) / splits)
    } else {
        span(pos, FULL, part, splits)
    };

    let col = lane() % 16;
    let side = lane() / 16;
    let query = if DRAFT { col * 32 + g } else { g * 16 + col };
    let mut acc = [F8::splat(0.); 8];
    let mut m = -1e30f32;
    let mut total = 0.;

    while t < end {
        let kt = tree_slot((t + col).min(end - 1), base, path);
        let mut scores = F8::splat(0.);
        for c in 0..4 {
            let (a0, a1) = if FULL {
                let p = cache.cast::<Block>().add(kt * 16 + head * 4 + c);
                let b = (*p).q;
                let d = (*p).d as f32;
                let z = (*p).m as f32;
                (
                    H16::from_array(from_fn(|j| fma(d, (b[j] & 15) as f32, z) as f16)),
                    H16::from_array(from_fn(|j| fma(d, (b[j] >> 4) as f32, z) as f16)),
                )
            } else {
                let keys = cache
                    .cast::<H16>()
                    .add(kt % RING * (stride / 16) + head * 8 + c * 2);
                (*keys, *keys.add(1))
            };
            let b = |offset| {
                H16::from_array(from_fn(|j| {
                    *q.add(query * 128 + c * 32 + offset + j) as f16
                }))
            };
            scores = mma(a0, b(0), scores);
            scores = mma(a1, b(16), scores);
        }

        let mut next = m;
        unroll!(8, j, {
            scores[j] = if t + 2 * j + side < end {
                scores[j] * 0.08838834765
            } else {
                -1e30
            };
            next = next.max(scores[j]);
        });
        next = next.max(swap(next, 16));

        let r = ex(m - next);
        let mut subtotal = 0.;
        let mut prob = H16::splat(0.);
        unroll!(8, j, {
            let p = ex(scores[j] - next);
            let other = swap(p, 16);
            prob[2 * j] = if side == 0 { p } else { other } as f16;
            prob[2 * j + 1] = if side == 0 { other } else { p } as f16;
            subtotal += p;
        });
        total = fma(total, r, subtotal + swap(subtotal, 16));
        m = next;

        unroll!(4, c, {
            let mut lo = H16::splat(0.);
            let mut hi = H16::splat(0.);
            unroll!(16, j, {
                let vt = tree_slot((t + j).min(end - 1), base, path);
                if FULL {
                    let p = cache.cast::<Block>().add(vt * 16 + 8 + head * 4 + c);
                    let bits = (*p).q[col];
                    let d = (*p).d as f32;
                    let z = (*p).m as f32;
                    lo[j] = fma(d, (bits & 15) as f32, z) as f16;
                    hi[j] = fma(d, (bits >> 4) as f32, z) as f16;
                } else {
                    let p = cache
                        .cast::<f16>()
                        .add(vt % RING * stride + stride / 2 + head * 128 + c * 32 + col);
                    lo[j] = *p;
                    hi[j] = *p.add(16);
                }
            });
            acc[2 * c] = mma(lo, prob, acc[2 * c] * F8::splat(r));
            acc[2 * c + 1] = mma(hi, prob, acc[2 * c + 1] * F8::splat(r));
        });
        t += 16;
    }

    let p = parts.add((query * splits + part) * 132);
    if side == 0 {
        *p.add(128) = m;
        *p.add(129) = total;
    }
    unroll!(8, c, {
        unroll!(8, j, {
            *p.add(c * 16 + 2 * j + side) = acc[c][j];
        });
    });
}
