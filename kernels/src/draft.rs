//! DFlash-2 draft model kernels: feature tap, BF16 projections, dynamic conv,
//! non-causal attention, top-16 selection, and candidate lattice decoding.

use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn tap(hidden: *const f32, features: *mut f32, slot: usize) {
    let i = idx();
    *features.add((i / 6656 * 5 + slot) * 6656 + i % 6656) = *hidden.add(i);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn dense(w: *const u16, x: *const f32, dst: *mut f32, n: usize) {
    let l = lane();
    let part = group() % 16;
    let row = group() / 16 * 16 + l % 16;
    let mut acc = F8::splat(0.);
    let x_row = x.add(l % 16 * 6656 + part * 16);
    let w_row = w.add(row * 6656 + part * 16);

    let mut g = 0;
    while g < 26 {
        let mut xv = [[Simd::<f32, 4>::splat(0.); 4]; 2];
        let mut wv = [[Simd::<u16, 8>::splat(0); 2]; 2];
        unroll!(2, u, {
            let off = (g + u) * 256;
            unroll!(4, i, {
                xv[u][i] = *x_row.add(off + i * 4).cast::<Simd<f32, 4>>();
            });
            unroll!(2, i, {
                wv[u][i] = *w_row.add(off + i * 8).cast::<Simd<u16, 8>>();
            });
        });
        sched(0);
        unroll!(2, u, {
            let a = H16::from_array(from_fn(|j| xv[u][j / 4][j % 4] as f16));
            let b = H16::from_array(from_fn(|j| bf(wv[u][j / 8][j % 8]) as f16));
            acc = mma(a, b, acc);
        });
        g += 2;
    }

    unroll!(8, j, {
        *dst.add((part * 16 + 2 * j + l / 16) * n + row) = acc[j];
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn conv(
    x: *const f32,
    delta: *const f32,
    base: *const u16,
    out: *mut f32,
    side: usize,
) {
    let i = idx();
    let (b, c) = (i / 6656, i % 6656);
    let delta = delta.add(b * 1664 + side * 832 + c / 16);
    let base = base.add(side * 13312 + c);
    let mut v = *x.add(i) * (*delta + bf(*base));
    if b != 0 {
        v = fma(*x.add(i - 6656), *delta.add(416) + bf(*base.add(6656)), v);
    }
    *out.add(i) = v + if side != 0 { *out.add(i) } else { 0. };
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn draft_kv(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    cache: *mut f16,
    qw: *const u16,
    kw: *const u16,
    start: usize,
    noise: usize,
    depths: u64,
) {
    let heads = if noise != 0 { 40 } else { 8 };
    let (b, r) = (group() / heads, group() % heads);
    let i = lane()
        + if r >= 8 {
            b * 4096 + (r - 8) * 128
        } else {
            b * 1024 + r * 128
        };
    let (src, weight) = if r >= 8 {
        (q as *const f32, qw)
    } else {
        (k, kw)
    };

    let mut vals = [0.; 4];
    let mut ss = 0.;
    unroll!(4, j, {
        let x = *src.add(i + 32 * j);
        vals[j] = x;
        ss = fma(x, x, ss);
    });
    let factor = rsq(fma(sum(ss), 1. / 128., 1e-5));
    unroll!(4, j, {
        vals[j] *= factor * bf(*weight.add(lane() + 32 * j));
    });

    let pos = start + b;
    attention::rotate(&mut vals, start + ((depths >> (4 * b)) & 15) as usize);
    unroll!(4, j, {
        if r >= 8 {
            *q.add(i + 32 * j) = vals[j];
        } else {
            let a = cache.add(pos % 2064 * 2048 + r * 128 + 32 * j + lane());
            *a = vals[j] as f16;
            *a.add(1024) = *v.add(i + 32 * j) as f16;
        }
    });
}

/// Compact one accepted branch in place. One lane owns a 16-byte column for
/// every row; increasing depth never overwrites a later source row.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn commit_path(
    local: *mut I4,
    global: *mut I4,
    draft: *mut I4,
    limit: usize,
    pos: usize,
    path: u64,
    depth: usize,
) {
    let i = idx();
    let (p, stride, ring) = if i < 39 * 64 {
        (local.add(i / 64 * 2064 * 64 + i % 64), 64, true)
    } else if i < 39 * 64 + 5 * 256 {
        let j = i - 39 * 64;
        (draft.add(j / 256 * 2064 * 256 + j % 256), 256, true)
    } else {
        let j = i - 39 * 64 - 5 * 256;
        if j >= 13 * 20 {
            return;
        }
        (global.add(j / 20 * limit * 20 + j % 20), 20, false)
    };
    for d in 1..=depth {
        let src = ((path >> (4 * d)) & 15) as usize;
        if src != d {
            let offset = |r| if ring { (pos + r) % 2064 } else { pos + r };
            *p.add(offset(d) * stride) = *p.add(offset(src) * stride);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn draft_attention(
    q: *const f32,
    cache: *const f16,
    out: *mut f32,
    start: usize,
) {
    let head = group() % 32 / 4;
    let mut acc = [0.; 4];
    let mut m = -1e30f32;
    let mut total = 0.;

    for t in start.saturating_sub(2048)..start + 16 {
        let p = cache.add(t % 2064 * 2048 + head * 128 + lane());
        let mut score = 0.;
        unroll!(4, j, {
            score = fma(
                *q.add(group() * 128 + lane() + 32 * j),
                *p.add(32 * j) as f32,
                score,
            );
        });
        let score = sum(score) * 0.08838834765;
        let next = m.max(score);
        let (r, s) = (ex(m - next), ex(score - next));
        unroll!(4, j, {
            acc[j] = fma(r, acc[j], s * *p.add(1024 + 32 * j) as f32);
        });
        m = next;
        total = fma(total, r, s);
    }

    unroll!(4, j, {
        *out.add(group() * 128 + lane() + 32 * j) = acc[j] / total;
    });
}

/// Hierarchical exact top-16 selection over tiles of up to 512 candidates per wave.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn top16(
    x: *const f32,
    ids: *const u32,
    scores: *mut f32,
    tokens: *mut u32,
    size: usize,
    tiles: usize,
) {
    assume(tiles > 0);
    let slot = group() / tiles;
    let tile = group() % tiles;
    let mut a = [-1e30; 16];
    let mut id = [0; 16];

    unroll!(16, j, {
        let i = tile * 512 + j * 32 + lane();
        let src = slot * size + i;
        if i < size {
            a[j] = *x.add(src);
            id[j] = if ids.is_null() {
                i as u32
            } else {
                *ids.add(src)
            };
        }
    });

    for k in 0..16 {
        let mut best = -1e30;
        let mut token = 0;
        unroll!(16, j, {
            if a[j] > best {
                best = a[j];
                token = id[j];
            }
        });
        let top = max(best);
        let win = min(if top == best { token as f32 } else { 202048. }) as u32;
        if lane() == 0 {
            *scores.add(group() * 16 + k) = top;
            *tokens.add(group() * 16 + k) = win;
        }
        unroll!(16, j, {
            if id[j] == win {
                a[j] = -1e30;
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn lattice(
    scores: *const f32,
    tokens: *const u32,
    proj: *const f32,
    prev: *const u16,
    next: *const u16,
    edges: *mut f32,
    anchor: usize,
) {
    let slot = group() / 256;
    let from = group() / 16 % 16;
    let to = group() % 16;
    let left = if slot == 0 {
        anchor
    } else {
        *tokens.add((slot - 1) * 16 + from) as usize
    };
    let right = *tokens.add(slot * 16 + to) as usize;

    let mut val = 0.;
    unroll!(8, j, {
        let i = lane() + j * 32;
        val = fma(
            bf(*prev.add(left * 256 + i)) * bf(*next.add(right * 256 + i)),
            *proj.add((slot + 1) * 256 + i),
            val,
        );
    });
    val = sum(val);
    if lane() == 0 {
        *edges.add(group()) = val + *scores.add(slot * 16 + to);
    }
}
