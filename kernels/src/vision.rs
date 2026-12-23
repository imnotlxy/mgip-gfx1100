//! Vision transformer (ViT) kernels: patch embedding, layer norm, WMMA linear, 2D RoPE, and attention.

use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn patch(
    pixels: *const f32,
    w: *const u16,
    table: *const u16,
    out: *mut f32,
    width: usize,
    height: usize,
) {
    assume(width > 0 && height > 0);
    let row = group() % 1536;
    let t = group() / 1536;
    let mut a = 0.;
    let mut k = lane();
    while k < 1176 {
        a = fma(*pixels.add(t * 1176 + k), bf(*w.add(row * 1176 + k)), a);
        k += 32;
    }
    a = sum(a);
    if lane() == 0 {
        let (dx, dy) = (32 / width, 32 / height);
        let p = (t / width * dy * 32 + t % width * dx) * 1536 + row;
        let (x, y) = ((dx - 1) * 1536, (dy - 1) * 32 * 1536);
        let at = |i| bf(*table.add(p + i));
        *out.add(group()) = a + 0.25 * (at(0) + at(x) + at(y) + at(x + y));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn layer_norm(
    src: *const f32,
    scale: *const u16,
    bias: *const u16,
    out: *mut f32,
) {
    let base = group() * 1536;
    let mut m = 0.;
    let mut ss = 0.;
    for j in 0..48 {
        m += *src.add(base + lane() + 32 * j);
    }
    m = sum(m) / 1536.;
    for j in 0..48 {
        let a = *src.add(base + lane() + 32 * j) - m;
        ss = fma(a, a, ss);
    }
    let r = rsq(fma(sum(ss), 1. / 1536., 1e-5));
    for j in 0..48 {
        let i = lane() + j * 32;
        *out.add(base + i) = fma(
            (*src.add(base + i) - m) * r,
            bf(*scale.add(i)),
            bf(*bias.add(i)),
        );
    }
}

/// ViT linear projection supporting BF16, symmetric INT8, and Q4 affine weights.
/// `mode`: 0 = store, 1 = residual add, 2 = approximate GELU.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vision_mm(
    w: *const u8,
    scale: *const f16,
    minimums: *const f16,
    bias: *const u16,
    x: *const f32,
    out: *mut f32,
    n: usize,
    k: usize,
    mode: usize,
) {
    assume(n > 0);
    let row = group() * 16 % n + lane() % 16;
    let t = group() * 16 / n * 16;
    let mut acc = F8::splat(0.);
    let mut c = 0;

    while c < k {
        let index = row * k + c;
        let a = H16::from_array(from_fn(|j| *x.add((t + lane() % 16) * k + c + j) as f16));
        let b = if scale.is_null() {
            H16::from_array(from_fn(|j| bf(*w.cast::<u16>().add(index + j)) as f16))
        } else {
            let d = *scale.add(index / 32) as f32;
            if minimums.is_null() {
                H16::from_array(from_fn(|j| {
                    (d * *w.cast::<i8>().add(index + j) as f32) as f16
                }))
            } else {
                let m = *minimums.add(index / 32) as f32;
                H16::from_array(from_fn(|j| {
                    fma(
                        d,
                        ((*w.add((index + j) / 2) >> (4 * (j % 2))) & 15) as f32,
                        m,
                    ) as f16
                }))
            }
        };
        acc = mma(a, b, acc);
        c += 16;
    }

    unroll!(8, j, {
        let i = (t + 2 * j + lane() / 16) * n + row;
        let mut v = acc[j]
            + if bias.is_null() {
                0.
            } else {
                bf(*bias.add(row))
            };
        if mode == 1 {
            v += *out.add(i);
        }
        if mode == 2 {
            v *= sigmoid(1.5957691216 * fma(0.044715 * v * v, v, v));
        }
        *out.add(i) = v;
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vision_rope(q: *mut f32, k: *mut f32, width: usize) {
    assume(width > 0);
    let (h, c) = (idx() / 48, idx() % 48);
    let i = h * 96 + c;
    let t = h / 16;
    let coord = if c < 24 { t % width } else { t / width } + 1;
    let a = coord as f32 * exp2(-13.28771238 * ((c % 24) as f32) / 24.) * 0.15915494309;
    let a = a - floor(a);
    let (co, si) = (cos(a), sin(a));
    for p in [q, k] {
        let (x, y) = (*p.add(i), *p.add(i + 48));
        *p.add(i) = fma(co, x, -si * y);
        *p.add(i + 48) = fma(si, x, co * y);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vision_attn(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    patches: usize,
) {
    let base = group() * 96 + lane();
    let mut m = -1e30f32;
    let mut total = 0.;
    let mut acc = [0.; 3];

    for t in 0..patches {
        let i = t * 1536 + group() % 16 * 96 + lane();
        let mut score = 0.;
        for j in 0..3 {
            score = fma(*q.add(base + j * 32), *k.add(i + j * 32), score);
        }
        // Head dim = 96 -> scale = 1 / sqrt(96).
        let score = sum(score) * 0.1020620726;
        let next = m.max(score);
        let (r, s) = (ex(m - next), ex(score - next));
        for j in 0..3 {
            acc[j] = fma(r, acc[j], s * *v.add(i + j * 32));
        }
        m = next;
        total = fma(total, r, s);
    }

    for j in 0..3 {
        *out.add(base + 32 * j) = acc[j] / total;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn shuffle_pixels(
    src: *const f32,
    dst: *mut f32,
    width: usize,
    pool: usize,
) {
    assume(pool == 1 || pool == 2);
    let i = idx();
    let (t, c, p) = (i / 6144, i % 6144 / 4, i % 4);
    let w = width / (2 * pool);
    assume(w > 0);
    let patch = ((t / w * 2 + p / 2) * width + t % w * 2 + p % 2) * pool;
    let j = patch * 1536 + c;
    let at = |r| *src.add(j + r * 1536);
    *dst.add(i) = if pool == 2 {
        0.25 * (at(0) + at(1) + at(width) + at(width + 1))
    } else {
        at(0)
    };
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn copy_patch(src: *const f32, dst: *mut f32) {
    *dst.add(idx()) = *src.add(idx());
}
