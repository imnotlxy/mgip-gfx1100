//! On-device numerical verification tests for the gfx1100 HSACO kernels.
//! Runs without model weights using synthetic inputs.

use super::*;

fn buffer(values: &[f32]) -> u64 {
    let ptr = alloc(std::mem::size_of_val(values));
    upload(ptr, values);
    ptr
}

#[test]
#[ignore = "requires a gfx1100 GPU and access to /dev/kfd"]
fn gpu_math() {
    init();
    integer_matrix();
    draft_filters();
    draft_selector();
    draft_window();
    fused_quant();
    merge_long();
    for full in [0, 1] {
        kv_window(full);
        compare_attention(full);
    }
}

/// Verify fused residual/SwiGLU/attention-merge quantizers match the unfused reference path.
fn fused_quant() {
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    let mut rng = SmallRng::seed_from_u64(123);
    let mut random = |n| {
        buffer(
            &(0..n)
                .map(|_| rng.random_range(-2f32..2.))
                .collect::<Vec<_>>(),
        )
    };
    let x = random(16 * 19968);
    let y = random(16 * 19968);
    let tmp = alloc(16 * 19968 * 4);
    let weights = buffer(&[0.; 3328]);
    let parts = random(16 * 32 * 9 * 132);
    let dst = || [alloc(16 * 19968), alloc(16 * 78 * 4), alloc(64)];
    let [a, b, d] = dst();
    let reference = dst();

    let compare = |groups: usize, src: u64| {
        let [packed, sums, scale] = reference;
        Kernel::get(c"activation_scale.kd").run(16, &[src, scale, groups as u64]);
        Kernel::get(c"quantize_a.kd").run(
            16 * groups as u32,
            &[src, packed, sums, scale, groups as u64, 0],
        );
        flush();
        for (ptr, want, n) in [
            (d, scale, 16),
            (b, sums, groups * 16),
            (a, packed, groups * 16 * 64),
        ] {
            let mut left = vec![0.; n];
            let mut right = vec![0.; n];
            read(ptr, &mut left);
            read(want, &mut right);
            for (i, (v, w)) in left.iter().zip(&right).enumerate() {
                assert_eq!(v.to_bits(), w.to_bits(), "groups={groups}, n={n}, i={i}");
            }
        }
    };

    let projections = random(4 * 16 * 6656);
    let reference_hidden = alloc(16 * 6656 * 4);
    copy(reference_hidden, y, 16 * 6656 * 4);
    Kernel::get(c"combine.kd").run(16 * 6656 / 32, &[projections, tmp, 6656, 4]);
    Kernel::get(c"residual_quant.kd").run_lds(
        16,
        26,
        384,
        &[tmp, weights, reference_hidden, weights, a, b, d, 1, 0],
    );
    Kernel::get(c"residual_quant.kd").run_lds(
        16,
        26,
        384,
        &[projections, weights, y, weights, a, b, d, 4, 0],
    );
    flush();

    let mut direct = vec![0.; 16 * 6656];
    let mut fused = direct.clone();
    read(reference_hidden, &mut direct);
    read(y, &mut fused);
    assert_eq!(direct, fused);

    Kernel::get(c"norm.kd").run(256, &[y, weights, tmp, 1]);
    compare(26, tmp);

    Kernel::get(c"swiglu_quant.kd").run_lds(16, 26, 128, &[x, y, a, b, d, 0]);
    Kernel::get(c"swiglu.kd").run(16 * 19968 / 32, &[x, y]);
    compare(78, x);

    Kernel::get(c"merge_quant.kd").run_lds(16, 16, 128, &[parts, y, 9, a, b, d, 0]);
    Kernel::get(c"merge_attention.kd").run(512, &[parts, y, 9]);
    compare(16, y);
}

fn merge_long() {
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    let mut rng = SmallRng::seed_from_u64(73);
    let mut v: Vec<f32> = (0..32 * 256 * 132)
        .map(|_| rng.random_range(-3f32..3.))
        .collect();
    for p in v.as_chunks_mut::<132>().0 {
        p[128] *= 5.;
        p[129] = 1. + p[129].abs();
    }
    let parts = buffer(&v);

    for splits in [129, 237, 256] {
        let serial = buffer(&[1.; 4096]);
        let parallel = buffer(&[1.; 4096]);
        Kernel::get(c"merge_attention.kd").run(32, &[parts, serial, splits]);
        Kernel::get(c"merge_long.kd").run_lds(32, 16, 16 * 132 * 4, &[parts, parallel, splits]);
        flush();

        let mut left = [0.; 4096];
        let mut right = left;
        read(serial, &mut left);
        read(parallel, &mut right);
        for (x, y) in left.into_iter().zip(right) {
            assert!((x - y).abs() < 2e-6, "merge {splits}: {x} vs {y}");
        }
    }
}

fn draft_filters() {
    const D: usize = 6656;
    let input: Vec<f32> = (0..16 * D).map(|i| (i % 13) as f32 - 6.).collect();
    let delta: Vec<f32> = (0..16 * 1664).map(|i| (i % 7) as f32 - 3.).collect();
    let base = buffer(&vec![f32::from_bits(0x3f803f80); 2 * D]);
    let x = buffer(&input);
    let coeff = buffer(&delta);
    let y = alloc(input.len() * 4);
    let mut expected = vec![0.; input.len()];
    let mut out = expected.clone();

    for side in 0..2 {
        Kernel::get(c"conv.kd").run(3328, &[x, coeff, base, y, side as u64]);
        flush();
        read(y, &mut out);
        for row in 0..16 {
            for c in 0..D {
                for tap in 0..=row.min(1) {
                    let weight = delta[((row * 2 + side) * 2 + tap) * 416 + c / 16] + 1.;
                    expected[row * D + c] += input[(row - tap) * D + c] * weight;
                }
            }
        }
        assert_eq!(out, expected);
    }
}

fn draft_window() {
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    let mut rng = SmallRng::seed_from_u64(784);
    let mut data = |n| {
        buffer(
            &(0..n)
                .map(|_| rng.random_range(-1f32..1.))
                .collect::<Vec<_>>(),
        )
    };
    let q = data(16 * 4096);
    let k = data(16 * 1024);
    let v = data(16 * 1024);
    let norm = buffer(&[f32::from_bits(0x3f803f80); 64]);
    let cache = alloc(2064 * 4096);
    let parts = alloc(512 * 33 * 132 * 4);
    let reference = alloc(16 * 4096 * 4);
    let actual = alloc(16 * 4096 * 4);

    for pos in (0..2080).step_by(16) {
        Kernel::get(c"draft_kv.kd").run(128, &[q, k, v, cache, norm, norm, pos, 0]);
    }
    for pos in [83u64, 2077] {
        let n = (pos.min(2048) + 16).div_ceil(64);
        Kernel::get(c"draft_attention.kd").run(512, &[q, cache, reference, pos]);
        Kernel::get(c"draft_gqa.kd").run(32 * n as u32, &[q, cache, parts, pos, n]);
        Kernel::get(c"draft_merge.kd").run(512, &[parts, actual, n]);
        flush();

        let mut x = vec![0.; 16 * 4096];
        let mut y = x.clone();
        read(reference, &mut x);
        read(actual, &mut y);
        for (i, (a, b)) in x.into_iter().zip(y).enumerate() {
            assert!((a - b).abs() < 0.002, "draft {pos} element {i}: {a} vs {b}");
        }
    }
}

fn draft_selector() {
    // Synthetic BF16 codebooks with one nonzero coordinate per token.
    let mut table = vec![0f32; 16 * 128];
    for id in 0..16 {
        table[id * 128 + id / 2] = f32::from_bits(0x3f80 << (16 * (id % 2)));
    }
    let codes = buffer(&table);
    let ids = buffer(&(0..240).map(|i| f32::from_bits(i % 16)).collect::<Vec<_>>());
    let scores = buffer(&(0..240).map(|i| (i % 16) as f32).collect::<Vec<_>>());
    let proj = buffer(
        &(0..16 * 256)
            .map(|i| if i / 256 == 7 { -32. } else { 32. })
            .collect::<Vec<_>>(),
    );
    let edges = alloc(15 * 256 * 4);
    let out = alloc(15 * 4);

    Kernel::get(c"lattice.kd").run(15 * 256, &[scores, ids, proj, codes, codes, edges, 3]);
    Kernel::get(c"follow.kd").run(1, &[edges, ids, out]);
    flush();

    let mut tokens = [0.; 15];
    read(out, &mut tokens);
    for (row, v) in tokens.iter().enumerate() {
        assert_eq!(v.to_bits(), if row < 6 { 3 } else { 15 });
    }
}

fn integer_matrix() {
    const K: usize = 512;
    let code = |row: usize, col: usize| ((row * 3 + col * 5 + col / 16) % 16) as u32;
    let weights: Vec<f32> = (0..32 * K / 8)
        .map(|i| {
            let mut bits = 0;
            for j in 0..8 {
                bits |= code(i * 8 / K, i * 8 % K + j) << (4 * j);
            }
            f32::from_bits(bits)
        })
        .collect();
    let source = buffer(&weights);
    let packed = alloc(32 * K / 2);
    Kernel::get(c"tile_w.kd").run(32, &[source, packed, 2]);

    let mut x: Vec<f32> = (0..16 * K)
        .map(|i| ((i * 13 + i / K) % 255) as f32 - 127.)
        .collect();
    for r in x.as_chunks_mut::<K>().0 {
        r[0] = 127.;
    }
    let input = buffer(&x);
    let scale = alloc(64);
    let sums = alloc(2 * 64);
    let a = alloc(16 * K);
    Kernel::get(c"activation_scale.kd").run(16, &[input, scale, 2]);

    let s = buffer(&[f32::from_bits(0x38003800); 32]); // f16 0.5
    let z = buffer(&[f32::from_bits(0xc700c700); 32]); // f16 -7.0
    for (name, batch) in [(c"matrix.kd", 16), (c"matrix_i8.kd", 16), (c"mv_i8.kd", 1)] {
        let out = buffer(&[f32::NAN; 32 * 16]);
        if name == c"matrix.kd" {
            let half = alloc(16 * K * 2);
            Kernel::get(c"pack_a.kd").run(16, &[input, half, 2]);
            Kernel::get(name).run(2, &[packed, s, z, half, out, 2, 32, 1]);
        } else {
            let single = (batch == 1) as u64;
            Kernel::get(c"quantize_a.kd")
                .run(batch as u32 * 2, &[input, a, sums, scale, 2, single]);
            Kernel::get(name).run(2, &[packed, s, z, a, sums, scale, out, 2, 32, 1]);
        }
        flush();

        let mut result = vec![0.; batch * 32];
        read(out, &mut result);
        for (i, &v) in result.iter().enumerate() {
            let reference: f32 = (0..K)
                .map(|k| x[i / 32 * K + k] * (code(i % 32, k) as f32 - 7.) * 0.5)
                .sum();
            if name == c"matrix.kd" {
                assert!((v - reference).abs() < 0.02, "{i}: {v} vs {reference}");
            } else {
                assert_eq!(v, reference, "{name:?} element {i}");
            }
        }
    }
}

fn compare_attention(full: u64) {
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    let mut rng = SmallRng::seed_from_u64(2026);
    let mut random = |n| {
        buffer(
            &(0..n)
                .map(|_| rng.random_range(-1f32..1.))
                .collect::<Vec<_>>(),
        )
    };
    let q = random(16 * 4096);
    let k = random(272 * 256);
    let v = random(272 * 256);
    let cache = alloc(272 * 1024);
    let parts = alloc(16 * 32 * 5 * 132 * 4);
    let reference = buffer(&vec![0.; 16 * 4096]);
    let actual = buffer(&vec![0.; 16 * 4096]);
    let prep = Kernel::get(c"prepare.kd");
    for i in (0..272u64).step_by(16) {
        prep.run(34 * 16, &[q, k + i * 1024, v + i * 1024, cache, i, full]);
    }

    let direct = buffer(&vec![0.; 8 * 4096]);
    let tiled = buffer(&vec![0.; 8 * 4096]);
    let att = Kernel::get(c"attention.kd");
    att.run(256, &[q, cache, direct, 32, full, parts, 1]);
    att.run(256 * 5, &[q, cache, tiled, 32, full, parts, 5]);
    Kernel::get(c"merge_attention.kd").run(256, &[parts, tiled, 5]);
    flush();

    let mut left = vec![0.; 8 * 4096];
    let mut right = left.clone();
    read(direct, &mut left);
    read(tiled, &mut right);
    for (x, y) in left.into_iter().zip(right) {
        assert!((x - y).abs() < 2e-6, "short full={full}: {x} vs {y}");
    }

    att.run(512, &[q, cache, reference, 256, full, parts, 1]);
    Kernel::get(c"gqa.kd").run(32 * 5, &[q, cache, parts, 256, full, 5]);
    Kernel::get(c"merge_attention.kd").run(512, &[parts, actual, 5]);
    flush();

    let mut a = vec![0.; 16 * 4096];
    let mut b = a.clone();
    read(reference, &mut a);
    read(actual, &mut b);
    for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() < 0.004,
            "full={full}, element {i}: expected {x}, got {y}"
        );
    }
}

fn kv_window(full: u64) {
    const N: usize = 2081;
    let cache = alloc(N * 1024);
    let q = buffer(&vec![0.; 16 * 4096]);
    let k = buffer(&vec![1.; 16 * 256]);
    let values: Vec<f32> = (0..N * 256)
        .map(|i| ((i / 256) % 64 + (i % 32) / 2) as f32)
        .collect();
    let v = buffer(&values);
    let prepare = Kernel::get(c"prepare.kd");
    for start in (0..N).step_by(16) {
        prepare.run(
            34 * (N - start).min(16) as u32,
            &[
                q,
                k,
                v + (start * 256 * 4) as u64,
                cache,
                start as u64,
                full,
            ],
        );
    }

    let parts = alloc(32 * 32 * 132 * 4);
    let gate = buffer(&[0.; 4096]);
    Kernel::get(c"gqa.kd").run(2 * 32, &[q, cache, parts, N as u64 - 1, full, 32]);
    Kernel::get(c"merge_attention.kd").run(32, &[parts, gate, 32]);
    flush();

    let mut y = [0.; 4096];
    read(gate, &mut y);
    let start = if full == 1 { 0 } else { N - 2048 };
    let mean = (start..N).map(|t| (t % 64) as f32).sum::<f32>() / (N - start) as f32;
    for (i, v) in y.iter().enumerate() {
        let expected = (mean + ((i % 32) / 2) as f32) * 0.5;
        assert!(
            (expected - v).abs() < 1e-4,
            "full={full}, index {i}: expected {expected}, got {v}"
        );
    }
}
