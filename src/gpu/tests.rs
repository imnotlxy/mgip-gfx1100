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
    commit_branch();
    draft_window();
    fused_quant();
    merge_long();
    for full in [0, 1] {
        kv_window(full);
        compare_attention(full);
        branch_attention(full);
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
    let dst = || [alloc(16 * 33280), alloc(16 * 130 * 4), alloc(64)];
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
    let features = random(16 * 33280);
    for groups in [16, 26, 130] {
        Kernel::get(c"draft_quant.kd").run_lds(
            16,
            if groups == 16 { 16 } else { 26 },
            128,
            &[features, a, b, d, groups],
        );
        compare(groups as usize, features);
    }
    let coeff = random(16 * 1664);
    let base = buffer(&vec![f32::from_bits(0x3f803f80); 2 * 6656]);
    Kernel::get(c"conv_quant.kd").run_lds(16, 26, 128, &[x, coeff, base, a, b, d]);
    Kernel::get(c"conv.kd").run(3328, &[x, coeff, base, tmp, 0]);
    compare(26, tmp);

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
        Kernel::get(c"draft_kv.kd").run(
            128,
            &[q, k, v, cache, norm, norm, pos, 0, 0xfedc_ba98_7654_3210],
        );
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
    Kernel::get(c"lattice.kd").run(15 * 256, &[scores, ids, proj, codes, codes, edges, 3]);
    flush();

    let mut logits = [0.; 15 * 256];
    read(edges, &mut logits);
    for (i, &value) in logits.iter().enumerate() {
        let slot = i / 256;
        let from = if slot == 0 { 3 } else { i / 16 % 16 };
        let to = i % 16;
        let bias = if slot == 6 { -32. } else { 32. };
        assert_eq!(value, to as f32 + if from == to { bias } else { 0. });
    }
}

// Commit rows 0 -> 2 -> 3 -> 5 across the ring boundary. In particular,
// copying row 3 to row 2 must not destroy the source for row 1.
fn commit_branch() {
    const POS: usize = 2062;
    const LIMIT: usize = POS + 16;
    let local = alloc(39 * 2064 * 1024);
    let global = alloc(13 * LIMIT * 320);
    let draft = alloc(5 * 2064 * 4096);
    let layouts = [
        (local, 39, 2064, 1024),
        (global, 13, LIMIT, 320),
        (draft, 5, 2064, 4096),
    ];
    for (base, layers, capacity, stride) in layouts {
        for layer in [0, layers - 1] {
            for row in 0..6 {
                let slot = layer * capacity + (POS + row) % capacity;
                upload(
                    base + (slot * stride) as u64,
                    &vec![(layer * 16 + row) as f32; stride / 4],
                );
            }
        }
    }
    Kernel::get(c"commit_path.kd").run(
        (39u32 * 64 + 5 * 256 + 13 * 20).div_ceil(32),
        &[local, global, draft, LIMIT as u64, POS as u64, 0x5320, 3],
    );
    flush();
    for (base, layers, capacity, stride) in layouts {
        for layer in [0, layers - 1] {
            for (row, src) in [0, 2, 3, 5, 4, 5].into_iter().enumerate() {
                let slot = layer * capacity + (POS + row) % capacity;
                let mut data = vec![0.; stride / 4];
                read(base + (slot * stride) as u64, &mut data);
                assert!(data.iter().all(|&v| v == (layer * 16 + src) as f32));
            }
        }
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

// Verify a non-contiguous branch against the same keys and values compacted
// into a linear cache. The skipped sibling slots contain unrelated tokens.
fn branch_attention(full: u64) {
    let q = buffer(&vec![0.125; 4096]);
    let k = buffer(&vec![1.; 256]);
    let v = buffer(&(0..272 * 256).map(|i| (i / 256) as f32).collect::<Vec<_>>());
    let cache = alloc(272 * 1024);
    let path = buffer(&[f32::from_bits(0x420), 0.]);
    let prep = Kernel::get(c"prepare.kd");
    let stride = if full == 0 { 1024 } else { 320 };
    for (base, splits) in [(32u64, 5u64), (256, 9)] {
        for i in 0..base + 5 {
            prep.run(34, &[q, k, v + i * 1024, cache, i, full]);
        }
        let size = 32 * splits as usize * 132;
        let tree = alloc(size * 4);
        let linear = alloc(size * 4);
        let groups = splits as u32;
        if base == 32 {
            Kernel::get(c"attention_var.kd")
                .run(32 * groups, &[q, cache, base, full, tree, splits, 2, path]);
        } else {
            Kernel::get(c"tree_gqa.kd")
                .run(2 * groups, &[q, cache, tree, base, full, splits, 2, path]);
        }
        flush();
        for (dst, src) in [(1, 2), (2, 4)] {
            copy(
                cache + (base + dst) * stride,
                cache + (base + src) * stride,
                stride as usize,
            );
        }
        if base == 32 {
            Kernel::get(c"attention.kd")
                .run(32 * groups, &[q, cache, 0, base + 2, full, linear, splits]);
        } else {
            Kernel::get(c"gqa.kd").run(2 * groups, &[q, cache, linear, base + 2, full, splits]);
        }
        flush();
        let mut a = vec![0.; size];
        let mut b = a.clone();
        read(tree, &mut a);
        read(linear, &mut b);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            if i % 132 < 130 {
                assert_eq!(x, y, "base={base}, full={full}, index={i}");
            }
        }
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
