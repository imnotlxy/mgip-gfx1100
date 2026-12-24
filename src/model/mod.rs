//! Muse Glimmer 1.5 30B INT4 language model, KV cache management, and forward pass.

mod draft;
mod tree;
pub mod vision;
use tree::Tree;

use crate::{
    gpu::{self, Kernel, Weights, alloc},
    server::input::FrameGroup,
};
use anyhow::{Result, ensure};
use std::path::Path;

const D: usize = 6656;
const F: usize = 19968;
const VOCAB: usize = 202048;

/// 39 local sliding-window layers; 16 extra guard slots prevent rejected draft tokens
/// from overwriting valid 2048-token history.
const LOCAL_BYTES: usize = 39 * 2064 * 512 * 2;
/// Bytes per token per global NoPE layer (16 Q4_1 blocks of 20 bytes each for K and V).
const GLOBAL_STRIDE: usize = 16 * 20;

fn ring_bytes(draft: bool) -> usize {
    LOCAL_BYTES + if draft { draft::KV } else { 0 }
}

pub fn capacity(mib: usize, draft: bool, prefix: bool) -> Result<usize> {
    let reserved = ring_bytes(draft) * (1 + prefix as usize);
    ensure!(
        mib <= 24576 && (mib << 20) >= reserved + 13 * GLOBAL_STRIDE,
        "insufficient or invalid KV budget"
    );
    Ok((((mib << 20) - reserved) / (13 * GLOBAL_STRIDE)).min(1 << 20))
}

struct Linear {
    w: u64,
    s: u64,
    z: u64,
    n: u32,
    groups: u64,
}

impl Linear {
    fn load(weights: &Weights, prefix: &str, n: usize, k: usize) -> Result<Self> {
        let get = |suffix: &str, ty: &str, div| {
            weights.get(&format!("{prefix}.weight_{suffix}"), ty, &[n, k / div])
        };
        Ok(Self {
            w: get("packed", "U8", 2)?,
            s: get("scale", "F16", 256)?,
            z: get("offset", "F16", 256)?,
            n: n as u32,
            groups: (k / 256) as u64,
        })
    }

    fn target(&self, op: &Ops, out: u64, count: u32) {
        // Keep WMMA and single-token dot-product reductions in identical split order.
        let splits = if self.n == 6656 { 4 } else { 1 };
        let kernel = if count == 1 { op.gemv } else { op.matrix_i8 };
        self.project(op, kernel, splits, out, count)
    }

    fn apply(&self, op: &Ops, x: u64, out: u64, count: u32) {
        op.draft_quant(x, self.groups, count);
        self.apply_packed(op, out, count)
    }

    fn apply_packed(&self, op: &Ops, out: u64, count: u32) {
        let splits = if self.n > 20000 {
            1
        } else {
            (65536 / self.n).clamp(1, self.groups as u32)
        };
        self.project(op, op.matrix_i8, splits, out, count)
    }

    fn project(&self, op: &Ops, kernel: Kernel, splits: u32, out: u64, count: u32) {
        let dst = if splits == 1 { out } else { op.parts };
        kernel.run(
            self.n / 16 * splits,
            &[
                self.w,
                self.s,
                self.z,
                op.packed,
                op.sums,
                op.scale,
                dst,
                self.groups,
                self.n as u64,
                splits as u64,
            ],
        );

        // Skip combine when the caller hands `op.parts` directly to `residual_quant`.
        if splits > 1 && out != op.parts {
            op.combine.run(
                self.n * count / 32,
                &[dst, out, self.n as u64, splits as u64],
            );
        }
    }

    fn embed(&self, op: &Ops, token: u32, dst: u64, count: u32, candidates: u64) {
        op.embed.run(
            208 * count,
            &[self.w, self.s, self.z, dst, token as u64, candidates],
        );
    }
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    g: Linear,
    o: Linear,
    up: Linear,
    gate: Linear,
    down: Linear,
    norm: [u64; 4],
    cache: u64,
    full: u64,
}

struct Ops {
    residual: Kernel,
    merge_quant: Kernel,
    merge_quant_var: Kernel,
    swiglu_quant: Kernel,
    qgkv: Kernel,
    prepare_qgkv: Kernel,
    gate_up: Kernel,
    gate_up_batch: Kernel,
    quantize: Kernel,
    draft_quant: Kernel,
    amax: Kernel,
    matrix_i8: Kernel,
    scale: u64,
    sums: u64,
    counter: u64,
    packed: u64,
    parts: u64,
    combine: Kernel,
    argmax: Kernel,
    scores: u64,
    gemv: Kernel,
    mv_residual: Kernel,
    embed: Kernel,
    norm: Kernel,
    qgkv_batch: Kernel,
    gqa: Kernel,
    tree_gqa: Kernel,
    attention: Kernel,
    attention_var: Kernel,
    attention_merge_quant: Kernel,
    merge: Kernel,
    partial_kv: u64,
}

impl Ops {
    fn draft_quant(&self, x: u64, groups: u64, count: u32) {
        assert!(matches!(groups, 16 | 26 | 130));
        self.draft_quant.run_lds(
            count,
            if groups == 16 { 16 } else { 26 },
            128,
            &[x, self.packed, self.sums, self.scale, groups],
        );
    }

    fn quant(&self, x: u64, k: usize, count: u32) {
        self.quant_at(x, k, count, 0, count == 1);
    }

    fn quant_at(&self, x: u64, k: usize, count: u32, offset: u64, single: bool) {
        let groups = (k / 256) as u64;
        let scale = self.scale + offset * 4;
        self.amax.run(count, &[x, scale, groups]);
        self.quantize.run(
            count * groups as u32,
            &[
                x,
                self.packed + offset * 16,
                self.sums + offset * 4,
                scale,
                groups,
                single as u64,
            ],
        );
    }

    /// Select the attention reduction tree by each query's absolute position so
    /// speculative verification matches single-token decoding bit-for-bit.
    fn attend(&self, l: &Layer, q: u64, g: u64, pos: usize, count: u32, tree: Option<&Tree>) {
        let depths = tree.map_or(tree::LINEAR, |t| t.depths);
        let paths = tree.map_or(0, Tree::device_paths);
        if count > 1 && pos >= 8 && pos + count as usize <= 256 {
            let max_splits = (pos + count as usize).div_ceil(8) as u32;
            self.attention_var.run(
                32 * count * max_splits,
                &[
                    q,
                    l.cache,
                    pos as u64,
                    l.full,
                    self.partial_kv,
                    max_splits as u64,
                    depths,
                    paths,
                ],
            );
            self.merge_quant_var.run_lds(
                count,
                16,
                128,
                &[
                    self.partial_kv,
                    g,
                    pos as u64,
                    max_splits as u64,
                    self.packed,
                    self.sums,
                    self.scale,
                    depths,
                ],
            );
            return;
        }

        let mut offset = 0u32;
        while offset < count {
            let start = (pos + tree.map_or(offset as usize, |t| t.depth(offset as usize))) as u32;
            let length = if l.full != 0 {
                start + 1
            } else {
                (start + 1).min(2048)
            };
            let width = if length <= 256 { 8 } else { 32 };
            let splits = length.div_ceil(width).min(256);
            let rows = if let Some(t) = tree {
                let mut rows = 1;
                while offset + rows < count {
                    let len = (pos + t.depth((offset + rows) as usize) + 1) as u32;
                    let len = if l.full != 0 { len } else { len.min(2048) };
                    if len.div_ceil(32).min(256) != splits {
                        break;
                    }
                    rows += 1;
                }
                rows
            } else if splits == 256 || (l.full == 0 && length == 2048) {
                count - offset
            } else {
                (count - offset).min(splits * width - length + 1)
            };
            let row = u64::from(offset);
            let q = q + row * 4096 * 4;
            let g = g + row * 4096 * 4;

            if count == 1 && length <= 256 && splits >= 2 {
                self.attention_merge_quant.run_lds(
                    2 * splits,
                    16,
                    160,
                    &[
                        q,
                        l.cache,
                        g,
                        start as u64,
                        l.full,
                        self.partial_kv,
                        splits as u64,
                        self.packed,
                        self.sums,
                        self.scale,
                        self.counter,
                    ],
                );
                offset += rows;
                continue;
            }

            if tree.is_some() {
                self.tree_gqa.run(
                    2 * rows * splits,
                    &[
                        q,
                        l.cache,
                        self.partial_kv,
                        pos as u64,
                        l.full,
                        splits as u64,
                        depths >> (4 * offset),
                        paths + row * 8,
                    ],
                );
            } else if length > 256 {
                self.gqa.run(
                    2 * rows * splits,
                    &[
                        q,
                        l.cache,
                        self.partial_kv,
                        start as u64,
                        l.full,
                        splits as u64,
                    ],
                );
            } else {
                self.attention.run(
                    32 * rows * splits,
                    &[
                        q,
                        l.cache,
                        g,
                        start as u64,
                        l.full,
                        self.partial_kv,
                        splits as u64,
                    ],
                );
            }

            if (2..=128).contains(&splits) {
                self.merge_quant.run_lds(
                    rows,
                    16,
                    128,
                    &[
                        self.partial_kv,
                        g,
                        splits as u64,
                        self.packed + row * 16,
                        self.sums + row * 4,
                        self.scale + row * 4,
                        (count == 1) as u64,
                    ],
                );
            } else {
                if splits > 1 {
                    self.merge.run_lds(
                        32 * rows,
                        16,
                        16 * 132 * 4,
                        &[self.partial_kv, g, splits as u64],
                    );
                }
                self.quant_at(g, 4096, rows, row, count == 1);
            }
            offset += rows;
        }
    }
}

struct Checkpoint {
    active: u64,
    saved: u64,
    logits: u64,
    bytes: usize,
    tokens: Vec<u32>,
    media: Vec<FrameGroup>,
    next: u32,
}

pub struct Model {
    checkpoint: Option<Checkpoint>,
    draft: Option<draft::Draft>,
    vision: vision::Vision,
    media_count: usize,
    media_offset: usize,
    layers: Vec<Layer>,
    embedding: Linear,
    head: Linear,
    final_norm: u64,
    ops: Ops,
    buf: [u64; 9],
    pub limit: usize,
}

impl Model {
    pub fn load(dir: &Path, budget: usize, draft_dir: Option<&Path>, prefix: bool) -> Result<Self> {
        let limit = capacity(budget, draft_dir.is_some(), prefix)?;
        gpu::init();
        let w = Weights::load(dir, 1..=3)?;
        w.tile()?;

        let mut layers = Vec::new();
        let bytes = ring_bytes(draft_dir.is_some());
        let active = alloc(bytes);
        let mut local = active;
        let mut global = alloc(13 * GLOBAL_STRIDE * limit);
        let checkpoint = prefix.then(|| Checkpoint {
            active,
            saved: alloc(bytes),
            logits: alloc(VOCAB * 4),
            bytes,
            tokens: vec![],
            media: vec![],
            next: 0,
        });

        for i in 0..52 {
            let prefix = format!("model.language_model.layers.{i}");
            let lin =
                |suffix: &str, n, k| Linear::load(&w, &format!("{prefix}.{suffix}_proj"), n, k);
            let norm =
                |name: &str| w.get(&format!("{prefix}.{name}_layernorm.weight"), "BF16", &[D]);
            let full = i % 4 == 3;
            layers.push(Layer {
                q: lin("self_attn.q", 4096, D)?,
                k: lin("self_attn.k", 256, D)?,
                v: lin("self_attn.v", 256, D)?,
                g: lin("self_attn.gate", 4096, D)?,
                o: lin("self_attn.o", D, 4096)?,
                up: lin("mlp.up", F, D)?,
                gate: lin("mlp.gate", F, D)?,
                down: lin("mlp.down", D, F)?,
                norm: [
                    norm("input")?,
                    norm("post_attention")?,
                    norm("pre_feedforward")?,
                    norm("post_feedforward")?,
                ],
                cache: if full { global } else { local },
                full: full as u64,
            });
            if full {
                global += (GLOBAL_STRIDE * limit) as u64;
            } else {
                local += 2064 * 1024;
            }
        }
        eprintln!("KV budget {budget} MiB, capacity {limit} tokens");

        // The draft feature projection concatenates five hidden states (130 groups).
        let max_k = if draft_dir.is_some() { 5 * D } else { F };
        let ops = Ops {
            packed: alloc(16 * max_k),
            parts: alloc(65536 * 16 * 4),
            combine: Kernel::get(c"combine.kd"),
            argmax: Kernel::get(c"argmax_tiles.kd"),
            scores: alloc(2 * 128 * 16 * 4),
            gemv: Kernel::get(c"mv_i8.kd"),
            mv_residual: Kernel::get(c"mv_residual_quant.kd"),
            quantize: Kernel::get(c"quantize_a.kd"),
            draft_quant: Kernel::get(c"draft_quant.kd"),
            merge_quant: Kernel::get(c"merge_quant.kd"),
            merge_quant_var: Kernel::get(c"merge_quant_var.kd"),
            swiglu_quant: Kernel::get(c"swiglu_quant.kd"),
            residual: Kernel::get(c"residual_quant.kd"),
            qgkv: Kernel::get(c"qgkv.kd"),
            prepare_qgkv: Kernel::get(c"prepare_qgkv.kd"),
            gate_up: Kernel::get(c"gate_up.kd"),
            gate_up_batch: Kernel::get(c"gate_up_batch.kd"),
            amax: Kernel::get(c"activation_scale.kd"),
            matrix_i8: Kernel::get(c"matrix_i8.kd"),
            scale: alloc(16 * 4),
            sums: alloc(16 * (max_k / 256) * 4),
            counter: {
                let p = alloc(64);
                gpu::upload(p, &[0f32; 16]);
                p
            },
            embed: Kernel::get(c"embed.kd"),
            norm: Kernel::get(c"norm.kd"),
            qgkv_batch: Kernel::get(c"qgkv_batch.kd"),
            gqa: Kernel::get(c"gqa.kd"),
            tree_gqa: Kernel::get(c"tree_gqa.kd"),
            attention: Kernel::get(c"attention.kd"),
            attention_var: Kernel::get(c"attention_var.kd"),
            attention_merge_quant: Kernel::get(c"attention_merge_quant.kd"),
            merge: Kernel::get(c"merge_long.kd"),
            partial_kv: alloc(512 * 256 * 132 * 4),
        };

        Ok(Self {
            checkpoint,
            draft: draft_dir
                .map(|d| draft::Draft::load(d, local))
                .transpose()?,
            vision: vision::Vision::load(dir)?,
            media_count: 0,
            media_offset: 0,
            layers,
            ops,
            limit,
            embedding: Linear::load(&w, "model.language_model.embed_tokens", VOCAB, D)?,
            head: Linear::load(&w, "lm_head", VOCAB, D)?,
            final_norm: w.get("model.language_model.norm.weight", "BF16", &[D])?,
            buf: [D, D, D, 4096, 1024, 1024, 4096, F, VOCAB].map(|n| alloc(n * 16 * 4)),
        })
    }

    /// Global KV is append-only; only the sliding rings need a snapshot to restore
    /// a cached prompt after decode writes wrap around. Vision placeholders do
    /// not identify images, so also compare patch geometry and normalized pixels.
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        groups: &[FrameGroup],
    ) -> Result<(u32, usize, usize)> {
        let (mut next, mut cached, mut row) = (0, 0, 0);
        let mut cached_groups = 0;

        if let Some(cp) = &mut self.checkpoint {
            if !cp.tokens.is_empty()
                && tokens.starts_with(&cp.tokens)
                && groups.starts_with(&cp.media)
            {
                cached_groups = cp.media.len();
                gpu::copy(cp.active, cp.saved, cp.bytes);
                next = cp.next;
                if tokens.len() == cp.tokens.len() {
                    gpu::copy(self.buf[8], cp.logits, VOCAB * 4);
                }
                cached = cp.tokens.len();
            }
            cp.tokens.clear();
            cp.media.clear();
        }
        // Only placeholders in the uncached suffix consume vision embeddings.
        self.media(&groups[cached_groups..])?;

        for (i, ids) in tokens[cached..].chunks(16).enumerate() {
            let pos = cached + i * 16;
            if let Some(&t) = self
                .block(ids, pos, pos + ids.len() == tokens.len())?
                .last()
            {
                next = t;
                row = ids.len() - 1;
            }
        }

        if let Some(cp) = &mut self.checkpoint {
            if cached != tokens.len() {
                gpu::copy(cp.saved, cp.active, cp.bytes);
                gpu::copy(cp.logits, self.buf[8] + (row * VOCAB * 4) as u64, VOCAB * 4);
            }
            cp.tokens.extend_from_slice(tokens);
            cp.media.extend_from_slice(groups);
            cp.next = next;
        }
        Ok((next, cached, row))
    }

    pub fn logits(&self, row: usize, dst: &mut Vec<f32>) {
        assert!(row < 16);
        dst.resize(VOCAB, 0.);
        gpu::read(self.buf[8] + (row * VOCAB * 4) as u64, dst);
    }

    fn media(&mut self, groups: &[FrameGroup]) -> Result<()> {
        ensure!(
            groups.len() <= vision::MAX_GROUPS,
            "too many images or video frames"
        );
        self.media_count = 0;
        self.media_offset = 0;
        for p in groups {
            self.vision.encode(self.media_count, p)?;
            self.media_count += p.tokens();
        }
        Ok(())
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    pub fn decode(
        &mut self,
        anchor: u32,
        pos: usize,
        count: usize,
        broad: bool,
    ) -> Result<(Tree, Vec<u32>)> {
        ensure!(
            (1..=16).contains(&count) && pos + count <= self.limit && (anchor as usize) < VOCAB,
            "invalid decode block"
        );
        let tree = if count > 1 {
            self.draft
                .as_ref()
                .expect("draft required")
                .propose(self, anchor, pos, count, broad)?
        } else {
            Tree::root(anchor)
        };
        let verified = self.forward(
            tree.tokens(),
            pos,
            true,
            count > 1,
            (count > 1).then_some(&tree),
        )?;
        Ok((tree, verified))
    }

    /// A path already occupying rows 0..=depth needs no compaction. Otherwise
    /// move just its ancestors and leaf, including the corresponding draft KV.
    pub fn commit(&self, tree: &Tree, row: usize, pos: usize) {
        let depth = tree.depth(row);
        if depth == row {
            return;
        }
        let local = self.layers[0].cache;
        self.draft.as_ref().unwrap().commit.run(
            (39u32 * 64 + 5 * 256 + 13 * 20).div_ceil(32),
            &[
                local,
                self.layers[3].cache,
                local + LOCAL_BYTES as u64,
                self.limit as u64,
                pos as u64,
                tree.path(row),
                depth as u64,
            ],
        );
        // The next draft/target submission consumes KV in order on the same queue.
    }

    pub fn block(&mut self, tokens: &[u32], pos: usize, predict: bool) -> Result<Vec<u32>> {
        self.forward(tokens, pos, predict, true, None)
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        pos: usize,
        predict: bool,
        track_draft: bool,
        candidates: Option<&Tree>,
    ) -> Result<Vec<u32>> {
        let count = tokens.len() as u32;
        ensure!(
            (1..=16).contains(&count)
                && pos + tokens.len() <= self.limit
                && tokens.iter().all(|&t| (t as usize) < VOCAB),
            "invalid block"
        );

        let [hidden, x, tmp, q, _, _, g, gate, up] = self.buf;
        let e = &self.embedding;
        let op = &self.ops;

        // Topological ordering makes depth == last row possible only for a chain.
        let tree = candidates.filter(|t| t.depth(tokens.len() - 1) != tokens.len() - 1);
        let depths = tree.map_or(tree::LINEAR, |t| t.depths);
        if let Some(t) = candidates {
            e.embed(op, tokens[0], tmp, count, t.device);
        } else {
            for (i, &t) in tokens.iter().enumerate() {
                let dst = tmp + (i * D * 4) as u64;
                if matches!(t, 200091 | 200092) && self.media_offset < self.media_count {
                    self.vision.copy(self.media_offset, dst);
                    self.media_offset += 1;
                } else {
                    e.embed(op, t, dst, 1, 0);
                }
            }
        }
        op.norm.run(16 * count, &[tmp, 0, hidden, 0]);

        for (index, l) in self.layers.iter().enumerate() {
            if track_draft
                && let Some(d) = &self.draft
                && index % 12 == 2
            {
                d.tap
                    .run(count * 208, &[hidden, d.features, (index / 12) as u64]);
            }
            if index == 0 {
                op.norm.run(16 * count, &[hidden, l.norm[0], x, 1]);
                op.quant(x, D, count);
            }

            if count == 1 {
                op.qgkv.run_lds(
                    96,
                    23,
                    16,
                    &[
                        l.q.w, l.q.s, l.q.z, l.g.w, l.g.s, l.g.z, l.k.w, l.k.s, l.k.z, l.v.w,
                        l.v.s, l.v.z, op.packed, op.sums, op.scale, op.parts, q, g, l.cache,
                        pos as u64, l.full, op.counter,
                    ],
                );
            } else {
                op.qgkv_batch.run(
                    8704 / 16 * 4,
                    &[
                        l.q.w, l.q.s, l.q.z, l.g.w, l.g.s, l.g.z, l.k.w, l.k.s, l.k.z, l.v.w,
                        l.v.s, l.v.z, op.packed, op.sums, op.scale, op.parts,
                    ],
                );
                op.prepare_qgkv.run(
                    162 * count,
                    &[q, g, op.parts, l.cache, pos as u64, l.full, depths],
                );
            }

            op.attend(l, q, g, pos, count, tree);

            if count == 1 {
                op.mv_residual.run_lds(
                    96,
                    26,
                    400,
                    &[
                        l.o.w, l.o.s, l.o.z, op.packed, op.sums, op.scale, op.parts, l.o.groups,
                        l.norm[1], hidden, l.norm[2], op.counter,
                    ],
                );
            } else {
                l.o.target(op, op.parts, count);
                op.residual.run_lds(
                    count,
                    26,
                    384,
                    &[
                        op.parts, l.norm[1], hidden, l.norm[2], op.packed, op.sums, op.scale, 4, 0,
                    ],
                );
            }

            if count == 1 {
                op.gate_up.run_lds(
                    96,
                    13,
                    128,
                    &[
                        l.gate.w, l.gate.s, l.gate.z, l.up.w, l.up.s, l.up.z, op.packed, op.sums,
                        op.scale, gate, up, op.counter,
                    ],
                );
            } else {
                op.gate_up_batch.run(
                    2 * F as u32 / 16,
                    &[
                        l.gate.w, l.gate.s, l.gate.z, l.up.w, l.up.s, l.up.z, op.packed, op.sums,
                        op.scale, gate, up,
                    ],
                );
                op.swiglu_quant.run_lds(
                    count,
                    26,
                    128,
                    &[gate, up, op.packed, op.sums, op.scale, 0],
                );
            }

            if let Some(next) = self.layers.get(index + 1) {
                if count == 1 {
                    op.mv_residual.run_lds(
                        96,
                        26,
                        400,
                        &[
                            l.down.w,
                            l.down.s,
                            l.down.z,
                            op.packed,
                            op.sums,
                            op.scale,
                            op.parts,
                            l.down.groups,
                            l.norm[3],
                            hidden,
                            next.norm[0],
                            op.counter,
                        ],
                    );
                } else {
                    l.down.target(op, op.parts, count);
                    op.residual.run_lds(
                        count,
                        26,
                        384,
                        &[
                            op.parts,
                            l.norm[3],
                            hidden,
                            next.norm[0],
                            op.packed,
                            op.sums,
                            op.scale,
                            4,
                            0,
                        ],
                    );
                }
            } else {
                l.down.target(op, tmp, count);
                op.norm.run(16 * count, &[tmp, l.norm[3], hidden, 2]);
            }
        }

        if track_draft && let Some(d) = &self.draft {
            d.context(self, pos, count, depths);
        }
        if predict {
            op.norm.run(16 * count, &[hidden, self.final_norm, x, 3]);
            op.quant(x, D, count);
            self.head.target(op, up, count);
            let ids = op.scores + u64::from(count) * 128 * 4;
            op.argmax.run(count * 128, &[up, op.scores, ids]);
        }
        gpu::flush();
        if !predict {
            return Ok(vec![]);
        }

        // Output scaling and tanh soft-cap are strictly increasing, so raw argmax is exact.
        let mut tiles = vec![0.; 2 * 128 * tokens.len()];
        gpu::read(op.scores, &mut tiles);
        let (scores, ids) = tiles.split_at(128 * tokens.len());
        scores
            .as_chunks::<128>()
            .0
            .iter()
            .zip(ids.as_chunks::<128>().0)
            .map(|(s, i)| {
                let mut best = 0;
                for j in 0..128 {
                    ensure!(
                        s[j].is_finite() && s[j] > -1.0e30 && i[j].to_bits() < VOCAB as u32,
                        "invalid logits"
                    );
                    if s[j] > s[best] || (s[j] == s[best] && i[j].to_bits() < i[best].to_bits()) {
                        best = j;
                    }
                }
                Ok(i[best].to_bits())
            })
            .collect()
    }
}

#[test]
fn kv_bounds() {
    assert!(capacity(78, false, false).is_err());
    assert!(capacity(1119, false, false).unwrap() >= 262144);
    assert_eq!(capacity(4319, true, false).unwrap(), 1048576);
}
