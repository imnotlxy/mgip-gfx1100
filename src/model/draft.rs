//! DFlash-2 5-layer speculative draft model with dynamic filters and lattice selector.

use super::*;

const RING: usize = 2064 * 2048 * 2;
pub(super) const KV: usize = 5 * RING;

struct Filter {
    norm: u64,
    base: u64,
    projection: u64,
}

struct DraftLayer {
    attn: Filter,
    mlp: Filter,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: u64,
    k_norm: u64,
    up: Linear,
    gate: Linear,
    down: Linear,
    cache: u64,
}

pub(super) struct Draft {
    layers: Vec<DraftLayer>,
    fc: Linear,
    feature_norm: u64,
    final_norm: u64,
    prev: u64,
    next: u64,
    proj: u64,
    pub features: u64,
    pub tap: Kernel,
    dense: Kernel,
    conv: Kernel,
    kv: Kernel,
    attention: Kernel,
    gqa: Kernel,
    merge: Kernel,
    top: Kernel,
    lattice: Kernel,
    pub commit: Kernel,
    delta: u64,
    edges: u64,
    top_buf: [u64; 4],
}

impl Draft {
    pub fn load(dir: &Path, cache: u64) -> Result<Self> {
        let w = Weights::load(dir, 0..=0)?;
        w.tile()?;

        let mut layers = Vec::new();
        let bf = |s: &str, dims: &[usize]| w.get(s, "BF16", dims);
        for i in 0..5 {
            let lin = |s: &str, n, k| Linear::load(&w, &format!("layers.{i}.{s}_proj"), n, k);
            let get = |s: &str, dims: &[usize]| bf(&format!("layers.{i}.{s}"), dims);
            let filter = |norm: &str, s: &str| -> Result<Filter> {
                Ok(Filter {
                    norm: get(&format!("{norm}_layernorm.weight"), &[D])?,
                    base: get(&format!("{s}_conv.base_kernel"), &[2, 2, D])?,
                    projection: get(&format!("{s}_conv.kernel_projection.weight"), &[1664, D])?,
                })
            };
            layers.push(DraftLayer {
                attn: filter("input", "attention")?,
                mlp: filter("post_attention", "mlp")?,
                q: lin("self_attn.q", 4096, D)?,
                k: lin("self_attn.k", 1024, D)?,
                v: lin("self_attn.v", 1024, D)?,
                o: lin("self_attn.o", D, 4096)?,
                q_norm: get("self_attn.q_norm.weight", &[128])?,
                k_norm: get("self_attn.k_norm.weight", &[128])?,
                up: lin("mlp.up", F, D)?,
                gate: lin("mlp.gate", F, D)?,
                down: lin("mlp.down", D, F)?,
                cache: cache + (i * RING) as u64,
            });
        }

        Ok(Self {
            layers,
            fc: Linear::load(&w, "fc", D, 5 * D)?,
            feature_norm: bf("hidden_norm.weight", &[D])?,
            final_norm: bf("norm.weight", &[D])?,
            prev: bf("candidate_selector.predecessor_codebook", &[VOCAB, 256])?,
            next: bf("candidate_selector.successor_codebook", &[VOCAB, 256])?,
            proj: bf("candidate_selector.hidden_projection.weight", &[256, D])?,
            features: alloc(16 * 5 * D * 4),
            tap: Kernel::get(c"tap.kd"),
            dense: Kernel::get(c"dense.kd"),
            conv: Kernel::get(c"conv.kd"),
            kv: Kernel::get(c"draft_kv.kd"),
            attention: Kernel::get(c"draft_attention.kd"),
            gqa: Kernel::get(c"draft_gqa.kd"),
            merge: Kernel::get(c"draft_merge.kd"),
            top: Kernel::get(c"top16.kd"),
            lattice: Kernel::get(c"lattice.kd"),
            commit: Kernel::get(c"commit_path.kd"),
            delta: alloc(16 * 1664 * 4),
            edges: alloc(15 * 256 * 4),
            top_buf: std::array::from_fn(|_| alloc(15 * 395 * 16 * 4)),
        })
    }

    pub fn context(&self, m: &Model, pos: usize, count: u32, depths: u64) {
        let op = &m.ops;
        let [_, x, tmp, q, k, v, ..] = m.buf;
        self.fc.apply(op, self.features, tmp, count);
        op.norm.run(16 * count, &[tmp, self.feature_norm, x, 3]);
        op.quant_at(x, D, count, 0, false);
        for l in &self.layers {
            l.k.apply_packed(op, k, count);
            l.v.apply_packed(op, v, count);
            self.kv.run(
                8 * count,
                &[q, k, v, l.cache, l.q_norm, l.k_norm, pos as u64, 0, depths],
            );
        }
    }

    fn project(&self, op: &Ops, w: u64, x: u64, n: u32) {
        self.dense.run(n, &[w, x, op.parts, n as u64]);
        op.combine.run(n / 2, &[op.parts, self.delta, n as u64, 16]);
    }

    pub fn propose(
        &self,
        m: &Model,
        anchor: u32,
        pos: usize,
        width: usize,
        broad: bool,
    ) -> Result<Tree> {
        let op = &m.ops;
        let [hidden, x, tmp, q, k, v, g, gate, up] = m.buf;
        m.embedding.embed(op, anchor, hidden, 16, 0);

        let prepare = |f: &Filter| {
            op.norm.run(256, &[hidden, f.norm, tmp, 3]);
            self.project(op, f.projection, tmp, 1664);
            self.conv.run(3328, &[tmp, self.delta, f.base, x, 0]);
        };

        for l in &self.layers {
            prepare(&l.attn);
            l.q.apply(op, x, q, 16);
            l.k.apply_packed(op, k, 16);
            l.v.apply_packed(op, v, 16);
            self.kv.run(
                640,
                &[
                    q,
                    k,
                    v,
                    l.cache,
                    l.q_norm,
                    l.k_norm,
                    pos as u64,
                    1,
                    tree::LINEAR,
                ],
            );
            if pos < 64 {
                self.attention.run(512, &[q, l.cache, g, pos as u64]);
            } else {
                let splits = (pos.min(2048) + 16).div_ceil(64) as u32;
                self.gqa.run(
                    32 * splits,
                    &[q, l.cache, op.partial_kv, pos as u64, splits as u64],
                );
                self.merge.run(512, &[op.partial_kv, g, splits as u64]);
            }
            l.o.apply(op, g, tmp, 16);
            self.conv
                .run(3328, &[tmp, self.delta, l.attn.base, hidden, 1]);

            prepare(&l.mlp);
            l.gate.apply(op, x, gate, 16);
            l.up.apply_packed(op, up, 16);
            op.swiglu.run(F as u32 / 2, &[gate, up]);
            l.down.apply(op, gate, tmp, 16);
            self.conv
                .run(3328, &[tmp, self.delta, l.mlp.base, hidden, 1]);
        }

        op.norm.run(256, &[hidden, self.final_norm, x, 3]);
        m.head.apply(op, x, up, 16);
        self.project(op, self.proj, x, 256);

        let [a, b, c, d] = self.top_buf;
        self.top.run(
            15 * 395,
            &[up + (VOCAB * 4) as u64, 0, a, b, VOCAB as u64, 395],
        );
        self.top.run(15 * 13, &[a, b, c, d, 395 * 16, 13]);
        self.top.run(15, &[c, d, a, b, 13 * 16, 1]);
        self.lattice.run(
            15 * 256,
            &[
                a,
                b,
                self.delta,
                self.prev,
                self.next,
                self.edges,
                anchor as u64,
            ],
        );
        gpu::flush();
        let mut edges = [0.; 15 * 256];
        let mut ids = [0.; 15 * 16];
        gpu::read(self.edges, &mut edges[..(width - 1) * 256]);
        gpu::read(b, &mut ids[..(width - 1) * 16]);
        // Keep the linear layout when a block straddles two attention implementations.
        let chain = pos < 8 || (pos < 256 && pos + width > 256);
        // Flatten only the proposal distribution when short paths dominate. This
        // never changes the target sampler's temperature or the verification budget.
        let mut tree = Tree::build(
            anchor,
            width,
            &edges,
            &ids,
            if broad { 1.5 } else { 1.0 },
            chain,
        )?;
        tree.upload(c);
        Ok(tree)
    }
}
