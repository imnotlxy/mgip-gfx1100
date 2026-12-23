//! 50-layer ViT vision encoder and adapter for image and video frame groups.

use super::*;

const H: usize = 1536;
const PATCHES: usize = 1024;
const TOKENS: usize = PATCHES / 4;
pub const MAX_GROUPS: usize = 16;

struct Projection {
    w: u64,
    s: u64,
    m: u64,
    b: u64,
    n: usize,
    k: usize,
}

impl Projection {
    fn apply(&self, mm: Kernel, x: u64, y: u64, t: usize, mode: u64) {
        mm.run(
            (self.n * t / 256) as u32,
            &[
                self.w,
                self.s,
                self.m,
                self.b,
                x,
                y,
                self.n as u64,
                self.k as u64,
                mode,
            ],
        );
    }
}

struct Block {
    norm1: [u64; 2],
    norm2: [u64; 2],
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    fc1: Projection,
    fc2: Projection,
}

pub(super) struct Vision {
    patch_w: u64,
    table: u64,
    pre: [u64; 2],
    post: [u64; 2],
    layers: Vec<Block>,
    adapter: [Projection; 3],
    patch: Kernel,
    norm: Kernel,
    mm: Kernel,
    rope: Kernel,
    attn: Kernel,
    shuffle: Kernel,
    copy: Kernel,
    buf: [u64; 7],
    embeddings: u64,
}

impl Vision {
    pub fn load(dir: &Path) -> Result<Self> {
        let w = Weights::load(dir, 4..=4)?;
        let norm = |p: &str| -> Result<[u64; 2]> {
            Ok([
                w.get(&format!("{p}.weight"), "BF16", &[H])?,
                w.get(&format!("{p}.bias"), "BF16", &[H])?,
            ])
        };

        let mut layers = vec![];
        for i in 0..50 {
            let prefix = format!("model.vision_tower.layers.{i}");
            let proj = |name: &str, n, k, q4| -> Result<Projection> {
                let p = format!("{prefix}.{name}");
                let data = if q4 {
                    w.get(&format!("{p}.weight_packed"), "U8", &[n, k / 2])?
                } else {
                    w.get(&format!("{p}.weight"), "I8", &[n, k])?
                };
                Ok(Projection {
                    w: data,
                    s: w.get(&format!("{p}.weight_scale"), "F16", &[n, k / 32])?,
                    m: if q4 {
                        w.get(&format!("{p}.weight_min"), "F16", &[n, k / 32])?
                    } else {
                        0
                    },
                    b: w.get(&format!("{p}.bias"), "BF16", &[n])?,
                    n,
                    k,
                })
            };
            layers.push(Block {
                norm1: norm(&format!("{prefix}.norm1"))?,
                norm2: norm(&format!("{prefix}.norm2"))?,
                q: proj("attn.q_proj", H, H, true)?,
                k: proj("attn.k_proj", H, H, true)?,
                v: proj("attn.v_proj", H, H, false)?,
                o: proj("attn.proj", H, H, true)?,
                fc1: proj("mlp.fc1", 8960, H, true)?,
                fc2: proj("mlp.fc2", H, 8960, false)?,
            });
        }

        let bf = |name: &str, n, k| -> Result<Projection> {
            Ok(Projection {
                w: w.get(name, "BF16", &[n, k])?,
                s: 0,
                m: 0,
                b: 0,
                n,
                k,
            })
        };

        Ok(Self {
            patch_w: w.get(
                "model.vision_tower.patch_embedder.patch_embedding.weight",
                "BF16",
                &[H, 1176],
            )?,
            table: w.get(
                "model.vision_tower.patch_embedder.position_embedding_table.weight",
                "BF16",
                &[1024, H],
            )?,
            pre: norm("model.vision_tower.ln_pre")?,
            post: norm("model.vision_tower.ln_post")?,
            layers,
            adapter: [
                bf("model.vision_adapter.fc1.weight", 4096, 6144)?,
                bf("model.vision_adapter.fc2.weight", 4096, 4096)?,
                bf("model.vision_projection.weight", D, 4096)?,
            ],
            patch: Kernel::get(c"patch.kd"),
            norm: Kernel::get(c"layer_norm.kd"),
            mm: Kernel::get(c"vision_mm.kd"),
            rope: Kernel::get(c"vision_rope.kd"),
            attn: Kernel::get(c"vision_attn.kd"),
            shuffle: Kernel::get(c"shuffle_pixels.kd"),
            copy: Kernel::get(c"copy_patch.kd"),
            buf: [1176, H, H, H, H, H, 8960].map(|n| alloc(n * PATCHES * 4)),
            embeddings: alloc(MAX_GROUPS * TOKENS * D * 4),
        })
    }

    pub fn encode(&self, index: usize, group: &FrameGroup) -> Result<()> {
        let (w, h, pool) = (group.width, group.height, group.pool);
        ensure!(
            matches!(w, 16 | 32) && matches!(h, 16 | 32) && matches!(pool, 1 | 2),
            "bad grid"
        );
        let n = w * h;
        let tokens = group.tokens();
        ensure!(
            index + tokens <= MAX_GROUPS * TOKENS && group.pixels.len() == 1176 * n,
            "invalid vision input"
        );

        let [pixels, hidden, x, q, k, v, wide] = self.buf;
        gpu::upload(pixels, &group.pixels);
        self.patch.run(
            (H * n) as u32,
            &[pixels, self.patch_w, self.table, x, w as u64, h as u64],
        );

        let ln = |src, p: [u64; 2], dst| self.norm.run(n as u32, &[src, p[0], p[1], dst]);
        ln(x, self.pre, hidden);
        for l in &self.layers {
            ln(hidden, l.norm1, x);
            l.q.apply(self.mm, x, q, n, 0);
            l.k.apply(self.mm, x, k, n, 0);
            l.v.apply(self.mm, x, v, n, 0);
            self.rope.run((n * 24) as u32, &[q, k, w as u64]);
            self.attn.run((n * 16) as u32, &[q, k, v, x, n as u64]);
            l.o.apply(self.mm, x, hidden, n, 1);

            ln(hidden, l.norm2, x);
            l.fc1.apply(self.mm, x, wide, n, 2);
            l.fc2.apply(self.mm, wide, hidden, n, 1);
        }

        ln(hidden, self.post, x);
        self.shuffle.run(
            (tokens * 6144 / 32) as u32,
            &[x, hidden, w as u64, pool as u64],
        );
        self.adapter[0].apply(self.mm, hidden, x, tokens, 2);
        self.adapter[1].apply(self.mm, x, hidden, tokens, 2);
        self.adapter[2].apply(
            self.mm,
            hidden,
            self.embeddings + (index * D * 4) as u64,
            tokens,
            0,
        );
        gpu::flush();
        Ok(())
    }

    pub fn copy(&self, index: usize, dst: u64) {
        assert!(index < MAX_GROUPS * TOKENS);
        self.copy
            .run(208, &[self.embeddings + (index * D * 4) as u64, dst]);
    }
}
