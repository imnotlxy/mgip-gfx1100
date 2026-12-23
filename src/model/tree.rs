//! Best-first verification tree. A node's physical row need not equal its RoPE depth.
use super::*;

pub(super) const LINEAR: u64 = 0xfedc_ba98_7654_3210;

pub struct Tree {
    tokens: [u32; 16],
    parent: [usize; 16],
    len: usize,
    pub(super) depths: u64,
    paths: [u64; 16],
    pub(super) device: u64,
}

impl Tree {
    pub(super) fn root(token: u32) -> Self {
        Self {
            tokens: [token; 16],
            parent: [0; 16],
            len: 1,
            depths: 0,
            paths: [0; 16],
            device: 0,
        }
    }

    pub(super) fn tokens(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    pub fn child(&self, row: usize, token: u32) -> Option<usize> {
        (row + 1..self.len).find(|&i| self.parent[i] == row && self.tokens[i] == token)
    }

    pub(super) fn depth(&self, row: usize) -> usize {
        ((self.depths >> (row * 4)) & 15) as usize
    }

    pub(super) fn path(&self, row: usize) -> u64 {
        self.paths[row]
    }

    pub(super) fn device_paths(&self) -> u64 {
        self.device + 16 * 4
    }

    // Search the lattice using cumulative log-probability. Each frontier row holds
    // the edges leaving one selected node, conditioned on its candidate rank.
    pub(super) fn build(
        anchor: u32,
        width: usize,
        edges: &[f32],
        ids: &[f32],
        temperature: f32,
        chain: bool,
    ) -> Result<Self> {
        let max_depth = ids.len() / 16;
        ensure!(
            ids.len() == max_depth * 16
                && edges.len() == max_depth * 256
                && (2..=16).contains(&width)
                && (1..width).contains(&max_depth)
                && (!chain || max_depth == width - 1),
            "invalid verification budget"
        );
        let mut tree = Self::root(anchor);
        let mut frontier = [[f32::NEG_INFINITY; 16]; 16];
        let (mut rank, mut score) = (0, 0.0);
        for i in 1..width {
            let prev = i - 1;
            let slot = tree.depth(prev);
            // Reserve one final output for the target's correction or bonus token.
            if slot < max_depth {
                let start = slot * 256 + rank * 16;
                let logits = &edges[start..start + 16];
                ensure!(
                    logits.iter().all(|x| x.is_finite()),
                    "non-finite draft score"
                );
                let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let row = &mut frontier[prev];
                for (dst, &logit) in row.iter_mut().zip(logits) {
                    *dst = (logit - peak) / temperature;
                }
                let norm = row.iter().map(|x| x.exp()).sum::<f32>().ln();
                for x in row {
                    *x += score - norm;
                }
            }
            let mut parent = prev;
            score = f32::NEG_INFINITY;
            for (p, children) in frontier[..i]
                .iter()
                .enumerate()
                .skip(if chain { prev } else { 0 })
            {
                for (r, &s) in children.iter().enumerate() {
                    if s > score {
                        (parent, rank, score) = (p, r, s);
                    }
                }
            }
            frontier[parent][rank] = f32::NEG_INFINITY;
            let depth = tree.depth(parent) + 1;
            tree.tokens[i] = ids[(depth - 1) * 16 + rank].to_bits();
            tree.parent[i] = parent;
            tree.depths |= (depth as u64) << (4 * i);
            tree.paths[i] = tree.paths[parent] | ((i as u64) << (4 * depth));
            tree.len += 1;
        }
        Ok(tree)
    }

    pub(super) fn upload(&mut self, ptr: u64) {
        // First 64 bytes: candidate IDs excluding anchor. Then one nibble per
        // logical position maps each query's ancestors to physical KV rows.
        let mut data = [0f32; 48];
        for i in 1..self.len {
            data[i - 1] = f32::from_bits(self.tokens[i]);
            data[16 + 2 * i] = f32::from_bits(self.paths[i] as u32);
            data[17 + 2 * i] = f32::from_bits((self.paths[i] >> 32) as u32);
        }
        gpu::upload(ptr, &data);
        self.device = ptr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siblings_and_conditioned_children() {
        let ids: Vec<_> = (1..=240).map(f32::from_bits).collect();
        let mut edges = [-100.; 15 * 256];
        // Equal siblings, each with a distinct preferred successor. The root
        // ties break by rank, while the second sibling wins over a deep child.
        edges[0] = 0.;
        edges[1] = 0.;
        edges[256 + 2] = 0.;
        edges[256 + 16 + 3] = 0.;
        let t = Tree::build(42, 5, &edges[..4 * 256], &ids[..4 * 16], 1., false).unwrap();
        assert_eq!(t.child(0, 1), Some(1));
        assert_eq!(t.child(0, 2), Some(2));
        assert_eq!(t.child(1, 19), Some(3));
        assert_eq!(t.child(2, 20), Some(4));
        assert_eq!(t.child(1, 20), None);
        assert_eq!(t.path(4), 0x420);
        assert_eq!(t.depth(4), 2);
    }

    #[test]
    fn short_tail_spends_extra_rows_on_siblings() {
        let ids: Vec<_> = (1..=16).map(f32::from_bits).collect();
        let mut edges = [-100.; 256];
        edges[0] = 0.;
        let t = Tree::build(0, 16, &edges, &ids, 1., false).unwrap();
        assert_eq!(t.tokens().len(), 16);
        for i in 1..16 {
            assert_eq!(t.depth(i), 1);
            assert_eq!(t.child(0, i as u32), Some(i));
        }
        assert!(Tree::build(0, 16, &edges, &ids, 1., true).is_err());
    }

    #[test]
    fn tree_budget_and_chain() {
        let ids: Vec<_> = (1..=240).map(f32::from_bits).collect();
        let edges = [0.; 15 * 256];
        for n in 2..=16 {
            let edges = &edges[..(n - 1) * 256];
            let ids = &ids[..(n - 1) * 16];
            let t = Tree::build(0, n, edges, ids, 1., false).unwrap();
            assert_eq!(t.child(0, n as u32), None);
            assert_eq!(t.child(0, n as u32 - 1), Some(n - 1));
            let chain = Tree::build(0, n, edges, ids, 1., true).unwrap();
            assert_eq!(chain.depth(n - 1), n - 1);
            assert_eq!(chain.path(n - 1), chain.depths);
        }
        let t = Tree::build(0, 16, &edges, &ids, 1., true).unwrap();
        assert_eq!(t.depths, LINEAR);
    }
}
