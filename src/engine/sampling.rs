//! Token sampling with tanh logit soft-capping and nucleus (top-p) filtering.

use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::SmallRng};

pub struct Sampler {
    temp: f32,
    top_p: f64,
    rng: SmallRng,
    logits: Vec<f32>,
    ranked: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(temp: f32, top_p: f64, seed: Option<u64>) -> Self {
        Self {
            temp,
            top_p,
            rng: SmallRng::seed_from_u64(seed.unwrap_or_else(rand::random)),
            logits: Vec::new(),
            ranked: Vec::new(),
        }
    }

    pub fn pick(&mut self, greedy: u32, fetch: impl FnOnce(&mut Vec<f32>)) -> Result<u32> {
        if self.temp == 0. {
            return Ok(greedy);
        }

        fetch(&mut self.logits);
        // Apply model output scaling (1 / sqrt(26)) and tanh soft-cap at 20.
        let cap = |x: f32| 20. * (x * (0.19611613 / 20.)).tanh();
        let max = cap(self.logits[greedy as usize]);
        let mut total = 0.;
        self.ranked.clear();
        for (i, &x) in self.logits.iter().enumerate() {
            let p = ((cap(x) - max) / self.temp).exp();
            total += p as f64;
            if p > 0. {
                self.ranked.push((p, i as u32));
            }
        }
        ensure!(total.is_finite() && total > 0., "bad sampling distribution");

        if self.top_p < 1. {
            // Partition a small prefix first to avoid sorting all 202,048 vocabulary entries.
            let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            let cutoff = total * self.top_p;
            let mut k = 64;
            while k < self.ranked.len() {
                self.ranked.select_nth_unstable_by(k, cmp);
                if self.ranked[..k].iter().map(|x| x.0 as f64).sum::<f64>() >= cutoff {
                    self.ranked.truncate(k);
                    break;
                }
                k *= 4;
            }
            self.ranked.sort_unstable_by(cmp);
            total = 0.;
            for j in 0..self.ranked.len() {
                total += self.ranked[j].0 as f64;
                if total >= cutoff {
                    self.ranked.truncate(j + 1);
                    break;
                }
            }
        }

        let mut x = self.rng.random::<f64>() * total;
        for &(p, id) in &self.ranked {
            x -= p as f64;
            if x <= 0. {
                return Ok(id);
            }
        }
        Ok(greedy)
    }
}

#[test]
fn sampling() {
    let mut greedy = Sampler::new(0., 1., None);
    assert_eq!(greedy.pick(5, |_| panic!()).unwrap(), 5);

    let mut nucleus = Sampler::new(1., 0.1, Some(1));
    for _ in 0..20 {
        assert_eq!(nucleus.pick(1, |x| *x = vec![0., 1., 0.]).unwrap(), 1);
    }
}
