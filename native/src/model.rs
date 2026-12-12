use serde::{Deserialize, Serialize};

const WORK_MAX: usize = 1_500_000;
pub const CLIP_NORM: f64 = 1.0;
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vocab_size: usize,
    pub context: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if !(2..=256).contains(&self.vocab_size)
            || !(1..=64).contains(&self.context)
            || !(2..=64).contains(&self.width)
            || !(1..=8).contains(&self.heads)
            || !(1..=4).contains(&self.layers)
            || self.width % self.heads != 0
        {
            return Err("invalid config: vocab 2..256, context 1..64, width 2..64, heads 1..8 dividing width, layers 1..4".into());
        }
        let d = self.width;
        let s = self.context;
        let estimate = self.count()
            + self.layers * s * (21 * d * d + 6 * s * d + 15 * d + 5 * s * self.heads)
            + s * (2 * d * self.vocab_size + 5 * self.vocab_size + 16 * d);
        if estimate > WORK_MAX {
            return Err("config exceeds this CPU implementation's per-window graph budget".into());
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        let d = self.width;
        (2 * self.vocab_size + self.context) * d + self.layers * (8 * d * d + 2 * d) + d
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    pub version: u32,
    pub config: Config,
    pub weights: Vec<f64>,
    pub moment: Vec<f64>,
    pub variance: Vec<f64>,
    pub step: u32,
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f64 {
        // SplitMix64: deterministic across platforms and seeds, not cryptographic.
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

#[derive(Clone, Copy)]
enum Op {
    Leaf,
    Add(usize, usize),
    Mul(usize, usize),
    Scale(usize, f64),
    Exp(usize),
    Ln(usize),
    InvSqrt(usize),
    Relu(usize),
}

struct Tape {
    data: Vec<f64>,
    ops: Vec<Op>,
    tracked: bool,
}
impl Tape {
    fn new(weights: &[f64], tracked: bool) -> Self {
        Self {
            data: weights.to_vec(),
            ops: if tracked {
                vec![Op::Leaf; weights.len()]
            } else {
                Vec::new()
            },
            tracked,
        }
    }

    fn put(&mut self, value: f64, op: Op) -> usize {
        let i = self.data.len();
        self.data.push(value);
        if self.tracked {
            self.ops.push(op);
        }
        i
    }
    fn constant(&mut self, value: f64) -> usize {
        self.put(value, Op::Leaf)
    }
    fn add(&mut self, a: usize, b: usize) -> usize {
        self.put(self.data[a] + self.data[b], Op::Add(a, b))
    }
    fn mul(&mut self, a: usize, b: usize) -> usize {
        self.put(self.data[a] * self.data[b], Op::Mul(a, b))
    }
    fn scale(&mut self, a: usize, c: f64) -> usize {
        self.put(self.data[a] * c, Op::Scale(a, c))
    }
    fn exp(&mut self, a: usize) -> usize {
        self.put(self.data[a].exp(), Op::Exp(a))
    }
    fn ln(&mut self, a: usize) -> usize {
        self.put(self.data[a].ln(), Op::Ln(a))
    }
    fn inv_sqrt(&mut self, a: usize) -> usize {
        self.put(1.0 / self.data[a].sqrt(), Op::InvSqrt(a))
    }
    fn relu(&mut self, a: usize) -> usize {
        self.put(self.data[a].max(0.0), Op::Relu(a))
    }
    fn dot(
        &mut self,
        a: impl IntoIterator<Item = usize>,
        b: impl IntoIterator<Item = usize>,
        zero: usize,
    ) -> usize {
        let mut sum = zero;
        for (u, v) in a.into_iter().zip(b) {
            let term = self.mul(u, v);
            sum = self.add(sum, term);
        }
        sum
    }

    fn logsumexp(&mut self, ids: &[usize], zero: usize) -> usize {
        let peak = ids
            .iter()
            .map(|&i| self.data[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = self.constant(-peak);
        let mut sum = zero;
        for &i in ids {
            let x = self.add(i, shift);
            let e = self.exp(x);
            sum = self.add(sum, e);
        }
        let log = self.ln(sum);
        let correction = self.constant(peak);
        self.add(log, correction)
    }

    fn gradients(&self, out: usize) -> Vec<f64> {
        let mut grad = vec![0.0; self.data.len()];
        grad[out] = 1.0;
        for (i, op) in self.ops.iter().copied().enumerate().rev() {
            let g = grad[i];
            if g == 0.0 {
                continue;
            }
            match op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    grad[a] += g;
                    grad[b] += g;
                }
                Op::Mul(a, b) => {
                    grad[a] += g * self.data[b];
                    grad[b] += g * self.data[a];
                }
                Op::Scale(a, c) => grad[a] += g * c,
                Op::Exp(a) => grad[a] += g * self.data[i],
                Op::Ln(a) => grad[a] += g / self.data[a],
                Op::InvSqrt(a) => grad[a] += -0.5 * g * self.data[i].powi(3),
                Op::Relu(a) => {
                    if self.data[a] > 0.0 {
                        grad[a] += g;
                    }
                }
            }
        }
        grad
    }
}

#[derive(Clone, Copy)]
struct Block {
    attn_norm: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    ff_norm: usize,
    up: usize,
    down: usize,
}

struct Layout {
    position: usize,
    blocks: Vec<Block>,
    final_norm: usize,
    head: usize,
}

impl Layout {
    fn new(c: &Config) -> Self {
        let d = c.width;
        let position = c.vocab_size * d;
        let mut at = position + c.context * d;
        let mut blocks = Vec::new();
        for _ in 0..c.layers {
            let attn_norm = at;
            let q = attn_norm + d;
            let k = q + d * d;
            let v = k + d * d;
            let o = v + d * d;
            let ff_norm = o + d * d;
            let up = ff_norm + d;
            let down = up + 2 * d * d;
            at = down + 2 * d * d;
            blocks.push(Block {
                attn_norm,
                q,
                k,
                v,
                o,
                ff_norm,
                up,
                down,
            });
        }
        Self {
            position,
            blocks,
            final_norm: at,
            head: at + d,
        }
    }
}

fn linear(tape: &mut Tape, ids: &[usize], start: usize, outputs: usize, zero: usize) -> Vec<usize> {
    (0..outputs)
        .map(|j| {
            tape.dot(
                ids.iter().copied(),
                (0..ids.len()).map(|i| start + i * outputs + j),
                zero,
            )
        })
        .collect()
}

fn norm(tape: &mut Tape, ids: &[usize], start: usize, zero: usize) -> Vec<usize> {
    let square_sum = tape.dot(ids.iter().copied(), ids.iter().copied(), zero);
    let mean = tape.scale(square_sum, 1.0 / ids.len() as f64);
    let eps = tape.constant(1e-5);
    let corrected = tape.add(mean, eps);
    let inverse = tape.inv_sqrt(corrected);
    ids.iter()
        .enumerate()
        .map(|(i, &id)| {
            let scaled = tape.mul(id, inverse);
            tape.mul(scaled, start + i)
        })
        .collect()
}

fn forward(tape: &mut Tape, c: &Config, input: &[usize]) -> Vec<Vec<usize>> {
    let d = c.width;
    let head_width = d / c.heads;
    let attention_scale = 1.0 / (head_width as f64).sqrt();
    let weights = Layout::new(c);
    let zero = tape.constant(0.0);
    let mut hidden: Vec<Vec<usize>> = input
        .iter()
        .enumerate()
        .map(|(pos, &token)| {
            (0..d)
                .map(|i| tape.add(token * d + i, weights.position + pos * d + i))
                .collect()
        })
        .collect();
    for block in weights.blocks {
        let norms: Vec<_> = hidden
            .iter()
            .map(|row| norm(tape, row, block.attn_norm, zero))
            .collect();
        let q: Vec<_> = norms
            .iter()
            .map(|row| linear(tape, row, block.q, d, zero))
            .collect();
        let k: Vec<_> = norms
            .iter()
            .map(|row| linear(tape, row, block.k, d, zero))
            .collect();
        let v: Vec<_> = norms
            .iter()
            .map(|row| linear(tape, row, block.v, d, zero))
            .collect();
        for pos in 0..hidden.len() {
            let mut attended = Vec::with_capacity(d);
            for h in 0..c.heads {
                let left = h * head_width;
                let right = left + head_width;
                // Future tokens are excluded rather than masked after exponentiation.
                let scores: Vec<_> = k[..=pos]
                    .iter()
                    .map(|previous| {
                        let score = tape.dot(
                            q[pos][left..right].iter().copied(),
                            previous[left..right].iter().copied(),
                            zero,
                        );
                        tape.scale(score, attention_scale)
                    })
                    .collect();
                let lse = tape.logsumexp(&scores, zero);
                let subtract = tape.scale(lse, -1.0);
                let probs: Vec<_> = scores
                    .iter()
                    .map(|&score| {
                        let shifted = tape.add(score, subtract);
                        tape.exp(shifted)
                    })
                    .collect();
                for j in left..right {
                    attended.push(tape.dot(
                        probs.iter().copied(),
                        v[..=pos].iter().map(|row| row[j]),
                        zero,
                    ));
                }
            }
            let projected = linear(tape, &attended, block.o, d, zero);
            let attention_residual: Vec<_> = hidden[pos]
                .iter()
                .zip(projected)
                .map(|(&a, b)| tape.add(a, b))
                .collect();
            let ff_in = norm(tape, &attention_residual, block.ff_norm, zero);
            let up = linear(tape, &ff_in, block.up, 2 * d, zero);
            let activated: Vec<_> = up.iter().map(|&id| tape.relu(id)).collect();
            let down = linear(tape, &activated, block.down, d, zero);
            hidden[pos] = attention_residual
                .iter()
                .zip(down)
                .map(|(&a, b)| tape.add(a, b))
                .collect();
        }
    }
    hidden
        .iter()
        .map(|row| {
            let output = norm(tape, row, weights.final_norm, zero);
            linear(tape, &output, weights.head, c.vocab_size, zero)
        })
        .collect()
}

impl Checkpoint {
    pub fn new(config: Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let n = config.count();
        let d = config.width;
        let mut rng = Rng(seed);
        let mut weights = (0..n)
            .map(|_| (rng.next() - 0.5) * 0.8 / (d as f64).sqrt())
            .collect::<Vec<_>>();
        let layout = Layout::new(&config);
        for b in layout.blocks {
            weights[b.attn_norm..b.attn_norm + d].fill(1.0);
            weights[b.ff_norm..b.ff_norm + d].fill(1.0);
        }
        weights[layout.final_norm..layout.final_norm + d].fill(1.0);
        Ok(Self {
            version: 1,
            config,
            weights,
            moment: vec![0.0; n],
            variance: vec![0.0; n],
            step: 0,
        })
    }

    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        let n = self.config.count();
        if self.version != 1
            || self.weights.len() != n
            || self.moment.len() != n
            || self.variance.len() != n
            || self
                .weights
                .iter()
                .chain(&self.moment)
                .chain(&self.variance)
                .any(|x| !x.is_finite())
            || self.variance.iter().any(|&v| v < 0.0)
        {
            return Err("invalid checkpoint schema, parameter count, or numeric state".into());
        }
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[usize], min: usize, max: usize) -> Result<()> {
        if tokens.len() < min
            || tokens.len() > max
            || tokens.iter().any(|&i| i >= self.config.vocab_size)
        {
            return Err(format!("expected {min}..{max} token IDs below vocab_size"));
        }
        Ok(())
    }

    pub fn logits(&self, tokens: &[usize]) -> Result<Vec<Vec<f64>>> {
        self.validate_tokens(tokens, 1, self.config.context)?;
        let mut tape = Tape::new(&self.weights, false);
        let scores = forward(&mut tape, &self.config, tokens);
        let logits: Vec<Vec<_>> = scores
            .iter()
            .map(|row| row.iter().map(|&index| tape.data[index]).collect())
            .collect();
        if logits.iter().flatten().any(|x| !x.is_finite()) {
            return Err("non-finite logits".into());
        }
        Ok(logits)
    }

    fn loss_graph(&self, window: &[usize], tracked: bool) -> Result<(Tape, usize)> {
        self.validate_tokens(window, 2, self.config.context + 1)?;
        let mut tape = Tape::new(&self.weights, tracked);
        let logits = forward(&mut tape, &self.config, &window[..window.len() - 1]);
        let zero = tape.constant(0.0);
        let mut loss = zero;
        for (&target, row) in window[1..].iter().zip(logits) {
            let lse = tape.logsumexp(&row, zero);
            let neg = tape.scale(row[target], -1.0);
            let term = tape.add(lse, neg);
            loss = tape.add(loss, term);
        }
        if !tape.data[loss].is_finite() {
            return Err("non-finite loss; check your checkpoint".into());
        }
        Ok((tape, loss))
    }

    fn batch_sizes(windows: &[Vec<usize>]) -> Result<usize> {
        if windows.is_empty() || windows.len() > 32 {
            return Err("expected a batch of 1..32 token windows".into());
        }
        Ok(windows.iter().map(|w| w.len().saturating_sub(1)).sum())
    }

    pub fn loss(&self, windows: &[Vec<usize>]) -> Result<f64> {
        let tokens = Self::batch_sizes(windows)?;
        let mut total = 0.0;
        for window in windows {
            let (tape, loss) = self.loss_graph(window, false)?;
            total += tape.data[loss];
        }
        let avg = total / tokens as f64;
        if !avg.is_finite() {
            return Err("non-finite evaluation loss".into());
        }
        Ok(avg)
    }

    pub fn train(&mut self, windows: &[Vec<usize>], learning_rate: f64) -> Result<(f64, f64)> {
        let tokens = Self::batch_sizes(windows)?;
        if !(learning_rate > 0.0 && learning_rate <= 1.0) {
            return Err("learning rate must be in (0, 1]".into());
        }
        let mut grad = vec![0.0; self.weights.len()];
        let mut total = 0.0;
        for window in windows {
            let (tape, loss) = self.loss_graph(window, true)?;
            total += tape.data[loss];
            for (g, value) in grad.iter_mut().zip(tape.gradients(loss)) {
                *g += value / tokens as f64;
            }
        }
        let norm = grad.iter().fold(0.0_f64, |norm, &g| norm.hypot(g));
        if !norm.is_finite() || !total.is_finite() {
            return Err("non-finite training gradient or loss".into());
        }
        let clip = if norm > CLIP_NORM {
            CLIP_NORM / norm
        } else {
            1.0
        };
        let next_step = self
            .step
            .checked_add(1)
            .ok_or("training step counter is full")?;
        let correction1 = 1.0 - 0.9_f64.powf(f64::from(next_step));
        let correction2 = 1.0 - 0.999_f64.powf(f64::from(next_step));
        // Build next state separately so invalid numeric updates cannot partially alter the model.
        let mut weights = self.weights.clone();
        let mut moment = self.moment.clone();
        let mut variance = self.variance.clone();
        for (i, g) in grad.into_iter().enumerate() {
            let g = g * clip;
            moment[i] = 0.9 * moment[i] + 0.1 * g;
            variance[i] = 0.999 * variance[i] + 0.001 * g * g;
            weights[i] -= learning_rate * (moment[i] / correction1)
                / ((variance[i] / correction2).sqrt() + 1e-8);
            if !weights[i].is_finite() || !moment[i].is_finite() || !variance[i].is_finite() {
                return Err("non-finite Adam update".into());
            }
        }
        self.step = next_step;
        self.weights = weights;
        self.moment = moment;
        self.variance = variance;
        Ok((total / tokens as f64, norm))
    }

    pub fn generate(
        &self,
        prompt: &[usize],
        additional: usize,
        temperature: f64,
        seed: u64,
    ) -> Result<Vec<usize>> {
        self.validate_tokens(prompt, 1, 4096)?;
        if additional > 128
            || !temperature.is_finite()
            || !(0.0..=10.0).contains(&temperature)
            || (temperature > 0.0 && temperature < 0.001)
        {
            return Err(
                "generation: at most 128 new tokens; temperature 0 (greedy) or 0.001..10".into(),
            );
        }
        let mut rng = Rng(seed);
        let mut output = prompt.to_vec();
        for _ in 0..additional {
            let start = output.len().saturating_sub(self.config.context);
            let logits = self.logits(&output[start..])?;
            let logits = logits.last().ok_or("missing logits")?;
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            if temperature == 0.0 {
                output.push(best);
                continue;
            }
            let peak = logits[best];
            let probs: Vec<_> = logits
                .iter()
                .map(|&v| ((v - peak) / temperature).exp())
                .collect();
            let mut pick = rng.next() * probs.iter().sum::<f64>();
            let mut token = best;
            for (i, p) in probs.into_iter().enumerate() {
                pick -= p;
                if pick < 0.0 {
                    token = i;
                    break;
                }
            }
            output.push(token);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_gradients_match_finite_difference_in_every_parameter_group() {
        let config = Config {
            vocab_size: 5,
            context: 4,
            width: 4,
            heads: 2,
            layers: 2,
        };
        let mut model = Checkpoint::new(config, 711).unwrap();
        let data = vec![vec![0, 3, 1, 4, 2]];
        let (tape, out) = model.loss_graph(&data[0], true).unwrap();
        let grad = tape.gradients(out);
        let layout = Layout::new(&model.config);
        let b1 = layout.blocks[0];
        let b2 = layout.blocks[1];
        let groups = [
            0,
            layout.position,
            b1.attn_norm,
            b1.q,
            b1.k,
            b1.v,
            b1.o,
            b1.ff_norm,
            b1.up,
            b1.down,
            b2.attn_norm,
            b2.q,
            b2.k,
            b2.v,
            b2.o,
            b2.ff_norm,
            b2.up,
            b2.down,
            layout.final_norm,
            layout.head,
            model.weights.len(),
        ];
        for bounds in groups.windows(2) {
            let i = (bounds[0]..bounds[1])
                .max_by(|&a, &b| grad[a].abs().total_cmp(&grad[b].abs()))
                .unwrap();
            let saved = model.weights[i];
            let h = 1e-5;
            model.weights[i] = saved + h;
            let plus = model.loss(&data).unwrap();
            model.weights[i] = saved - h;
            let minus = model.loss(&data).unwrap();
            model.weights[i] = saved;
            let expected = (plus - minus) / (2.0 * h);
            let actual = grad[i] / 4.0;
            assert!(
                actual.abs() > 1e-8,
                "expected a nonzero gradient for group {}",
                bounds[0]
            );
            assert!(
                (actual - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                "parameter {i}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn checks_train_reject_atomically() {
        let config = Config {
            vocab_size: 3,
            context: 2,
            width: 4,
            heads: 2,
            layers: 1,
        };
        let mut model = Checkpoint::new(config, 2).unwrap();
        let original = model.weights.clone();
        assert!(model.train(&[vec![1, 2, 0], vec![0, 4]], 0.02).is_err());
        assert_eq!(model.step, 0);
        assert_eq!(model.weights, original);
        assert!(model.train(&[vec![1, 2, 0]], 0.02).is_ok());
        assert_eq!(model.step, 1);
        assert_ne!(model.weights, original);
    }
}
