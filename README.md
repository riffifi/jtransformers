# jtransformers 0.1.0

## Install from GitHub

From a Ject 1.0 application directory:

```sh
ject add jtransformers --git https://github.com/riffifi/jtransformers --branch main
ject native trust jtransformers
ject install --locked
```

Review the native Rust source before trusting it. A Rust toolchain is also required.

A train-from-scratch CPU Transformer library for Ject 1.0. The starter model is a
real decoder-only language model, not an API client or a Markov generator.
The Ject facade calls a Rust native backend. Cargo is needed to build it;
there is no Python, external ML runtime, pretrained weight or network inference
dependency. The implementation is intended for understanding and experimenting
with very small models, not for training production LLMs.

## Quick start

From the package's root:

```sh
ject check
ject test
ject examples/train_text.ject
cargo test --manifest-path native/Cargo.toml --locked
```

The example trains a 1,400-parameter model for 110 Adam updates on eight tiny
sentences. Four **different** subject/verb combinations are only evaluated,
never trained on.

```text
parameters: 1400
train loss: 3.080473641052011 -> 0.16815289858921906
held-out loss: 3.074021878390901 -> 0.5409687464840043
greedy completion: the cat naps.
```

This tests a toy learning task, not broad language capability.

## Use from a Ject application

With the package alongside your application's folder:

```sh
ject add jtransformers --path ../jtransformers
ject native trust jtransformers
ject install --locked
```

If your manifest already uses a native allowlist, add `jtransformers` there
before installing dependencies (or run `ject native trust jtransformers`
first). Native packages run with Ject's process permissions; review the code
before trusting them.

```ject
import "jtransformers" as tx

let vocab = tx.vocabulary("abcabcabc")
let tokens = tx.encode("abcabcabc", vocab)
let windows = tx.windows(tokens, 4)
let model = tx.create(len(vocab), context=4, width=8, heads=2, seed=3)

for _step in 0..60 do
    tx.train_step(model, windows, learning_rate=0.02)
end

let result = tx.generate(model, tx.encode("ab", vocab), 6)
print tx.decode(result, vocab)
tx.save(model, "model.json")
let resumed = tx.load("model.json")
print tx.stats(resumed).step
```

Save the vocabulary array separately (for example with `io.write_json`);
its order must be the same at training and inference. The checkpoint stores
architecture, weights, Adam moments and step, but not the vocabulary.

## API

| Function | What it does |
| --- | --- |
| `create(vocab_size, context=12, width=8, heads=2, layers=1, seed=1)` | Initialize a trainable decoder from a deterministic seed. |
| `stats(model)` | Return architecture in `config`, `parameters`, and Adam `step`. |
| `logits(model, tokens)` | Return one logits row per input position, with a column per token ID. |
| `loss(model, windows)` | Evaluate token-weighted mean next-token cross-entropy, in nats. |
| `train_step(model, windows, learning_rate=0.01)` | Update all weights; report pre-update `loss`, pre-clipping `gradient_norm`, and new `step`. |
| `generate(model, prompt, additional=24, temperature=0.0, seed=1)` | Return the prompt plus generated IDs. Temperature 0 is greedy; positive temperature uses seeded categorical sampling. |
| `serialize(model)`, `deserialize(checkpoint)` | Round-trip a JSON checkpoint string including Adam state. |
| `save(model, path)`, `load(path)` | Write or read the checkpoint; save replaces the destination file. |
| `vocabulary(text)`, `encode(text, vocabulary)`, `decode(tokens, vocabulary)` | Unicode scalar-value character tokenizer. Vocabulary order is deterministic; unknown characters raise an error. |
| `windows(tokens, context, stride=nil)` | Produce full windows of `context+1` tokens. Default stride is `context`. Incomplete trailing windows are omitted. |

Training and evaluation accept 1..32 windows per call. Each window contains
2 through `context+1` IDs; its input is every ID except the last, and the
target is the same window shifted left one token. For larger corpora, split
training and evaluation text **before** making windows, keep the same
training vocabulary, and give the trainer batches of at most 32 windows.
Character tokenization is optional: you can supply your own token IDs.

## Architecture and limits

- Learned token and position embeddings; pre-RMSNorm causal multi-head
  self-attention; residual connections; two-layer ReLU feed-forward block;
  final RMSNorm and untied vocabulary projection. Future positions are
  excluded before attention softmax.
- Float64 on CPU, stable log-sum-exp cross-entropy, reverse-mode autodiff for
  all parameters, Adam with global gradient norm clipping at 1.0. Tests compare
  an analytic gradient to finite differences in every parameter group.
- Limits: vocabulary 2..256, context 1..64, width 2..64, 1..8 heads dividing
  width, and 1..4 layers. Large combinations fail an additional CPU graph
  budget. Generation allows up to 128 new tokens and recomputes the latest
  context on every step, resetting learned positions within that context.
- No GPU, batching acceleration, KV cache, distributed training, dropout,
  model import compatibility, BPE, or pretrained model. Checkpoints are this
  package's own v1 JSON format, not a standard Transformer file format.

## Train on your own small corpus

```sh
ject examples/train_corpus.ject train.txt heldout.txt new-model.json 80
ject examples/sample_corpus.ject new-model.json 'a prompt' 16
```

Use distinct UTF-8 files of 16 to 16,384 characters; evaluation and prompts
must use characters present in the training file. The examples use context
15, evaluate batches of full windows, and store the vocabulary plus model
and Adam state in one JSON bundle. The sample command uses greedy decoding.
