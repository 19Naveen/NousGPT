# NousGPT V1 Study Guide — Detailed Notes

[Open the notebook](../notebooks/02_nousgpt_v1.ipynb) and run its cells in order, or run the modular code with `scripts/train.py` and `scripts/chat.py --prompt`.

## Overview and roadmap

### From Bigram lookup table to a causal Transformer decoder · PyTorch

**Goal:** Build, train, verify, compare, and save a GPT-style language model (`NousGPT` V1) one component at a time — understanding *why* every single piece exists before stacking it into a full decoder.

This guide picks up right where the [Bigram study guide](01_bigram_guide.md) ends. The dataset (`data/input.txt`), 65-character tokenizer, 90/10 split, `AdamW` optimizer, cross-entropy loss, and autoregressive sampling loop stay the same so every change in validation loss comes purely from the architecture.

## Learning roadmap

| Checkpoint | Module / Class | What you will understand |
| :--- | :--- | :--- |
| 0. Embeddings | `EmbeddingLM` | Token embeddings + positional embeddings + LM head |
| 1. Single-head attention | `Head`, `SingleHeadLM` | Queries, keys, values, scaling, causal mask, softmax weighting |
| 2. Multi-head attention | `MultiHeadAttention`, `MultiHeadLM` | Parallel attention heads + output projection |
| 3. Feed-forward MLP | `FeedForward`, `MLPLM` | Per-token computation after attention (`n_embd → 4× → n_embd`) |
| 4. Residual connections | `ResidualLM` | Direct gradient highways (`x = x + sublayer(x)`) |
| 5. LayerNorm & one block | `Block`, `OneBlockLM` | Pre-LN normalization + combining attention and MLP into one block |
| 6. Stacked blocks | `StackedLM` | Repeating independent Transformer blocks (`n_layer`) |
| 7. Dropout & NousGPT V1 | `NousGPT` | Regularization across attention weights, projections, and MLP outputs |

### The entire pipeline (V1)

```text
Token IDs (B, T)
   ↓
Token Embedding + Position Embedding  →  x (B, T, C)
   ↓
┌────────────────────────────────────────────────┐
│  Transformer Block  × n_layer                  │
│  x = x + MultiHeadAttention(LayerNorm(x))      │
│  x = x + Dropout(FeedForward(LayerNorm(x)))    │
└────────────────────────────────────────────────┘
   ↓
Final LayerNorm  →  Linear LM Head  →  Logits (B, T, V)
   ↓
Cross-entropy loss (training)  /  Softmax + sample (inference)
```

---

## 0. From Bigram to embeddings (`EmbeddingLM`)

In the Bigram model, one table mapped a token ID straight to 65 next-token scores. That leaves no room to represent *meaning* separately from *position* or to pass information between tokens.

In `EmbeddingLM`:
- `token_embedding_table` maps each token ID to a vector of size `n_embd` (32).
- `position_embedding_table` maps each position `0 … T−1` to a vector of size `n_embd`.
- Adding them (`tok_emb + pos_emb`) gives each token both *what it is* and *where it sits*.
- `lm_head` (`nn.Linear(n_embd, vocab_size)`) projects the vector back to 65 raw next-token logits.

Without attention, positions still cannot talk to each other — so `EmbeddingLM` is your clean baseline inside the new architecture.

**Source:** [`src/modeling/architectures.py`](../../src/modeling/architectures.py) (`EmbeddingLM`)

---

## 1. Single-head causal self-attention (`Head`, `SingleHeadLM`)

Self-attention lets each token look back at earlier tokens and build a weighted mix of their information.

For every input tensor `x` of shape `(B, T, C)`, a single head learns three linear projections (with `bias=False`):
- **Query (`q`)** — what this token is looking for.
- **Key (`k`)** — what each token offers to be matched against.
- **Value (`v`)** — the information a token passes along when attended to.

Step-by-step math inside `Head.forward`:

```text
1. scores  = (q @ k.transpose(-2, -1)) / sqrt(head_size)   # (B, T, T)
2. scores  = scores.masked_fill(tril[:T, :T] == 0, -inf)   # block future tokens
3. weights = softmax(scores, dim=-1)                       # each row sums to 1
4. out     = weights @ v                                   # (B, T, head_size)
```

- **Why divide by `sqrt(head_size)`?** Without scaling, large dot products push `softmax` into flat regions with tiny gradients.
- **Why mask with `-inf`?** Because `exp(-inf) = 0`, softmax assigns zero probability to every future token. Position `t` can only read positions `0 … t`.
- **Why `register_buffer('tril', ...)`?** The lower-triangular mask is fixed state that moves with the model to CPU/GPU, without being trained by the optimizer.

**Source:** [`src/modeling/layers.py`](../../src/modeling/layers.py) (`Head`)

---

## 2. Multi-head attention (`MultiHeadAttention`, `MultiHeadLM`)

One attention head computes one pattern of relationships per token. Multiple heads let the model attend to different patterns *in parallel* — for example, one head tracking punctuation, another tracking speaker names, and another tracking nearby characters.

Instead of multiplying the parameter count by `n_head`, we split the embedding width evenly:

```text
head_size = n_embd // n_head      # 32 // 4 = 8 per head
```

All 4 heads run independently on `(B, T, 32)` → each returns `(B, T, 8)`. `torch.cat(..., dim=-1)` stitches them back to `(B, T, 32)`, and `self.proj` mixes information across heads.

**Source:** [`src/modeling/layers.py`](../../src/modeling/layers.py) (`MultiHeadAttention`)

---

## 3. Feed-forward network (`FeedForward`, `MLPLM`)

Attention is **communication** — tokens exchange information with each other. The feed-forward network (MLP) is **computation** — each token independently processes the information it just gathered.

```python
nn.Sequential(
    nn.Linear(n_embd, 4 * n_embd),  # expand 32 → 128
    nn.ReLU(),                      # nonlinearity
    nn.Linear(4 * n_embd, n_embd),  # project 128 → 32
)
```

Every token position gets the exact same MLP weights applied independently.

**Source:** [`src/modeling/layers.py`](../../src/modeling/layers.py) (`FeedForward`)

---

## 4. Residual connections (`ResidualLM`)

Deep networks are hard to train if gradients have to pass through every layer multiplicatively — they shrink or explode. A residual (skip) connection keeps a direct path open:

```python
x = x + self.attention(x)
x = x + self.ffwd(x)
```

In backpropagation, addition passes gradients straight through unchanged (`∂(x + f(x))/∂x = 1 + ∂f(x)/∂x`). Each sublayer only needs to learn a *refinement* on top of `x`, rather than rebuilding the whole representation from scratch.

---

## 5. LayerNorm and one Transformer block (`Block`, `OneBlockLM`)

As activations move through many sublayers, their scale can drift. `LayerNorm(n_embd)` normalizes each token's feature vector independently (mean 0, variance 1, then learned scale and shift) so training stays stable.

`NousGPT` V1 uses the **Pre-LN** ordering — normalize *before* each sublayer:

```python
x = x + self.attention(self.ln1(x))
x = x + self.ffwd(self.ln2(x))
```

Wrapping attention + MLP + LayerNorm + residuals into one reusable `Block` module turns a list of separate layers into a clean building block. A final `self.ln_f` normalizes the output right before `lm_head`.

**Source:** [`src/modeling/layers.py`](../../src/modeling/layers.py) (`Block`)

---

## 6. Stacking Transformer blocks (`StackedLM`)

One block lets tokens communicate and think once. Stacking `n_layer` independent blocks lets the model refine representations repeatedly:

```python
self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
```

The `*` unpacks the Python list into separate arguments for `nn.Sequential`. Each block has its **own** weights — they are not shared. In the default V1 config (`n_layer = 8`), parameters jump from `17,857` (`OneBlockLM`) to `106,113` (`StackedLM`).

---

## 7. Dropout and complete `NousGPT` V1

With more parameters, a tiny model can start memorizing the training split instead of generalizing. **Dropout** randomly zeroes a fraction of values during `model.train()` and scales the rest up so the network cannot rely on any single path. During `model.eval()`, dropout turns off automatically.

In V1, dropout (`0.1`) is applied to:
1. Attention weights inside `Head` (after softmax).
2. Output of `MultiHeadAttention` (after `self.proj`).
3. Output of `FeedForward` inside `Block` (before adding to the residual stream).

---

## 8. Verification: the causal invariance test

Before saving any checkpoint, we run a strict sanity check:

1. Take a validation batch `xb`.
2. Clone it and change **only the final token** `changed[:, -1]`.
3. Run both through the model in `eval()` mode.
4. Assert that **all earlier predictions** `[:, :-1]` match within `1e-5`.

If changing the future ever alters the past, your causal mask is broken (future leakage).

**Source:** [`src/training/evaluator.py`](../../src/training/evaluator.py) (`causal_test`)

---

## 9. What's new in training, evaluation, and checkpoints

For the shared dataset, tokenizer, batching, cross-entropy loss, `AdamW` loop, and autoregressive sampling, see [01_bigram_guide.md](01_bigram_guide.md) (and [README.md](../../README.md) for CLI commands). V1 adds:

- **Fixed validation batches** — every checkpoint is scored on the exact same held-out batches for fair comparison.
- **Perplexity (`exp(val_loss)`)** — roughly how many equally likely next characters the model is still unsure between (lower is better).
- **Extended checkpoints (`.pt`)** — alongside `weights` and `chars`, V1 saves `model_name`, `architecture`, `dimensions`, `dropout`, `steps`, and `val_loss`, and verifies reload output against the live model.

**Sources:** [`scripts/train.py`](../../scripts/train.py) · [`src/training/checkpoint.py`](../../src/training/checkpoint.py) · [`src/training/evaluator.py`](../../src/training/evaluator.py)

---

## 10. Revision sheet — new tensor shapes in V1

Using the default V1 config (`B=10`, `T=30`, `C=32`, `H=4`, `head_size=8`). For shared input, target, logits, and flattened loss shapes, see [01_bigram_guide.md](01_bigram_guide.md).

| Tensor | Symbolic shape | V1 shape |
| :--- | :--- | :--- |
| Token + position embeddings | `(B, T, C)` | `(10, 30, 32)` |
| Single head `q`, `k`, `v` | `(B, T, C/H)` | `(10, 30, 8)` |
| Attention scores / weights | `(B, T, T)` | `(10, 30, 30)` |
| Single head output | `(B, T, C/H)` | `(10, 30, 8)` |
| Multi-head concatenated output | `(B, T, C)` | `(10, 30, 32)` |
| MLP hidden layer | `(B, T, 4C)` | `(10, 30, 128)` |

### Check your understanding

1. Why do we add positional embeddings to token embeddings?
2. What would happen if we removed `masked_fill(..., -inf)` from `Head`?
3. Why does using 4 heads with `head_size = 8` keep roughly the same QKV cost as 1 head with `head_size = 32`?
4. What is the difference between what attention does and what `FeedForward` does?
5. Why do we call `model.eval()` before running the causal test, validation loss, and text generation?
6. What does `causal_test` prove — and what bug would make it fail?

<details>
<summary>Show answers</summary>

1. Self-attention itself has no sense of token order; positional embeddings tell the model *where* each token appears.
2. Tokens could peek at future answers during training, causing data leakage and failing the causal test.
3. Each head only projects to `C / 4 = 8` dimensions instead of `32`, so `4 × (32 × 8)` equals `1 × (32 × 32)`.
4. Attention mixes information **across tokens** (communication); the MLP transforms each token vector **independently** (computation).
5. `eval()` disables dropout so predictions are deterministic and use the full network.
6. It proves changing a future token never alters earlier predictions; a missing or flipped triangular mask would make it fail.

</details>
