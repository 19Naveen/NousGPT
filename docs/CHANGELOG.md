# NousGPT Progress Log

A simple record of every version: **what changed**, **did it get better**, and **how it actually talks**.

> **How to read the score (`bits/char`):**
> **Lower = better.** It works fairly even when we switch from character-level (`v1`) to BPE (`v1.1`).
> *(We only compare raw `Val Loss` directly when two runs use the same tokenizer and dataset.)*

---

## Scoreboard

| Version | What's new | Data | Params | Steps | `bits/char` ↓ | Commit | Did it improve? |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **`v0`** | Bigram (1-char lookup) | Shakespeare | 4,225 | 5,000 | **3.73** | `4185f62` | Starting baseline |
| **`v1`** | First Transformer (`char`, 65 tokens, `T=30`) | Shakespeare | 106,113 | 10,000 | **2.79** | `4185f62` | **−0.94 vs `v0` (−25%)** |
| **`v1.1`** | BPE (`1,024` tokens) + longer context (`T=128`) + bigger batch (`64`) | Shakespeare + 1k `cosmopedia-v2` | 170,560 | 10,000 | **2.33** | `ed751ab` | **−0.46 vs `v1` (−17%)** |
| **`v1.2`** | **4× wider `n_embd` (`32 → 128`)** | Shakespeare + 1k `cosmopedia-v2` | 1,861,888 | 10,000 | **1.71** | `7a62cb8` | **−0.61 vs `v1.1` (−26%)** |
| **`v1.3`** | **`LayerNorm → RMSNorm`** *(10k A/B vs `v1.2`)* | Shakespeare + 1k `cosmopedia-v2` | 1,859,712 | 10,000 | **1.71** | `8fd47db` | **Tie vs `v1.2` (`1.947` vs `1.948`, −2,176 params)** |
| **`v1.4`** | **`ReLU MLP → SwiGLU`** *(10k A/B vs `v1.3`)* | Shakespeare + 1k `cosmopedia-v2` | 1,853,568 | 10,000 | **1.68** | `0f95024` | **−0.04 vs `v1.3` (`1.905` vs `1.947`, −6,144 params!)** |
| **`v1.5`** | **`Learned Pos → RoPE`** *(10k A/B vs `v1.4`)* | Shakespeare + 1k `cosmopedia-v2` | 1,837,184 | 10,000 | **1.67** | `71a1aa1` | **−0.01 vs `v1.4` (`1.894` vs `1.905`, −16,384 params!)** |
| **`v1.6`** | **Scale up (`C=256, H=8, L=8, T=256`) + SDPA + warmup/cosine + grad clip + UltraChat 200K mix + resumable checkpoints** | Shakespeare (`10%`) + 12k `cosmopedia-v2` (`45%`) + 12k `ultrachat_200k` (`45%`) | 6,818,048 | 10,000 | **1.36** | *(this commit)* | **−0.30 vs `v1.5` (−18%! zero overfitting)** |

---

## `v1.6` — Scale Up + SDPA + Warmup/Cosine + Mixed 3-Source Data + Resumable Checkpoints

**What we changed**
- Scaled the model (`3.71×` larger): `block_size: 128 → 256`, `n_embd: 128 → 256`, `n_head: 4 → 8`, `n_layer: 8`.
- Switched attention in `Head.forward()` to `F.scaled_dot_product_attention(..., is_causal=True)`.
- Added training recipe upgrades: linear warmup (`5%`) + cosine decay (`6e-4 → 6e-5`), AdamW `weight_decay=0.01`, `grad_clip=1.0`, `zero_grad(set_to_none=True)`.
- Added **`HuggingFaceH4/ultrachat_200k`** (`split="train_sft"`, formatted as `Role:\ncontent` + `\n\n` to match `scripts/chat.py`), **per-source 90/10 split**, and **weighted mixed batches** (`shakespeare=0.10`, `cosmopedia=0.45`, `ultrachat=0.45`). Trained a fresh `v1024` BPE tokenizer (`200k` chars split evenly across all 3 sources) for the committed local RTX 5070 Ti checkpoint (`2.49` pooled chars/token vs the earlier Colab T4 run's `61.8M` train / `6.9M` val tokens).
- Added atomic resumable checkpointing every `1,000` steps (`MyDrive/NousGPT/v1.6/nousgpt_v1.6_resume.pt` on Colab, `models/checkpoints/` locally, plus `--save-every` / `--resume` in `scripts/train.py`).

**Numbers — committed checkpoint (`10,000` steps on local RTX 5070 Ti, PyTorch `2.16.0+cu132`, `163.8M` tokens seen)**
- Params: `1,837,184 → 6,818,048` (`3.71×` larger)
- Data: `114,878,272` chars (`41,523,078` train tokens / `4,613,677` val tokens)
- Mixed Val Loss: `7.106 →` **`2.326`** | Perplexity: **`10.24`** *(higher raw token loss than the Colab T4 run because the 3-source BPE tokenizer packs more chars/token — compare `bits/char` below)*
- **`bits/char`: `1.362`** *(weighted-mix exact val-slice `chars/token`; vs `v1.5`: `1.666`, **`−0.304` better / −18%**; vs Colab T4 `v1.6`: `1.398`, **`−0.036` better**!)*
- Per-source val breakdown (`eval_batches=20`, `eval_seed=456`, weighted avg `val_loss=2.312` | `PPL=10.09`):
  - `shakespeare`: `val_loss = 3.075` | `PPL = 21.64` | `2.222 chars/tok` | **`1.997 bpc`** *(Colab T4: `1.929 bpc`)*
  - `cosmopedia`: `val_loss = 2.185` | `PPL = 8.89` | `2.458 chars/tok` | **`1.282 bpc`** *(Colab T4: `1.335 bpc`, **`−0.053`**)*
  - `ultrachat`: `val_loss = 2.269` | `PPL = 9.67` | `2.517 chars/tok` | **`1.300 bpc`** *(Colab T4: `1.351 bpc`, **`−0.051`**)*
- Batch loss at step `10,000`: `2.335` (vs `2.326` val — **zero overfitting** on the mixed run!)
- Grad norm: steady `0.325–0.430` throughout training
- Time on RTX 5070 Ti: **`856.99s` (`14.3 min`, ~`86s` per `1,000` steps)** — **`5.9×` faster** than Colab T4 (`5028.6s` / `83.8 min`)
- Causal test: passed (verified at end of training and on reload on CUDA)
- Saved file: `models/nousgpt_v1.6.pt` (`42.14 MB` — includes `~16.8 MB` of unused `self.tril` buffers kept for `v1.5` compat; replaced the earlier Colab T4 checkpoint)

**Training curve (RTX 5070 Ti)**
- `Step     1/10000 | Loss: 7.108 | LR: 0.0000024 | Grad Norm: 0.325`
- `Step  2000/10000 | Loss: 2.786 | LR: 0.0005675 | Grad Norm: 0.389`
- `Step  4000/10000 | Loss: 2.470 | LR: 0.0004385 | Grad Norm: 0.392`
- `Step  6000/10000 | Loss: 2.401 | LR: 0.0002637 | Grad Norm: 0.393`
- `Step  8000/10000 | Loss: 2.306 | LR: 0.0001169 | Grad Norm: 0.403`
- `Step 10000/10000 | Loss: 2.335 | LR: 0.0000600 | Grad Norm: 0.430`

**Comparison vs earlier Colab T4 run (replaced by local checkpoint)**
- Data tokens: `61,760,599` train / `6,862,290` val (`114.9M` chars)
- Mixed Val Loss: `7.065 → 1.612` | Perplexity: `5.01` | **`1.398 bpc`**
- Per-source: `shakespeare 1.929 bpc`, `cosmopedia 1.335 bpc`, `ultrachat 1.351 bpc`
- Time on T4: `5028.6s` (`83.8 min`, ~`503s` per `1,000` steps) | Batch loss @ 10k: `1.646` | Grad norm: `0.313–0.353`

**What we learned**
- **Massive jump in quality & generalization:** scaling data (`114.9M` chars) + model (`6.82M`) + training recipe + tighter 3-source BPE dropped `bits/char` from `1.666 → 1.362` (`−18%`) and erased `v1.5`'s `0.16` train/val memorization gap.
- **Massive local speedup:** moving from Colab T4 to the local RTX 5070 Ti dropped a 10k-step run from `83.8 min → 14.3 min` (`~4.6 GB` VRAM used out of `15.5 GB`).
- **Better compression helps `cosmopedia` & `ultrachat`:** tighter 3-source `v1024` BPE let each 256-token window cover more text, lowering `bits/char` by `−0.053` on `cosmopedia` and `−0.051` on `ultrachat` vs Colab T4, at a small cost on `shakespeare` (`1.997` vs `1.929`).
- **Next cleanup win (`v2`):** switch to a custom `V = 8,192` byte-level BPE (HF `tokenizers`, replacing the slow pure-Python encoder) + **weight tying** (`~8.39M` params, ~`2×` more text per `256`-token window), and drop the unused `self.tril` buffers (`−16.8 MB` checkpoint size).

**Sample output** (`"The "` at end of RTX 5070 Ti training)
```text
The Fastest

With its reputation, they couldn't that they could watch for their people's love and own occupance of whatever could take their passion for mental health. 

With the ability to figure out what we need to be inspired and avoided, I quickly realized that life had the 
```

**Sample output** (`"ROMEO:"`, reload check with `seed=42`)
```text
ROMEO::***
------------------

At its core, CALS provide fats and resources staffed by warm and exhaustion because they were accused as goes just too much.

CALL: At first glance, Apple updates the field of Lion Street Scho
```

**Sample output (earlier Colab T4 run, `"ROMEO:"`)**
```text
ROMEO:
Warwick that spirit be, which must be wish'd with feasts,
From hating best. My princes dares.

CATESBY:
How talk'd of death, break not ones as those
dumplings from their royal death, that the fatal streed
with bed of twenty-wine sulcension
That hates him, like an hour whom by the eye
At more unfair than E
```

---

## `v1.5` — `Learned Pos → RoPE` (A/B Test vs `v1.4`)

**What we changed**
- Added `RotaryEmbedding` (`persistent=False` cos/sin buffers) and `apply_rope()` in `src/modeling/layers.py`; rotated `q` and `k` inside `Head.forward()`.
- Removed `position_embedding_table` from `src/modeling/architectures.py` (`_embed()` now returns `token_embedding_table(idx)` directly).
- Kept **every other setting identical** to `v1.4` (`RMSNorm`, `SwiGLU`, `vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.4`)**
- Params: `1,853,568 → 1,837,184` (**`−16,384` fewer** — dropped `128 × 128` position table; `rope` buffers excluded from `.pt`)
- Val Loss: `7.136 → 1.894` *(vs `v1.4`: `1.905`, **`−0.011` better**!)*
- Perplexity: **`6.65`** *(vs `v1.4`: `6.72`)*
- **`bits/char`: `1.666`** *(vs `v1.4`: `1.675`, **`−0.009` better**!)*
- Batch loss at step `1,000`: **`2.221`** *(vs `v1.4`: `2.423`, **`−0.202` faster learning!**)*
- Batch loss at step `10,000`: **`1.732`** *(vs `v1.4`: `1.789`, **`−0.057`**!)*
- Time on T4: `957.1s` *(vs `v1.4`: `803.6s`, `+153.5s` — 32 Python-loop head calls + `apply_rope`)*
- Causal test: passed (verified on Colab and locally on CUDA)
- Saved file: `models/nousgpt_v1.5.pt` (`9.1 MB`)

**What we learned**
- **Massive early speedup in learning:** RoPE dropped step-1k loss from `2.423 → 2.221` and reached our best score yet (`val_loss = 1.894`, `PPL = 6.65`, **`1.666 bits/char`**) with **`16,384` fewer parameters**.
- **Train vs val gap widened slightly** (`1.732` train vs `1.894` val, vs `v1.4`'s `1.789` vs `1.905`) — the stronger model is starting to memorize our `4.9M`-char corpus, which means **more data** (or higher dropout / weight decay) will pay off big next.
- **Speed takeaway:** Per-head Python `apply_rope` added `+153.5s` on T4. Packing QKV + `F.scaled_dot_product_attention` (Flash Attention) is the biggest speed win available for `v1.6`.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I know trow more for my friend, for that I may
Be kneun a madness of this rice. Stoo good,
What that you can I have made crystal car to
friven in the gaddours?

DUKE VINCENTIO:
True, sacred, for that I have too fomed?

LORD STER:
You were all to fears, some appare of things now,
For yet enter them
```

---

## `v1.4` — `ReLU MLP → SwiGLU` (A/B Test vs `v1.3`)

**What we changed**
- Added `SwiGLU` (`F.silu(w_gate(x)) * w_val(x) → w_out`, `hidden_dim = int(2 * (4 * n_embd) / 3) = 341`, all `bias=False`) inside `FeedForward` (`src/modeling/layers.py`).
- Fixed accidental `from torch import dropout` import and removed duplicate dropout inside `FeedForward` (`Block` already applies dropout after `ffwd`).
- Kept **every other setting identical** to `v1.3` (`RMSNorm`, `vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.3`)**
- Params: `1,859,712 → 1,853,568` (**`−6,144` fewer**!)
- Val Loss: `7.080 → 1.905` *(vs `v1.3`: `1.947`, **`−0.042` better**!)*
- Perplexity: **`6.72`** *(vs `v1.3`: `7.01`)*
- **`bits/char`: `1.675`** *(vs `v1.3`: `1.713`, **`−0.038` better**!)*
- Time on T4: `803.6s` *(vs `v1.3`: `759.6s`, `+44.0s` — 3 matmuls + SiLU gate)*
- Causal test: passed (verified on Colab and locally on CUDA)
- Saved file: `models/nousgpt_v1.4.pt` (`9.2 MB`)

**What we learned**
- **Clear real gain:** SwiGLU beat ReLU at **every single step** from 1,000 (`2.423` vs `2.515`) to 10,000 (`1.789` vs `1.840`) — with **6,144 fewer parameters**.
- Trade-off: `+44s` slower per 10k steps on T4 because of the extra gating projection (`w_gate` + `w_val` + `w_out`).

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I am troyed, for my friend, for that I may
marvelles that may have often with thee! farewell,
If that you can priorute hurt improve
Like an intended buried our loyal age. By thinking upon my face,
Let's diversity and fresh estimudes, while custom'd,
These winds early fullers are his flower, their feebleent, re
```

---

## `v1.3` — `LayerNorm → RMSNorm` (A/B Test vs `v1.2`)

**What we changed**
- Added custom `RMSNorm` (`src/modeling/layers.py`) and replaced `ln1`, `ln2`, `ln_f` (`nn.LayerNorm`) with `norm1`, `norm2`, `norm_f` (`RMSNorm`) in `Block` and `NousGPT`.
- Kept **every other setting identical** to `v1.2` (`vocab_size=1024`, `T=128`, `B=64`, `C=128`, `H=4`, `L=8`, `seed=42`, `10,000` steps).

**Numbers (10k-step apples-to-apples vs `v1.2`)**
- Params: `1,861,888 → 1,859,712` (**`−2,176` fewer** — dropped 17 × 128 bias terms)
- Val Loss: `7.030 → 1.947` *(vs `v1.2` 10k: `1.948`, diff `−0.001`)*
- Perplexity: **`7.01`** *(vs `v1.2` 10k: `7.02`)*
- **`bits/char`: `1.713`** *(vs `v1.2` 10k: `1.714`)*
- Time on T4: `759.6s` *(vs `v1.2` 10k: `724.9s`, `+34.7s`)*
- Causal test: passed
- Saved file: `models/nousgpt_v1.3.pt` (`9.18 MB`)

**What we learned**
- **Quality:** `RMSNorm` matched `LayerNorm` almost identically (`1.947` vs `1.948` at 10k steps) with fewer parameters — confirming why modern LLMs (LLaMA, DeepSeek, MiniMind) drop mean-centering and bias.
- **Speed gotcha:** Our hand-written Python `RMSNorm` (`x.pow(2).mean(...)`) was slightly **slower** than PyTorch's fused CUDA `nn.LayerNorm` kernel (`759.6s` vs `724.9s`). Switching to PyTorch's built-in fused **`nn.RMSNorm(dim)`** unlocks the real speedup.
- **Compatibility note:** Renaming `ln* → norm*` breaks loading older `v1`/`v1.1`/`v1.2` checkpoints unless `checkpoint.py` auto-detects `norm_type`.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
I know troy unwill be tood with his soul
And bring he our madness and passionric that helps.

LUCIO:
Well? he must never be all improved; and that if he had spiding more
Dave the gracious one else still across his very dower.

EXABET:
Come, to reinforce he was.

JULIET:
Dare his flower, now, it will enter him
```

---

## `v1.2` — Wider Model (`n_embd: 32 → 128`)

**What we changed**
- Widened `n_embd` from **`32 → 128`** (4× wider, ~11× more parameters: `170,560 → 1,861,888`).
- Kept everything else the same as `v1.1` (`vocab_size=1024`, `block_size=128`, `batch_size=64`, `n_head=4`, `n_layer=8`, `dropout=0.1`, `lm_head` `bias=False`).

**Numbers**
- Data: `4,904,096` chars → `2,989,878` BPE tokens (`100%` Shakespeare + `1,000` `cosmopedia-v2` rows, `1.64×` chars/tok)
- Run (`10,000` steps, `691.5s` / `11.5 min` on T4): val loss `7.023 → 1.948` | Perplexity **`7.02`** | **`bits/char`: `1.714`**
- Causal test: passed (Colab T4)
- Saved file: `models/nousgpt_v1.2.pt` (`9.2 MB`, `10,000` steps)

**What we learned**
- Widening `n_embd` alone gave the **biggest single quality jump yet** — **`−0.61 bits/char` (−26%)** over `v1.1`.
- Output jumped from broken fragments (`"kebroting"`, `"structraad"`) to readable Shakespeare-style phrasing with speaker tags and line structure (`"The traitor will be more face knows never will make thee."`, `"My liege is..."`, `"Tell me, let's tell your true..."`). Grammar is still shaky.
- Loss was still falling at step `10,000` (batch loss `2.507 → 1.850` from step `1,000`), so more steps should help.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
And that no not she will have done, sir:
The traitor will be more face knows never will make thee.
My liege is unnotriremed straight.

First,
Now, let's tell me old kings about--still be words
Bore to us reverence with the hands,
In thy. Tell me, let's tell your true did so be in these curtail trends:
Could says
```

---

## `v1.1` — Byte-level BPE & More Data

**What we changed**
- Built our own byte-level **BPE tokenizer** (`src/preprocessing/bpe.py`, `vocab_size = 1024`) trained on `100k` Shakespeare + `100k` `cosmopedia-v2` chars (`1.64×` fewer tokens than raw characters).
- Added **HuggingFace streaming** (`src/preprocessing/sources.py`) with `FILE_SOURCES` and `HF_SOURCES` registries, so adding a dataset is 1 line.
- Added **BPE caching** under `data/cache/` (reuses saved merges; repeat startup dropped from `51.5s → 3.5s`).
- Set `lm_head` to `bias=False` (still loads `v1` automatically) and added BPE-aware checkpoint saving/loading.
- Scaled training on Colab **Tesla T4 GPU**: `block_size = 128`, `batch_size = 64`, `n_embd = 32`, `n_head = 4`, `n_layer = 8`, `dropout = 0.1`.

**Numbers**
- Data: `4,904,096` chars → `2,989,878` BPE tokens (`100%` Shakespeare + `1,000` `cosmopedia-v2` rows)
- Val Loss: `7.066 → 2.644` | Perplexity: `14.06` | **`bits/char`: `2.325`**
- Time: `565.9s` (`9.4 min`) | Causal test: passed
- Saved file: `models/nousgpt_v1.1.pt` (`2.8 MB`)
- *(Earlier quick test with `VOCAB_SIZE=512`, `3,000` steps: `val_loss=2.823`, `1.46×` chars/token, `~2.80 bits/char`.)*

**What we learned**
- It learned **both** domains — `"ROMEO:"` triggers Shakespeare dialogue, while `"The "` triggers modern textbook-style prose.
- Still too narrow (`n_embd = 32`) for clean grammar — widening `n_embd` is the next big upgrade.

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Put stay with warnith, sir; wreements go know my kebroting kind me that are with who the my favor.

SY:
Wou good is structraad the would fest scas deligious:
But who brother too when our he how to des encounton,
we about off twourativies, nat
```

---

## `v1` — First Transformer (Character-Level)

**What we changed**
- Converted the learning notebook into a clean project under `src/{preprocessing,modeling,training,inference}/`, `configs/default.py`, and `scripts/{train,generate}.py` with `--version` support.
- Pre-LN Transformer decoder: token + position embeddings → 8 blocks (4-head causal attention + 4× ReLU MLP + LayerNorm + residuals + dropout `0.1`) → linear LM head.
- Added automated causal invariance check and checkpoint reload verification.

**Numbers**
- Data: TinyShakespeare (`1,115,394` chars, `65` unique chars)
- Config: `block_size = 30`, `batch_size = 10`, `n_embd = 32`, `n_head = 4`, `n_layer = 8`
- Val Loss: `1.932` | Perplexity: `6.90` | **`bits/char`: `~2.79`**
- Saved file: `models/nousgpt_v1.pt` (`608 KB`)

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Fir as foul this seg the meddy all of your conguesent me,
Yorse King will sayd but that twee muke I with,
God it ditles mange with pounshing.

KING Murd hath we me mach not shall he is wife:
Whose ca
```

---

## `v0` — Bigram Baseline

**Commit:** `4185f62`

**What we changed**
- Single lookup table (`nn.Embedding(65, 65)`) predicting the next character from only the current character.

**Numbers**
- Data: TinyShakespeare (`1,115,394` chars, `65` unique chars, val split `111,540` tokens)
- Val Loss: **`2.582`** (full val split) | Perplexity: **`13.22`** | **`bits/char`: `3.725`**
- Saved file: `models/bigram_model.pth` (`19 KB`)

**What we learned**
- Learns common 2-letter combos (`th`, `he`, `in`) and newlines, but has zero memory of previous words — lots of random uppercase noise (`ASzfannqn`, `GQO,uthoth`).

**Sample output** (`"ROMEO:"`)
```text
ROMEO:
Kitloulfe
T:
Cay:
we my char n.
ASzfannqn nd fe tVI e tar ENTo lampir cqdrd FI be
thall k! gnl he?

D:
TEWTithu

ereie t

NUSQOf:
IFat nde lzJhocthino?
NI h-chow n?

W
Suavn if GQO,uthoth.U&SOVI:'sod
```

---

## Template for Next Version

```markdown
## `vX` — Short title

**What we changed**
- (1–2 clear bullet points)

**Numbers**
- Data / Tokenizer: ...
- Config: `T=...`, `B=...`, `C=...`, `H=...`, `L=...`
- Val Loss: `... → ...` | Perplexity: `...` | **`bits/char`: `...`**
- Saved file: `models/nousgpt_vX.pt`

**What we learned**
- ...

**Sample output** (`"ROMEO:"`)
```text
...