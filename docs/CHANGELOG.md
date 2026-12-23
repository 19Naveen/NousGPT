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
| **`v1.3`** | **`LayerNorm → RMSNorm`** *(10k A/B vs `v1.2`)* | Shakespeare + 1k `cosmopedia-v2` | 1,859,712 | 10,000 | **1.71** | *(this commit)* | **Tie vs `v1.2` (`1.947` vs `1.948`, −2,176 params)** |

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