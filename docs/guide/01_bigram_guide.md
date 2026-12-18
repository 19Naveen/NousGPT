# Bigram Model Creation Study Guide — Detailed Notes

[Open the notebook](../notebooks/01_bigram.ipynb) and run its cells in order. The links below identify the corresponding notebook stages; code identifiers refer to the cells in those stages. The "Open corresponding section" links use JupyterLab's section-anchor format, so open this guide in JupyterLab (`jupyter lab`) for clickable jumps. In VS Code the links open the notebook at the top because VS Code does not support notebook anchors.

## Overview and roadmap

### A beginner's practical guide · PyTorch · Karpathy → MiniMind

**Goal:** Build, train, evaluate, generate text with, and save a character-level language model. Understand every operation before moving to attention and GPT.

This notebook expands your original implementation, retaining its character tokenizer, Tiny Shakespeare dataset, batch size of 10, training context length of 20, AdamW optimizer, and 5,000 training iterations. It does not introduce a Transformer yet.

**How to use this guide:** Run the cells from top to bottom in Jupyter or Google Colab. Use these notes alongside the notebook stages, inspect the outputs, and try the small experiments. On a fresh local environment install PyTorch and Matplotlib (`pip install torch matplotlib`). No GPU is required for this model.

## Learning roadmap

| Stage | What you will understand |
|---|---|
| 1. Dataset | Where the model gets its learning examples |
| 2. Tokenization | Convert text into numerical IDs |
| 3. Training data | Shift targets, build batches and read tensor shapes |
| 4. Model | Understand embedding lookup and trainable parameters |
| 5. Prediction | Logits, softmax and probabilities |
| 6. Loss | Reshape tensors and compare predictions with correct answers |
| 7. Learning | Gradients, backpropagation, AdamW and the training loop |
| 8. Evaluation | Training versus validation loss, charts and learned probabilities |
| 9. Inference | Autoregressive generation and sampling |
| 10. Persistence | Save and reload trained weights and tokenizer |
| 11. Next steps | Why attention is necessary and how to progress toward GPT |

### The entire pipeline

```text
Raw text → Token IDs → Shifted input/target batches
                         ↓
                    Embedding table → Logits
                         ↑               ↓
                    Weight update ← Cross-entropy loss ← Target IDs
                          (backpropagation + optimizer)

Trained embedding → Softmax → Sample next token → Append → Repeat
```

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#1.-Load-the-dataset).

## 1. Load the dataset

A language model learns patterns from examples. Here our training material is Karpathy's Tiny Shakespeare dataset, a plain-text collection of Shakespeare dialogue. We use it to learn **next-character prediction**, not to teach a chatbot how to answer instructions.

`Path` represents a file path. `exists()` checks whether we already downloaded it, and `urlretrieve()` downloads it only if missing. This avoids creating duplicate files such as `input.txt.1`. `read_text()` loads the file as a Python string using UTF-8. `text[:500]` previews the first 500 characters without printing the entire dataset.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#2.-Build-a-character-level-tokenizer).

## 2. Build a character-level tokenizer

Computers work with numbers, not raw strings. A tokenizer assigns a unique integer ID to every token in its vocabulary. In our model, a token is a single character, including spaces, punctuation and newline characters.

`set(text)` removes repeated characters, `sorted(...)` puts them into a consistent order, and `len(chars)` counts the unique characters. The original Shakespeare run had **65 unique characters**. A token ID is just a label: ID 20 is not more meaningful than ID 17.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#2.1-Encoding-and-decoding).

### 2.1 Encoding and decoding

`enumerate(chars)` produces `(index, character)` pairs. The dictionary comprehensions create two reverse mappings: `stoi` (string to integer) and `itos` (integer to string). `encode()` replaces each character with its ID; `decode()` maps IDs back to characters and joins them.

For example, in the original vocabulary, `HELLO` maps to `[20, 17, 24, 24, 27]`. Repeated characters receive the same ID. Unlike modern subword tokenizers, our tokenizer cannot handle a character that is absent from its vocabulary.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#2.2-Convert-text-to-a-tensor).

### 2.2 Convert all text into a PyTorch tensor

A tensor is a multidimensional collection of numbers. `torch.tensor()` converts our Python list of IDs into a tensor. `dtype=torch.long` means 64-bit integers, which are appropriate for embedding indices and class-index targets in PyTorch. The original data has shape `(1115394,)`: one long sequence of IDs, not 1,115,394 different tokens in the vocabulary.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#3.-Prepare-training-and-validation-data).

## 3. Prepare training and validation data

Training data is used to update the weights; validation data is held out to measure how well the model predicts unseen examples. We keep the first 90% for training and the final 10% for validation. `int()` truncates the split index, and slicing divides the same original sequence into two non-overlapping portions. Never use validation batches to update the optimizer.

### 3.1 The 90/10 split

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#3.2-Create-inputs-and-targets).

### 3.2 Create the questions and correct answers

A language model predicts the next token. We construct the correct answers by shifting the same text by one character.

```text
Text:    H E L L O
X:       H E L L
Y:       E L L O
         ↓ ↓ ↓ ↓
Pairs:  H→E E→L L→L L→O
```

`block_size=8` is the size used for this introductory experiment. We take eight IDs for `x`, then eight IDs starting one position later for `y`. We need nine original tokens to make eight next-token examples.

A prefix such as `x[:t+1]` contains all tokens up to position `t`, but **this bigram model uses only the current token** to predict the next one. Printing the decoded characters makes that limitation visible.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#3.3-Data-loader:-batching).

### 3.3 Data loader: batching

The model trains on several sequences together. Its training configuration is **batch_size = 10** and **block_size = 20**. The preceding short slice only illustrates the input/target shift; `get_batch` uses the training configuration.

| Line / operation | Meaning |
|---|---|
| `torch.manual_seed(19082004)` | Sets the random seed for reproducibility in a comparable environment |
| `torch.randint(...)` | Picks ten random starting positions; the upper bound is exclusive so there is always one more token for the target |
| `data_split[i:i+block_size]` | Extracts 20 input IDs |
| `data_split[i+1:i+block_size+1]` | Extracts 20 next-token IDs, shifted one position |
| `torch.stack(...)` | Stacks equal-size sequences into a two-dimensional tensor |
| `return x, y` | Returns questions and correct answers together |

`get_batch("train")` draws from the training split; `get_batch("val")` draws from the validation split. Sampling is with replacement: examples may repeat or overlap.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#3.3-Data-loader:-batching).

### Read the batch shape

```text
x_batch (10, 20)                  y_batch (10, 20)
Sequence 1   [20 input IDs]  →   [20 correct next IDs]
Sequence 2   [20 input IDs]  →   [20 correct next IDs]
...                              ...
Sequence 10  [20 input IDs]  →   [20 correct next IDs]
```

There are 200 input positions and 200 correct answers per batch. Neither tensor contains embeddings; both contain integer IDs. Batching increases the number of examples processed at once, not the number of model parameters.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#4.-Create-the-model).

## 4. Create the actual model: a trainable embedding table

`torch.nn` provides neural-network components such as `Embedding`, `Linear` and `Module`. `torch.nn.functional` provides tensor operations such as `softmax` and `cross_entropy`.

`nn.Embedding(num_embeddings, embedding_dim)` creates a trainable table. Passing an integer ID retrieves its row. For example, `nn.Embedding(4, 3)` has four rows, each containing three trainable values. The default weights are randomly initialized.

In this notebook we deliberately choose `nn.Embedding(vocab_size, vocab_size)`. Each row corresponds to one current token and each column corresponds to one possible next token. The row is used **directly as next-token logits**. This is a neural bigram model, not yet a Transformer.

| Quantity | Value for Shakespeare |
|---|---:|
| Rows (current token IDs) | 65 |
| Columns (next-token scores) | 65 |
| Trainable parameters | 4,225 |

Unlike this special bigram architecture, a GPT usually uses an independent embedding dimension and an output projection (LM head) to produce vocabulary-sized logits.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#4.1-Visualize-embedding-lookup).

### 4.1 Visualize embedding lookup

The plot below uses the actual model's `embedding.weight` table. Each input ID selects its corresponding row; there is no matrix multiplication in the lookup. The weights are random at this point because training has not started.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#5.-Forward-pass).

## 5. Forward pass: produce predictions

`embedding(x_batch)` retrieves a full row of 65 scores for every input ID. The output has shape `(B, T, C)`; the embedding adds its output dimension to the input shape.

| Axis | Symbol | Value | Meaning |
|---|---|---:|---|
| 0 | B | 10 | Independent sequences per batch |
| 1 | T | 20 | Tokens per sequence |
| 2 | C | 65 | Possible next-token classes |

```text
(10, 20) → embedding lookup → (10, 20, 65)
200 input IDs                 200 vectors of 65 scores
```

The model has 4,225 weights, even though the output contains 13,000 scores. The same table is reused for each input. If two positions contain the same ID, their logits are identical in a bigram model.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#5.1-Convert-logits-to-probabilities).

### 5.1 Logits versus probabilities: softmax

Logits are raw scores, which can be negative or positive. Softmax converts them to nonnegative probabilities whose sum is 1. Higher logits receive higher probabilities.

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

Here $z_i$ is a logit and $p_i$ is the corresponding probability. `dim=-1` applies softmax over the final axis, which contains the 65 vocabulary scores at each position. `probs[0, 0]` is the probability distribution for the first token of the first sequence.

Softmax does not learn or change any weights; it only transforms the current scores. The plot shows the ten highest probabilities before training, so they are not necessarily sensible.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#6.-Measure-prediction-error).

## 6. Loss: measure prediction errors

Cross-entropy evaluates how much probability the model assigns to the true next token. For a single correct token, the loss is $-\ln(p_{\text{correct}})$. A small loss means the correct token received high probability.

| Probability of correct token | Loss |
|---:|---:|
| 1% | 4.605 |
| 10% | 2.303 |
| 50% | 0.693 |
| 90% | 0.105 |
| 100% | 0 |

### 6.1 Why do we reshape logits and targets?

PyTorch's `F.cross_entropy` expects the class axis in position 1 (e.g. `(N, C)` or `(N, C, ...)`). Our output is `(B, T, C)`, with classes in the last position. We combine the batch and time axes so every row represents one prediction.

```text
logits:  (10, 20, 65) → (200, 65)  200 rows of 65 possible answers
 y_batch: (10, 20)    → (200,)     200 correct token IDs
```

`reshape` changes the arrangement, not the values or number of elements. A target is just the correct integer class index, so `(200,)` is appropriate rather than `(200, 1)` or `(200, 65)`. We **do not** pass targets through `embedding`.

### 6.2 Calculate the real model's loss

`B, T, C = logits.shape` unpacks the three dimensions **before** we use them. `logits.reshape(B*T, C)` gives one row per prediction and `y_batch.reshape(B*T)` gives the matching answer IDs. `F.cross_entropy` performs log-softmax internally, so pass **raw logits**, not `probs`. `loss.item()` extracts the scalar as a normal Python number.

Uniform guessing across 65 classes has loss $\ln(65)\approx 4.1744$. Randomly initialized logits need not be uniform, so the actual initial loss may be higher. The original notebook recorded about 4.7608 for its first batch.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#7.-Learn-from-gradients).

## 7. How does the model learn?

Training modifies the weights to reduce loss. **Backpropagation computes gradients; the optimizer updates weights.** These are separate operations.

A gradient measures how a small change in a weight affects loss. A positive gradient means increasing that weight locally increases loss, while a negative gradient means increasing it locally reduces loss. A simple gradient descent update is:

$$w_{\text{new}}=w_{\text{old}}-\eta\,g$$

Here $\eta$ is the learning rate and $g$ is the gradient. AdamW (our actual optimizer) uses moving averages of gradients and squared gradients, adaptive step sizes and decoupled weight decay, rather than this simple SGD formula.

### Train the real model for 5,000 iterations

We now connect the pieces from earlier sections. `optim.AdamW(embedding.parameters(), lr=1e-3)` registers the model's existing trainable parameters with the optimizer. `1e-3` means 0.001. `range(max_iters)` repeats the training process 5,000 times, and `% 500` prints only every 500 steps. The final condition also prints the last step (index 4999).

| Step | Code | Purpose |
|---|---|---|
| 1 | `xb, yb = get_batch("train")` | Select fresh training examples |
| 2 | `optimizer.zero_grad()` | Clear accumulated gradients |
| 3 | `logits = embedding(xb)` | Retrieve current predictions |
| 4 | `B, T, C = logits.shape` | Read current tensor dimensions |
| 5 | `reshape(...)` | Align predictions and target IDs |
| 6 | `F.cross_entropy(...)` | Compute the average prediction error |
| 7 | `loss.backward()` | Compute gradients through the loss |
| 8 | `optimizer.step()` | Update the embedding weights in place |
| 9 | `loss.item()` | Record scalar loss for inspection and plotting |

**Where is the actual model?** The variable `embedding` is the model. Its `.weight` tensor stores all of the learned values. There is no separate LLM hidden inside the optimizer. We have built a small bigram language model with no attention or other layers.

Each iteration contains 200 prediction positions, so 5,000 iterations process 1,000,000 positions (including repeated samples). Loss varies because each batch is different. The printed loss is calculated before that iteration's weight update. Do not reinitialize the embedding inside the loop. Rerunning the training cell continues from current weights but creates a fresh AdamW optimizer state; rerun the initialization cell as well if you want a new model.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#8.-Inspect-and-evaluate-the-model).

## 8. Inspect the trained model and evaluate it

### 8.1 Plot training loss

Plot the actual values collected in `loss_history`. A rolling average smooths out the noise caused by random batches. The chart is generated from the current run, not hard-coded values. A downward trend is evidence of fitting the training data, but it is not proof of generalization.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#8.2-Evaluate-on-validation-data).

### 8.2 Evaluate on held-out validation data

`@torch.no_grad()` avoids building gradient graphs. `embedding.eval()` sets evaluation mode; this simple embedding has no dropout or batch normalization, so the mode does not change its predictions. We average losses over 100 batches from each split to get a more stable estimate. Neither `backward()` nor `optimizer.step()` is called here.

Perplexity is `exp(loss)`: lower is better when comparing models using the same tokenizer and evaluation data. It can be understood loosely as the effective number of equally likely choices per token, not as prediction accuracy. The evaluation samples batches rather than scoring every token in each split.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#8.3-Inspect-learned-probabilities).

### 8.3 Visualize what the model actually learned

`weights_before` is a detached copy made before training. The current `embedding.weight` contains the updated parameters. We compare the next-character distribution for a single input character before and after training. This is the real learned distribution, not a fabricated example. The chart shows the ten most likely characters according to the trained model, with their earlier probabilities for comparison.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#8.-Inspect-and-evaluate-the-model).

### Original notebook results (historical reference)

The uploaded notebook recorded these batch losses. They are retained here as a reference, not claimed as outputs from a new execution. The updated notebook has additional diagnostic cells, so random sampling and values may differ.

| Step | Loss |
|---:|---:|
| 0 | 4.7659 |
| 500 | 4.1154 |
| 1000 | 3.7729 |
| 1500 | 3.4738 |
| 2000 | 3.1094 |
| 2500 | 2.9703 |
| 3000 | 2.6701 |
| 3500 | 2.8150 |
| 4000 | 2.5409 |
| 4500 | 2.4114 |
| 4999 | 2.6939 |

The original run's loss decreased overall, but the final sampled batch was harder than the batch at step 4500. Validation is needed to assess generalization.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#9.-Generate-text).

## 9. Inference: generate text using trained weights

Training changes weights. Inference uses the learned weights without updating them. Text generation is **autoregressive**: predict one new token, append it, then repeat.

```text
Current sequence: H E L L
                    ↓
          Model predicts each position
          H→?  E→?  L→?  L→?
                            ↓ keep last position
                    65 logits → Softmax → Sample O
                            ↓
                    H E L L O
```

### 9.1 The generation function

| Operation | Explanation |
|---|---|
| `@torch.no_grad()` | Turns off gradient tracking during generation |
| `for _ in range(max_new_tokens)` | Generates exactly one token per iteration |
| `embedding(idx)` | Looks up prediction vectors for every input position |
| `logits[:, -1, :]` | All batches, last token only, all vocabulary scores: `(B, C)` |
| `F.softmax(logits, dim=-1)` | Converts the last-token scores into probabilities |
| `torch.multinomial(probs, num_samples=1)` | Samples a token ID from each probability distribution, shape `(B, 1)` |
| `torch.cat((idx, idx_next), dim=1)` | Appends the new token along the sequence axis |
| `return idx` | Returns the initial context and all generated IDs |

Sampling is different from `argmax`: the most likely token is favored but lower-probability tokens may also be chosen. This adds variety. We retain your Karpathy-style full-sequence generation code for learning; a bigram needs only the final ID, so `embedding(idx[:, -1])` would produce the same last-position logits more efficiently. A future GPT will need the context, not just the final token.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#9.2-Generate-from-a-prompt).

### 9.2 Understand the generated text

The zero tensor has shape `(1, 1)` and begins generation with token ID 0. In the original vocabulary that is a newline, not a special beginning-of-sequence token. After 500 new tokens the shape becomes `(1, 501)` because the initial token is included. `output[0]` selects the only generated sequence and `tolist()` converts the tensor to Python IDs for decoding.

Your original generated sample began `?B3MESShint w I:` and continued with fragments resembling English. That is expected: a character bigram learns local transitions but cannot remember previous words or distinguish identical last characters in different contexts.

Try a text prompt instead. In a bigram, the last character alone determines the next-token distribution; a longer prompt does not improve context awareness.

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#10.-Save-the-model).

## 10. Save and reload the model

The trained model currently lives in memory. Restarting the notebook kernel destroys those in-memory parameters. A PyTorch `state_dict` stores its parameter tensors, but not the architecture, tokenizer or training dataset. Save the ordered character list with the weights so every token keeps exactly the same ID on reload.

The checkpoint below is for inference. Resuming training with identical optimizer momentum would also require saving and restoring the optimizer state and training progress.

### 10.1 Save

**Notebook stage:** [Open corresponding section](../notebooks/01_bigram.ipynb?#10.2-Reload-and-verify).

### 10.2 Reload and verify

Recreate the same architecture using the saved vocabulary length. `load_state_dict` copies the trained weights into the new model. `map_location="cpu"` makes the saved tensors loadable on a CPU. `weights_only=True` uses the restricted checkpoint loader; load only trusted files. Verify both weight tensors match. We also recreate the token-to-ID and ID-to-token dictionaries from the saved vocabulary.

**Notebook reference:** [Open the notebook](../notebooks/01_bigram.ipynb).

## 11. Revision sheet — what you have built

| Term | What it means in our notebook |
|---|---|
| Token | A single character |
| Vocabulary | Ordered list of unique characters |
| Token ID | Integer index into that list |
| Batch | Ten independent sequences processed together |
| Block size | Twenty input positions per training sequence; actual bigram context is one token |
| Embedding | Trainable table; in this model also the entire predictor |
| Logits | Raw next-token scores |
| Softmax | Converts scores to a distribution |
| Cross-entropy | Average negative log probability of the correct target |
| Gradient | Local sensitivity of loss to a weight |
| Backpropagation | Computes gradients through the operations |
| Optimizer | Updates the parameters using gradients |
| Inference | Generate predictions without training |
| Checkpoint | Saved weights and information needed to restore their meaning |

### Tensor-shape cheat sheet

| Tensor | Symbolic shape | Shakespeare configuration |
|---|---|---|
| Input IDs | `(B, T)` | `(10, 20)` |
| Correct next IDs | `(B, T)` | `(10, 20)` |
| Model weights | `(V, V)` | `(65, 65)` |
| Logits / probabilities | `(B, T, V)` | `(10, 20, 65)` |
| Flattened logits | `(B*T, V)` | `(200, 65)` |
| Flattened targets | `(B*T,)` | `(200,)` |
| Loss | `()` | Scalar |
| Weight gradients | `(V, V)` | `(65, 65)` |
| Last-position logits during inference | `(B, V)` | `(1, 65)` |
| Sampled token during inference | `(B, 1)` | `(1, 1)` |

### Check your understanding

1. Why do we use 65 columns in this embedding table?
2. Why do the inputs and targets have the same shape, but logits have an extra dimension?
3. Does reshaping change any prediction values?
4. What is the difference between `loss.backward()` and `optimizer.step()`?
5. Where are the trained weights stored? What happens if you restart the kernel?
6. Why does the model generate nonsensical text even after the loss falls?

<details>
<summary>Show answers</summary>

1. Each column is the score for a possible next token; there are 65 choices.
2. Each input ID has one correct next ID, but the model produces 65 candidate scores per input.
3. No. It only reorganizes the same elements and keeps targets aligned.
4. Backward computes gradients; the optimizer updates weights.
5. `embedding.weight` in memory; save a checkpoint before restarting.
6. A bigram uses only the current character, so it cannot model long-range context.

</details>

## 12. Next lesson — NousGPT V1

You have learned the full next-token training lifecycle. Continue to [NousGPT V1 Study Guide](02_nousgpt_v1_guide.md) to add token/position embeddings, causal self-attention, multi-head attention, MLP layers, residuals, LayerNorm, stacked Transformer blocks, and dropout.

**References:** [Karpathy's Let's build GPT lecture](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [Karpathy's accompanying code](https://github.com/karpathy/ng-video-lecture) · [MiniMind project](https://jingyaogong.github.io/minimind/). These are learning references, not code imported by this notebook.

