# Matryoshka Representation Learning (MRL)

## What Is It?

Matryoshka Representation Learning (MRL) is a **training technique** for embedding models. It was introduced in the NeurIPS 2022 paper by Kusupati et al.

The name comes from **Russian nesting dolls (Matryoshka dolls)**. Just like how a large doll contains progressively smaller dolls inside it, an MRL-trained embedding contains progressively smaller valid embeddings nested within it.

**The core idea:** A single model produces a 1024-dimensional vector, but the first 512 dimensions are *also* a valid embedding. So are the first 256. And the first 128. And the first 64. You can chop the vector at any of these checkpoints and still get a high-quality representation.

---

## The Problem MRL Solves

### Traditional Embeddings Are Rigid

When you use a standard embedding model (e.g., one that outputs 1024 dimensions), every single application that uses those embeddings must:

1. **Store** all 1024 floats per vector (= 4,096 bytes per vector in float32).
2. **Compare** all 1024 dimensions during similarity search.
3. **Load** all 1024 dimensions into RAM for the HNSW index.

This is wasteful because:
- Not every use case needs maximum precision. A rough product search on a mobile app doesn't need the same fidelity as a medical literature retrieval system.
- At **billion-scale** (1 billion vectors × 4 KB each = **~4 TB of RAM**), this becomes financially impractical.

### What About Just Using PCA?

You *could* apply dimensionality reduction (PCA, random projections, autoencoders) after training. But these techniques:
- Were applied **after** the model was trained, so the model was never taught to concentrate important information into specific dimensions.
- Always lose some information unpredictably.
- Require an extra processing step and sometimes an extra model.

**MRL eliminates all of these problems by changing how the model is trained.**

---

## How MRL Training Works (Step by Step)

### Step 1: Define Your Target Dimensions

Before training, you pick a set of dimension checkpoints. For example:

```
M = {32, 64, 128, 256, 512, 1024}
```

These are the sizes at which you want the embedding to be useful.

### Step 2: Forward Pass (Normal)

During training, the model processes an input (e.g., a sentence) and produces a full embedding vector:

```
e = [e_1, e_2, e_3, ..., e_1024]    # full 1024-d embedding
```

### Step 3: Truncate Into Multiple Sub-Vectors

The training procedure slices this vector into prefixes at each checkpoint:

```
e_1:32   = [e_1, e_2, ..., e_32]       # first 32 dims
e_1:64   = [e_1, e_2, ..., e_64]       # first 64 dims
e_1:128  = [e_1, e_2, ..., e_128]      # first 128 dims
e_1:256  = [e_1, e_2, ..., e_256]      # first 256 dims
e_1:512  = [e_1, e_2, ..., e_512]      # first 512 dims
e_1:1024 = [e_1, e_2, ..., e_1024]     # full vector
```

### Step 4: Compute Loss at Each Scale

A contrastive loss is computed independently for each truncated prefix. This is the **multi-granularity contrastive loss**:

```
L_MRL = Σ (for each m in M)  c_m × L_contrastive(e_1:m, e+_1:m, {e-_1:m})
```

Where:
- **`L_contrastive`** is the standard contrastive loss (e.g., InfoNCE).
- **`e+`** is the embedding of a positive (similar) example.
- **`{e-}`** are embeddings of negative (dissimilar) examples.
- **`c_m`** is a weighting factor (often just 1 for all scales).

**The key:** Every prefix is directly supervised. The model gets gradient signal telling it: "your first 32 dimensions must be good enough to distinguish similar from dissimilar items."

### Step 5: Backpropagate All Losses Together

All losses from all scales are summed and backpropagated in a single training step. This forces the model to learn a **coarse-to-fine** ordering:

- **Dimensions 1–32:** Most critical, high-level semantic information.
- **Dimensions 33–64:** Additional detail refining the coarse representation.
- **Dimensions 65–128:** Even more nuance.
- **Dimensions 129–1024:** Progressively finer distinctions.

Think of it like a JPEG image: the first bytes give you a blurry version. More bytes give you more detail. You can stop decoding at any point and have a usable (if less detailed) image.

---

## Why This Prevents Information Loss

| Approach | When Dimensionality Reduction Happens | Result |
|---|---|---|
| **PCA / Random Projection** | *After* training | Model never learned to concentrate info; loss is unpredictable |
| **Train a smaller model** | Requires a *separate* model | Different model, different embedding space, can't mix results |
| **Autoencoder compression** | *After* training, needs decoder | Extra model at inference; lossy reconstruction |
| **MRL** | *During* training | Model explicitly learns to front-load semantics; truncation is a designed feature |

Key properties:

1. **Front-loading:** The multi-scale loss forces the model to pack the most discriminative features into the earliest dimensions. It's analogous to how a Fourier transform concentrates energy in low-frequency coefficients.

2. **Graceful degradation:** As you reduce dimensions, quality drops smoothly—not catastrophically. Benchmarks show:
   - 1024-d → 512-d: **< 1%** recall loss
   - 1024-d → 256-d: **< 2%** recall loss
   - 1024-d → 64-d:  **~10%** recall loss (still very usable)

3. **No auxiliary model:** You don't need a separate encoder, decoder, or projection head. The truncated prefix IS the embedding. Just slice the array.

---

## Practical Storage Savings

Storage in vector databases scales linearly with dimensions:

```
storage_per_vector = dimensions × bytes_per_float
```

With `float32` (4 bytes per float):

| Dimensions | Bytes/Vector | 1 Million Vectors | 1 Billion Vectors |
|---|---|---|---|
| 1024 | 4,096 B (4 KB) | ~4 GB | ~4 TB |
| 512 | 2,048 B (2 KB) | ~2 GB | ~2 TB |
| 256 | 1,024 B (1 KB) | ~1 GB | ~1 TB |
| 128 | 512 B | ~512 MB | ~512 GB |
| 64 | 256 B | ~256 MB | ~256 GB |

**Going from 1024 to 256 dimensions saves 75% of storage.** With 3× replication (standard in production databases), that's 3 TB → 750 GB saved at billion scale.

---

## Two-Stage Retrieval Pattern

This is the most powerful practical application of MRL in production:

### Stage 1: Fast Broad Recall (Small Dimensions)

- Use **truncated** embeddings (e.g., 128-d or 256-d) in the HNSW index stored in RAM.
- Run an Approximate Nearest Neighbour (ANN) search to fetch a broad set of candidates (e.g., top 100–200).
- This is extremely fast because: fewer dimensions → smaller index → faster distance computation.

### Stage 2: Precise Re-ranking (Full Dimensions)

- For the 100–200 candidates from Stage 1, load their **full** 1024-d embeddings from disk/SSD.
- Re-score each candidate with exact cosine similarity against the full query embedding.
- Return the final top-k results (e.g., top 5–10).

```
[User Query]
     |
     v
[Encode with Jina v5 → 1024-d vector]
     |
     ├──(truncate to 256-d)──> [HNSW Index in RAM] ──> Top 200 candidates
     |                                                        |
     └──(full 1024-d)────────────────────────────> [Re-rank top 200] ──> Top 10 results
```

**Result:** Near-perfect recall quality at a fraction of the RAM cost.

---

## Implementation Example (Python)

```python
import numpy as np

# Assume `model.encode()` returns a 1024-d MRL embedding
full_embedding = model.encode("What is machine learning?")  # shape: (1024,)

# Truncation is just array slicing!
emb_512 = full_embedding[:512]   # 512-d — high fidelity
emb_256 = full_embedding[:256]   # 256-d — good fidelity, 75% less storage
emb_128 = full_embedding[:128]   # 128-d — acceptable fidelity, 87.5% less storage
emb_64  = full_embedding[:64]    # 64-d  — coarse but fast

# IMPORTANT: Re-normalize after truncation for stable cosine similarity
emb_256 = emb_256 / np.linalg.norm(emb_256)
```

---

## Which Models Support MRL?

| Model | MRL Support | Max Dims | Notes |
|---|---|---|---|
| Jina v5 Text Small | Yes | 1024 | Open-weight, 32K context |
| Jina v5 Omni Small | Yes | 1024 | Multimodal (text+image+audio) |
| Jina v3 | Yes | 1024 | Predecessor, 8K context |
| OpenAI text-embedding-3-small | Yes | 1536 | API-only, not open-weight |
| OpenAI text-embedding-3-large | Yes | 3072 | API-only, not open-weight |
| nomic-embed-text-v1.5 | Yes | 768 | Open-weight |
| Sentence Transformers (with MRL loss) | Yes | Varies | Any model can be fine-tuned with MRL |

---

## Key Takeaways

1. **MRL is a training technique, not a post-processing step.** The model learns during training to front-load important information.
2. **Truncation is free at inference.** Just slice the array. No extra computation.
3. **It saves massive amounts of storage and RAM** in vector databases (75% savings going from 1024-d to 256-d).
4. **The two-stage retrieval pattern** (coarse search + precise re-rank) is the gold standard for production MRL deployments.
5. **Re-normalize after truncation** for stable cosine similarity scores.

---

## References

- Kusupati et al., "Matryoshka Representation Learning," NeurIPS 2022 — [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
- Sentence Transformers MRL Documentation — [sbert.net](https://www.sbert.net/examples/training/matryoshka/README.html)
- Muennighoff et al., "MTEB: Massive Text Embedding Benchmark," EACL 2023
