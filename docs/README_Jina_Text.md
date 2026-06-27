# Jina Embeddings v5 Text Small

## What Is It?

**Jina Embeddings v5 Text Small** is an open-weight text embedding model built by [Jina AI](https://jina.ai). It converts text (words, sentences, paragraphs, entire documents) into dense numerical vectors (arrays of floats) that capture the semantic meaning of the text.

Two texts with similar meanings will have vectors that are close together in vector space (high cosine similarity). Two texts with unrelated meanings will have vectors that are far apart.

**Model ID on Hugging Face:** `jinaai/jina-embeddings-v5-text-small`

---

## Quick Specs

| Property | Value |
|---|---|
| **Release Date** | February 2026 |
| **Parameters** | ~677 million |
| **Output Dimensions** | 1024 (with MRL truncation down to 32) |
| **Max Context Window** | 32,768 tokens (~32K) |
| **Language Support** | 100+ languages (multilingual) |
| **Licence** | Apache-2.0 (fully open-weight) |
| **MTEB English v2 Score** | 71.7 (state-of-the-art for its size class) |
| **Training Technique** | Model distillation + Matryoshka Representation Learning |

---

## Architecture In Depth

### 1. Backbone: Distilled Transformer Encoder

The model is a **transformer encoder** (like BERT, but modernised). Here's how it works at a high level:

```
Input Text
    |
    v
[Tokeniser] ──> Token IDs (up to 32,768 tokens)
    |
    v
[Token Embeddings + Positional Encoding]
    |
    v
[Transformer Encoder Layers]  ← Stack of self-attention + feed-forward blocks
    |
    v
[Sequence of Hidden States]  ← One hidden vector per token
    |
    v
[Mean Pooling]  ← Average all non-padding token vectors
    |
    v
[L2 Normalisation]  ← Scale to unit length
    |
    v
[1024-dimensional embedding vector]  ← The final output
```

**Key architectural decisions:**

- **Distillation-based training:** Unlike Jina v3 (which used XLM-RoBERTa + LoRA adapters), v5 uses a novel **model distillation** approach. A larger, more powerful teacher model's knowledge is compressed into this smaller student model. This produces better quality-per-parameter than traditional fine-tuning.

- **No LoRA adapters:** Previous versions (v3) used LoRA (Low-Rank Adaptation) adapters for different tasks (retrieval, classification, clustering). v5 eliminates this complexity — one model, one set of weights, multiple tasks.

### 2. Tokeniser

The model uses a **SentencePiece** tokeniser with a multilingual vocabulary. Key details:

- **Vocabulary size:** ~250,000 tokens
- **Subword tokenisation:** Breaks words into subword units. For example, "unhappiness" might become `["un", "happi", "ness"]`.
- **Multilingual:** Handles 100+ languages because the vocabulary includes subword units from many language families.

### 3. Positional Encoding: ALiBi (Attention with Linear Biases)

Traditional transformers use **absolute positional embeddings** — a fixed vector added to each token position (position 1 gets embedding A, position 2 gets embedding B, etc.). The problem: if the model was trained with max 512 positions, it has no idea what to do at position 513.

ALiBi takes a completely different approach:

- **No positional embeddings at all.** Instead, it adds a linear bias to the attention scores.
- The bias penalises attention between tokens that are far apart: `bias = -slope × |position_i - position_j|`
- Different attention heads use different slope values, creating a mix of "local" heads (steep slope, focus nearby) and "global" heads (gentle slope, see farther).
- **Key benefit:** Because it's just a linear bias, it generalises to sequence lengths far beyond those seen during training. This is how the model handles 32K tokens even though it wasn't trained on 32K-token sequences from scratch.

### 4. Attention Pattern: Hybrid Sliding-Window + Global

Processing 32K tokens with full self-attention is computationally expensive (O(n²) complexity). The model uses a hybrid approach:

- **Lower layers:** Use **sliding-window attention** — each token only attends to tokens within a local window (e.g., 1024 tokens around it). This is O(n × w) where w is the window size. It efficiently captures local syntax and phrase-level patterns.

- **Upper layers:** Use **full global attention** — every token can attend to every other token. This captures long-range dependencies (e.g., a pronoun referring to an entity mentioned 5000 tokens ago).

```
Layer 1-6:  [Sliding Window Attention]  ← cheap, captures local patterns
Layer 7-12: [Global Attention]          ← expensive but necessary for long-range
```

This hybrid design balances computational cost with representational power.

### 5. Mean Pooling

After the transformer layers produce a hidden state for each token, the model needs to collapse them into a single vector. It uses **mean pooling**:

```python
# Pseudo-code
sentence_embedding = sum(token_hidden_states[non_padding_tokens]) / num_non_padding_tokens
```

Why mean pooling over alternatives?
- **CLS token pooling** (using just the first token's representation) wastes information from all other tokens.
- **Max pooling** is dominated by outlier activations.
- **Mean pooling** gives every token equal weight, producing a balanced representation. It's been shown empirically to outperform CLS pooling for sentence-level tasks.

### 6. L2 Normalisation

The final step normalises the vector to unit length:

```python
embedding = embedding / np.linalg.norm(embedding)
```

After normalisation:
- The vector lies on the surface of a unit hypersphere.
- **Cosine similarity becomes equivalent to dot product** (faster computation).
- All vectors have the same magnitude, so similarity is purely about direction (angle), not scale.

---

## The 32K Token Context Window — Why It Matters

### How Long Is 32K Tokens?

Approximately:
- ~25,000 English words
- ~50 pages of a book
- ~100 typical web pages
- An entire research paper (including references)

### The Chunking Problem (That 32K Solves)

With older models limited to 512 tokens, you had to **chunk** long documents:

```
Original Document (10,000 tokens)
    |
    ├── Chunk 1: tokens 1–512
    ├── Chunk 2: tokens 257–768     ← overlapping to avoid losing context at boundaries
    ├── Chunk 3: tokens 513–1024
    └── ... (20 chunks total)
```

**Problems with chunking:**
1. **Broken co-references:** "The CEO announced..." (chunk 1) and "She also said..." (chunk 2) — the model doesn't know "She" = "The CEO".
2. **Lost document-level themes:** No single chunk captures what the whole document is about.
3. **Retrieval noise:** Your query might match a chunk that's taken out of context.
4. **Complex engineering:** You need overlap heuristics, chunk-size tuning, and metadata management.

With 32K tokens, you can embed **the entire document as a single vector** in most cases. No chunking, no lost context, no broken references.

### When You Still Need Chunking

For very long documents (books, legal case files > 50 pages), you'll still chunk. But with 32K, your chunks can be much larger and more semantically coherent (e.g., one chapter = one chunk instead of one paragraph = one chunk).

---

## Open-Weight Distribution

### What "Open-Weight" Means

| Term | What You Get | Can You See Weights? | Can You Run Locally? | Can You Fine-Tune? |
|---|---|---|---|---|
| **Proprietary API** (OpenAI) | API access only | No | No | No |
| **Open-Weight** (Jina v5) | Full model weights | Yes | Yes | Yes |
| **Open-Source** | Weights + training code + data | Depends | Yes | Yes |

Jina v5 Text Small is **open-weight under Apache-2.0**, which means:

1. **Download the weights** from Hugging Face and run locally — no internet needed.
2. **No API keys required** — you're not locked into Jina's API service.
3. **Fine-tune** on your domain-specific data using standard libraries.
4. **Deploy anywhere** — on-premises, air-gapped environments, any cloud.
5. **Commercial use** — Apache-2.0 permits commercial use without restrictions.

### How to Load the Model

```python
from sentence_transformers import SentenceTransformer

# Downloads ~2.7 GB on first run, then cached locally
model = SentenceTransformer("jinaai/jina-embeddings-v5-text-small", trust_remote_code=True)

# Encode text
embeddings = model.encode(["What is deep learning?", "How does a neural network work?"])
print(embeddings.shape)  # (2, 1024)
```

Or using the Jina Embedding API (if you prefer hosted):

```python
import requests

response = requests.post(
    "https://api.jina.ai/v1/embeddings",
    headers={"Authorization": "Bearer YOUR_JINA_API_KEY"},
    json={
        "model": "jina-embeddings-v5-text-small",
        "input": ["What is deep learning?"]
    }
)
embedding = response.json()["data"][0]["embedding"]  # 1024-d list
```

---

## MRL in Jina v5 Text Small

Jina v5 Text Small is trained with the **Matryoshka Representation Learning** loss (see [README_Matryoshka.md](./README_Matryoshka.md) for full details).

This means you can truncate the 1024-d output to any smaller dimension without retraining:

```python
# Full precision
full_emb = model.encode("query text")  # shape: (1024,)

# Truncated for storage savings
emb_256 = full_emb[:256]  # 75% storage reduction
emb_256 = emb_256 / np.linalg.norm(emb_256)  # re-normalize!
```

### Quality vs. Storage Trade-off

| Dimensions | MTEB nDCG@10 | Storage/Vector | Relative Quality |
|---|---|---|---|
| 1024 | 0.717 | 4,096 B | 100% (baseline) |
| 512 | ~0.710 | 2,048 B | ~99% |
| 256 | ~0.700 | 1,024 B | ~97.6% |
| 128 | ~0.670 | 512 B | ~93.4% |
| 64 | ~0.620 | 256 B | ~86.5% |

**Practical guidance:**
- **256-d** is the sweet spot for most production deployments (97.6% quality, 75% storage savings).
- **128-d** is good for high-volume, latency-critical applications where slight quality loss is acceptable.
- **64-d** is useful for coarse pre-filtering in a multi-stage pipeline.

---

## Task-Specific Behaviour

Unlike Jina v3 (which required explicit LoRA adapters per task), v5 uses **task-specific prefixes** in the input text to guide the model:

```python
# For retrieval/search (asymmetric: short query → long document)
query_emb = model.encode("search_query: What causes rain?")
doc_emb   = model.encode("search_document: Rain is caused by the condensation of water vapour...")

# For classification
class_emb = model.encode("classification: This movie is absolutely terrible")

# For clustering
cluster_emb = model.encode("clustering: Advances in quantum computing hardware")

# For symmetric similarity (comparing two texts of similar length)
sim_emb = model.encode("text_matching: The cat sat on the mat")
```

The model adjusts its internal representation based on the prefix to optimise for that specific task type.

---

## Version Comparison

| Feature | v2 (2023) | v3 (2024) | v5 Text Small (2026) |
|---|---|---|---|
| **Architecture** | BERT / JinaBERT | XLM-RoBERTa + LoRA | Distillation-based |
| **Max Context** | 8,192 | 8,192 | **32,768** |
| **MRL Support** | No | Yes | Yes |
| **Task Adapters** | No | LoRA adapters (separate) | Task prefixes (built-in) |
| **Parameters** | ~110M | ~570M | **~677M** |
| **MTEB Score** | ~55 | ~65 | **~71.7** |
| **Licence** | Apache-2.0 | Apache-2.0 | Apache-2.0 |

---

## When to Use Jina v5 Text Small

**Use it when:**
- You need to embed **text only** (no images or audio).
- You need **long-context** support (documents > 512 tokens).
- You want an **open-weight** model you can run locally.
- You need **multilingual** support.
- You want **flexible dimensions** via MRL for cost optimisation.

**Don't use it when:**
- You need to embed images, audio, or video → use **Jina v5 Omni Small** instead.
- You need the absolute highest quality regardless of cost → consider larger models (v5-text-large or proprietary APIs).
- Your texts are always < 100 tokens and latency is critical → consider the **nano** variant (~239M params).

---

## References

- Jina AI, "Jina Embeddings v5-Text" — [jina.ai](https://jina.ai/embeddings/)
- Hugging Face Model Card — [jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small)
- Jina AI, "Jina Embeddings v3," arXiv:2409.10173, 2024
- Press et al., "ALiBi: Train Short, Test Long," ICLR 2022
- Kusupati et al., "Matryoshka Representation Learning," NeurIPS 2022
