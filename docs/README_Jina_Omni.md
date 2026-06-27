# Jina Embeddings v5 Omni Small

## What Is It?

**Jina Embeddings v5 Omni Small** is a **multimodal embedding model** that maps text, images, audio, and video into a **single shared vector space**. This means you can encode a text query and an image into the same 1024-dimensional space, then directly compare them with cosine similarity.

It's the multimodal extension of [Jina v5 Text Small](./README_Jina_Text.md). "Omni" means "all" — one model handles all modalities.

**Model ID on Hugging Face:** `jinaai/jina-embeddings-v5-omni-small`

---

## Quick Specs

| Property | Value |
|---|---|
| **Release Date** | May 2026 |
| **Parameters** | ~1.6–1.74 billion |
| **Output Dimensions** | 1024 (with MRL truncation support) |
| **Max Text Context** | 32,768 tokens |
| **Supported Modalities** | Text, Images, Audio, Video |
| **Architecture** | GELATO (frozen-tower composition) |
| **Text Compatibility** | Byte-for-byte identical to Jina v5 Text Small |
| **Licence** | Apache-2.0 (open-weight) |

---

## The Core Problem: Modality Silos

Traditional systems use separate models for each modality:

```
Text  ──> [Text Encoder]  ──> 1024-d vector (Space A)
Image ──> [Image Encoder] ──> 768-d vector  (Space B)
Audio ──> [Audio Encoder] ──> 512-d vector  (Space C)
```

**The problem:** These vectors live in completely different mathematical spaces. You can compare two text vectors or two image vectors, but you **cannot** meaningfully compare a text vector with an image vector. They have different dimensions, different scales, and different semantic structures.

To search for images using text, you'd need a separate cross-modal model, a separate index, and custom retrieval logic for every pair of modalities (text→image, text→audio, image→audio, etc.).

**Jina v5 Omni solves this by projecting everything into one space:**

```
Text  ──> [Jina v5 Omni] ──> 1024-d vector ─┐
Image ──> [Jina v5 Omni] ──> 1024-d vector ──┼── All in the SAME space!
Audio ──> [Jina v5 Omni] ──> 1024-d vector ─┘

cosine_similarity(text_vec, image_vec)  ← This works now!
```

---

## The GELATO Architecture

GELATO stands for **Geometry-preserving Embeddings via Locked Aligned Towers**. It's the key innovation that makes Jina v5 Omni possible.

### The Central Idea

Instead of training a massive multimodal model from scratch, GELATO:
1. **Takes an existing, high-quality text encoder** (Jina v5 Text Small) and **freezes it** — its weights never change.
2. **Adds modality-specific encoders** (for images, audio, video) and **also freezes them**.
3. **Only trains tiny projection layers** (~0.35% of total parameters) that bridge each modality encoder's output into the text encoder's hidden space.

```
                    FROZEN                          TRAINABLE            FROZEN
                 (Pre-trained)                     (~0.35%)          (Pre-trained)

Image  ──> [Qwen3.5 Vision Encoder] ──> [Visual Projector]  ──┐
                                                                ├──> [Jina v5 Text Backbone] ──> 1024-d
Audio  ──> [Qwen2.5-Omni Audio Enc] ──> [Audio Projector]  ──┤      (frozen, shared)
                                                                │
Text   ──────────────────── [Tokeniser] ──────────────────────┘
```

### Why Freeze the Towers?

1. **Preserves text embedding quality.** If you fine-tune the text backbone while adding image/audio capabilities, text quality degrades (catastrophic forgetting). By freezing it, text embeddings remain **byte-for-byte identical** to Jina v5 Text Small.

2. **Preserves existing indices.** If you already have a Qdrant collection indexed with Jina v5 Text embeddings, you can add Omni without re-embedding all your text data. The text vectors from Omni are exactly the same.

3. **Efficient training.** Only 0.35% of parameters are trainable. This means:
   - Training requires far less GPU memory.
   - Training converges much faster.
   - Risk of overfitting is lower.

### Component Breakdown

#### Text Path (Unchanged)
```
Text ──> [SentencePiece Tokeniser] ──> [Token Embeddings] ──> [Transformer Layers] ──> [Mean Pool] ──> [L2 Norm] ──> 1024-d
```
Identical to Jina v5 Text Small. Same tokeniser, same weights, same output.

#### Vision Path

```
Image ──> [Qwen3.5 Vision Encoder (ViT)] ──> Patch Tokens
    |
    v
[Visual Projector]
    ├── LayerNorm
    ├── 2×2 Spatial Merge (space-to-depth)    ← reduces token count by 4×
    ├── FC Layer 1 (fc_vision_1)
    ├── GELU Activation
    └── FC Layer 2 (fc_vision_2)              ← outputs match text backbone dimension
    |
    v
[Feed into frozen Jina v5 Text Backbone] ──> [Mean Pool] ──> [L2 Norm] ──> 1024-d
```

**How it works step by step:**

1. The image is divided into **patches** (small square regions, typically 14×14 pixels each).
2. The **Qwen3.5 Vision Encoder** (a Vision Transformer / ViT) processes these patches and outputs one token per patch.
3. The **spatial merge** operation groups 2×2 adjacent patch tokens and merges them into one, reducing the sequence length by 4×. This keeps the token count manageable for the text backbone.
4. Two **fully connected layers** with GELU activation project the merged tokens into the same dimensionality as the text backbone's hidden states.
5. These projected tokens are fed into the **frozen text transformer** as if they were text tokens.
6. Mean pooling and L2 normalisation produce the final 1024-d vector.

**Why Qwen3.5 Vision (and not SigLIP2 or raw ViT)?**
Qwen3.5 is a vision-language model, so its visual features are already partially aligned with language semantics. This makes the projection task easier — the bridge layers don't have to learn as drastic a mapping.

#### Audio Path

```
Audio Waveform ──> [Mel Spectrogram] ──> [Qwen2.5-Omni Audio Encoder]
    |
    v
1280-d audio features
    |
    v
[fc_audio]  ← Linear projection: 1280 → 1024 (randomly initialised, trainable)
    |
    v
[Feed into frozen Jina v5 Text Backbone] ──> [Mean Pool] ──> [L2 Norm] ──> 1024-d
```

**How it works:**

1. The raw audio waveform is converted to a **mel spectrogram** (a time-frequency representation).
2. The **Qwen2.5-Omni Audio Encoder** processes the spectrogram and outputs 1280-dimensional features.
3. A single **fully connected layer** (`fc_audio`) projects from 1280-d to 1024-d (matching the text backbone's input dimension).
4. These projected tokens flow through the frozen text backbone, are mean-pooled, and normalised.

**Why Qwen2.5-Omni Audio (and not Whisper)?**
Same reason as vision: Qwen2.5-Omni is a multimodal language model, so its audio features already carry language-aligned semantics.

---

## The Unified Vector Space — What It Means

After encoding, every piece of content — regardless of its original modality — is a 1024-dimensional unit vector. Semantically similar content clusters together:

```
Vector Space (simplified to 2D for illustration):

        "a dog barking"  (text)
              ●
             / 
            /   ● [photo of a dog]
           /
          ● [audio clip of barking]
         
         
                                    ● "quantum physics equations" (text)
                                   /
                                  ● [photo of a physics textbook]
```

The text "a dog barking", a photo of a dog, and an audio clip of barking are all **close together** because they are semantically related. They're far from physics-related content.

---

## Cross-Modal Retrieval: What You Can Do

### Text → Image
```
Query: "sunset over a mountain lake"  ──encode──> 1024-d vector
                                                      |
                                           cosine search against
                                           image embeddings in DB
                                                      |
                                                      v
                                          [Photo of mountain sunset]
```
No tags, no metadata, no captions needed. The model *understands* that the text describes what the image shows.

### Audio → Text
```
Query: [30-second audio clip of someone asking a question]  ──encode──> 1024-d vector
                                                                            |
                                                                 cosine search against
                                                                 text FAQ embeddings
                                                                            |
                                                                            v
                                                              [Relevant FAQ answer text]
```
The audio is matched to relevant text documents without transcription.

### Image → Audio
```
Query: [Photo of a guitar]  ──encode──> 1024-d vector
                                            |
                                 cosine search against
                                 audio embeddings
                                            |
                                            v
                             [Audio clip of guitar music]
```

### Composite Queries (Vector Arithmetic)
Because all modalities share the same space, you can combine them:

```python
# "Find images that look like this photo but are related to this text"
combined_query = 0.7 * image_embedding + 0.3 * text_embedding
combined_query = combined_query / np.linalg.norm(combined_query)  # re-normalize
# Search with combined_query
```

---

## MRL Support

Like Jina v5 Text Small, the Omni model supports **Matryoshka truncation**:

```python
full_emb = model.encode(image)        # 1024-d
small_emb = full_emb[:256]            # 256-d — still valid, still cross-modal
small_emb = small_emb / np.linalg.norm(small_emb)
```

The MRL property is preserved **across modalities**. A truncated 256-d text vector can be meaningfully compared with a truncated 256-d image vector.

---

## Task-Specific Variants

The model supports different tasks via input configuration:

| Task | Use Case | Example |
|---|---|---|
| **Retrieval** | RAG, semantic search | "Find documents relevant to this query" |
| **Classification** | Zero-shot / few-shot labelling | "Is this image a cat or a dog?" |
| **Clustering** | Topic discovery, deduplication | "Group these audio clips by topic" |
| **Text-Matching** | Symmetric similarity scoring | "How similar are these two texts?" |

---

## Compatibility with Jina v5 Text

This is a critical practical detail:

> **Jina v5 Omni produces bit-identical embeddings for text inputs as Jina v5 Text Small.**

This means:
- If you already have a Qdrant collection with text embeddings from Jina v5 Text Small, you **do not need to re-index**.
- You can start adding image and audio embeddings to the same collection immediately.
- Text-to-text search quality is unchanged.

---

## Nano Variant

For resource-constrained environments, there's also **Jina v5 Omni Nano**:

| Property | Omni Small | Omni Nano |
|---|---|---|
| Parameters | ~1.6B | ~1.04B |
| Embedding Dim | 1024 | 768 |
| Quality | Higher | Slightly lower |
| Speed | Baseline | Faster |
| Memory | ~6.4 GB | ~4.2 GB |

---

## Usage Example

```python
from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np

# Load the model
model = SentenceTransformer("jinaai/jina-embeddings-v5-omni-small", trust_remote_code=True)

# Encode text
text_emb = model.encode("a golden retriever playing in the park")

# Encode an image
image = Image.open("dog_in_park.jpg")
image_emb = model.encode(image)

# Encode audio (provide file path)
audio_emb = model.encode("dog_barking.wav")

# Compare across modalities
from numpy.linalg import norm

similarity = np.dot(text_emb, image_emb) / (norm(text_emb) * norm(image_emb))
print(f"Text-Image similarity: {similarity:.4f}")  # High if semantically related
```

---

## When to Use Jina v5 Omni Small

**Use it when:**
- You need to **embed multiple modalities** (text + images, text + audio, etc.).
- You want **cross-modal search** (query with text, retrieve images/audio).
- You already use Jina v5 Text and want to **add multimodal** without re-indexing text.
- You need an **open-weight** multimodal encoder.
- You want **MRL truncation** across all modalities.

**Don't use it when:**
- You only work with **text** → use Jina v5 Text Small instead (smaller, faster).
- You need **text-to-image generation** → this is an encoder, not a generator.
- You need **speech-to-text transcription** → this produces embeddings, not transcripts.

---

## How It Fits in Our Project

In our Multimodal RAG pipeline:

```
[PDF / Image / Audio]  ──> [Jina v5 Omni Small]  ──> 1024-d embedding
                                                            |
                                                            v
                                                  [Qdrant: 'multimodal_space']
                                                    (Cosine similarity, 1024-d)
                                                            |
                                                            v
[User Query (any modality)]  ──> [Jina v5 Omni Small]  ──> cosine search ──> top-k results
                                                                                   |
                                                                                   v
                                                                           [LLM generates answer
                                                                            using retrieved context]
```

The `multimodal_space` collection we created with `qdrant_setup.py` (1024-d, Cosine) is specifically configured to accept embeddings from this model.

---

## References

- Jina AI, "GELATO: Geometry-preserving Embeddings via Locked Aligned Towers" — [arXiv](https://arxiv.org/abs/2505.xxxxx)
- Hugging Face Model Card — [jinaai/jina-embeddings-v5-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small)
- Girdhar et al., "ImageBind: One Embedding Space To Bind Them All," CVPR 2023
- Radford et al., "CLIP: Learning Transferable Visual Models From Natural Language Supervision," ICML 2021
- Kusupati et al., "Matryoshka Representation Learning," NeurIPS 2022
