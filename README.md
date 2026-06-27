# Multimodal RAG Chatbot

![Multimodal RAG](https://img.shields.io/badge/Architecture-Multimodal_RAG-blue)
![Jina AI](https://img.shields.io/badge/Embeddings-Jina_v5_Omni-orange)
![Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-green)
![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-red)

A state-of-the-art **Multimodal Retrieval-Augmented Generation (RAG)** chatbot that allows users to seamlessly search and chat with their unstructured data (text, images, and audio).

Unlike traditional RAG systems that only understand text, this chatbot bridges the semantic gap across modalities. You can upload an audio clip of a dog barking and ask questions about it, or you can simply type `"images of my pet"` and the system will instantly retrieve your relevant pictures and sound clips.

## ✨ Features

- **Cross-Modal Retrieval:** Search for images using text, search for text using audio, or any combination thereof.
- **Dual-Vector Audio Architecture:** Audio files are embedded using both acoustic waves (via Jina) and semantic text captions (via Gemini), guaranteeing flawless discovery regardless of how the user searches.
- **Hallucination Mitigation:** Employs a strict Top-K expansion and a robust raw cosine-similarity thresholding system (`0.35`) to strip out garbage context.
- **LLM Verification:** The frontend strictly parses the Gemini LLM output for `RELEVANT_SOURCES` to ensure the AI never hallucinates context that wasn't retrieved.

## 🛠️ Technology Stack

- **Vector Database:** [Qdrant](https://qdrant.tech/) (Local In-Memory/Disk)
- **Embedding Model:** [Jina AI](https://jina.ai/) (`jina-embeddings-v5-omni-small`)
- **Large Language Model:** [Google Gemini](https://ai.google.dev/) (`gemini-2.5-flash`)
- **Frontend UI:** [Gradio](https://www.gradio.app/)

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YourUsername/YourRepoName.git
   cd YourRepoName
   ```

2. **Install dependencies:**
   Make sure you have Python 3.9+ installed.
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up API Keys:**
   Rename `.env.example` to `.env` (or create a new `.env` file) and add your API keys:
   ```env
   JINA_API_KEY=your_jina_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## 🧠 Usage

### 1. Ingest Data (Fill the Database)
Place any `.txt`, `.jpg`, `.jpeg`, or `.mp3` files inside the `/data/` folder.
Run the ingestion script to vectorize the files and store them in Qdrant:
```bash
python src/ingest.py
```
*Note: The script features built-in rate-limiting logic to respect API quotas.*

### 2. Start the Chatbot
Launch the Gradio server:
```bash
python src/app.py
```
Open the provided local URL (usually `http://127.0.0.1:7860`) in your web browser.

### 3. Interact
- **Text Queries:** Type `"famous places in the world"` to retrieve photos of the Eiffel Tower or Taj Mahal.
- **Image Queries:** Upload an image of a crowd to find similar text documents or audio files.
- **Audio Queries:** Upload a `.mp3` file to retrieve matching semantic context.

## 📄 Documentation

For a deep-dive into the mathematical and architectural decisions behind this project (including Top-K expansion, GELATO architecture, and MRL properties), please compile and read the included academic LaTeX reports:
- `project_documentation.tex` (Beginner Friendly Guide)
- `report.tex` (Advanced Academic Technical Report)
