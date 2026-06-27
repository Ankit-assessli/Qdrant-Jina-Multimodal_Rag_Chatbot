import os
import requests
import base64
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

if QDRANT_URL:
    client = QdrantClient(url=QDRANT_URL)
else:
    client = QdrantClient(path="./qdrant_data")

COLLECTION_NAME = "multimodal_space"

def get_jina_embedding(input_data):
    """
    Calls Jina v5 Omni Small API.
    """
    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "jina-embeddings-v5-omni-small",
        "input": [input_data]
    }
    response = requests.post("https://api.jina.ai/v1/embeddings", headers=headers, json=payload)
    if response.status_code != 200:
        raise Exception(f"Jina API Error {response.status_code}: {response.text}")
    return response.json()['data'][0]['embedding']

def search(query_text=None, query_image_path=None, query_audio_path=None, top_k=3):
    """
    Searches Qdrant for the most relevant items using multimodal Jina embeddings.
    """
    emb = None
    if query_image_path:
        ext = query_image_path.lower().split('.')[-1]
        with open(query_image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
            emb = get_jina_embedding({"image": f"data:image/{ext};base64,{encoded}"})
    elif query_audio_path:
        if isinstance(query_audio_path, tuple):
            # Gradio returned (sample_rate, numpy_array) instead of a filepath
            import scipy.io.wavfile
            import tempfile
            import numpy as np
            sr, y = query_audio_path
            temp_path = tempfile.mktemp(suffix=".wav")
            scipy.io.wavfile.write(temp_path, sr, y.astype(np.int16) if y.dtype != np.int16 else y)
            query_audio_path = temp_path

        ext = query_audio_path.lower().split('.')[-1]
        with open(query_audio_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
            emb = get_jina_embedding({"audio": f"data:audio/{ext};base64,{encoded}"})
    elif query_text:
        emb = get_jina_embedding({"text": query_text})
        
    if not emb:
        return []

    # Perform vector search
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=emb,
        limit=top_k
    )
    results = results.points
    
    # Format results
    retrieved = []
    for hit in results:
        payload = hit.payload
        retrieved.append({
            "score": hit.score,
            "type": payload.get("type"),
            "source": payload.get("source"),
            "content": payload.get("content", "")
        })
        
    return retrieved

if __name__ == "__main__":
    # Quick test
    res = search(query_text="Find pictures of dogs")
    for r in res:
        print(f"Score: {r['score']:.4f} | Type: {r['type']} | Source: {r['source']}")
