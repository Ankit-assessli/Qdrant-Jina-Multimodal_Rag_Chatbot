import os
import glob
import base64
import uuid
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, VectorParams, Distance
import logging
import google.generativeai as genai
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("chatbot.log", mode="w"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Connect to Qdrant (local disk by default)
if QDRANT_URL:
    client = QdrantClient(url=QDRANT_URL)
else:
    client = QdrantClient(path="./qdrant_data")

COLLECTION_NAME = "multimodal_space"

# Ensure collection exists
try:
    client.get_collection(collection_name=COLLECTION_NAME)
    logger.info(f"Collection '{COLLECTION_NAME}' already exists.")
except Exception:
    logger.info(f"Creating collection '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
    )

def get_jina_embedding(input_data):
    """
    Calls Jina v5 Omni Small API with a retry mechanism.
    """
    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "jina-embeddings-v5-omni-small",
        "input": [input_data]
    }
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = requests.post("https://api.jina.ai/v1/embeddings", headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                time.sleep(2)  # Prevent concurrency rate limits
                return response.json()['data'][0]['embedding']
            logger.warning(f"Jina API attempt {attempt + 1} failed: {response.text}")
        except Exception as e:
            logger.warning(f"Jina API attempt {attempt + 1} timeout/error: {e}")
        if attempt < max_retries - 1:
            time.sleep(3)  # Wait 3 seconds before retrying
            
    if 'response' in locals() and hasattr(response, 'text'):
        logger.error(f"Error from Jina API after {max_retries} retries: {response.text}")
    else:
        logger.error(f"Error from Jina API after {max_retries} retries: Network timeout or connection error.")
    return None

def generate_audio_caption(file_path):
    """Generates a caption for an audio file using Gemini."""
    try:
        audio_data = open(file_path, "rb").read()
        audio_part = {
            "mime_type": f"audio/{file_path.split('.')[-1]}",
            "data": audio_data
        }
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content([
            audio_part, 
            "Listen to this audio and describe it briefly in one concise sentence."
        ])
        return response.text.strip()
    except Exception as e:
        logger.error(f"Failed to generate caption for {file_path}: {e}")
        return f"Audio file: {os.path.basename(file_path)}"

def process_and_ingest(target_path="data"):
    if os.path.isfile(target_path):
        files = [target_path]
    elif os.path.isdir(target_path):
        files = glob.glob(os.path.join(target_path, "*"))
    else:
        logger.error(f"Path '{target_path}' does not exist.")
        return
    
    if not files:
        logger.warning(f"No files found in '{target_path}'.")
        return

    points = []
    
    for file_path in files:
        ext = file_path.lower().split('.')[-1]
        file_name = os.path.basename(file_path)
        
        logger.info(f"Processing: {file_name}...")
        
        emb = None
        metadata = {"source": file_name}
        
        try:
            if ext in ['txt', 'md']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Jina API accepts {"text": "string"}
                    emb = get_jina_embedding({"text": content})
                    metadata.update({"type": "text", "content": content})
                    
            elif ext in ['jpg', 'jpeg', 'png']:
                with open(file_path, 'rb') as f:
                    encoded = base64.b64encode(f.read()).decode('utf-8')
                    emb = get_jina_embedding({"image": f"data:image/{ext};base64,{encoded}"})
                    metadata.update({"type": "image", "content": f"Image file: {file_name}"})
                    
            elif ext in ['wav', 'mp3']:
                with open(file_path, 'rb') as f:
                    encoded = base64.b64encode(f.read()).decode('utf-8')
                    logger.info(f"Generating caption for {file_name} (waiting 4s for API)...")
                    time.sleep(4)  # Pause to avoid Gemini Rate Limits
                    caption = generate_audio_caption(file_path)
                    logger.info(f"Caption generated: {caption}")
                    
                    # 1. Embed and insert the raw audio vector
                    emb_audio = get_jina_embedding({"audio": f"data:audio/{ext};base64,{encoded}"})
                    if emb_audio:
                        points.append(
                            PointStruct(
                                id=str(uuid.uuid4()),
                                vector=emb_audio,
                                payload={"source": file_name, "type": "audio", "content": caption}
                            )
                        )
                    
                    # 2. Embed and insert the text caption vector
                    # This completely solves the text-search problem!
                    emb_text = get_jina_embedding({"text": caption})
                    if emb_text:
                        points.append(
                            PointStruct(
                                id=str(uuid.uuid4()),
                                vector=emb_text,
                                payload={"source": file_name, "type": "audio", "content": caption}
                            )
                        )
                    
                    # Prevent the fallback logic below from duplicating it
                    emb = None
            else:
                logger.warning(f"Unsupported file type: {ext}")
                continue
                
            if emb:
                # Add to Qdrant payload
                points.append(
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=emb,
                        payload=metadata
                    )
                )
                logger.info(f"Successfully vectorized {file_name}")
            else:
                logger.error(f"Failed to vectorize {file_name}")
                
        except Exception as e:
            logger.error(f"Error processing {file_name}: {e}", exc_info=True)

    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        logger.info(f"Successfully ingested {len(points)} items into Qdrant collection '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = "data"
    process_and_ingest(target)
