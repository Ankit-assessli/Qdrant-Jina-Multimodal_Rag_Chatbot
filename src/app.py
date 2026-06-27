import os
import gradio as gr
import google.generativeai as genai
from dotenv import load_dotenv
from retrieval import search
import logging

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
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
    genai.configure(api_key=GEMINI_API_KEY)
    llm = genai.GenerativeModel("gemini-2.5-flash")
else:
    llm = None

def chatbot_response(user_text, user_image, user_audio):
    # Rename variables internally
    query_text = user_text
    query_image = user_image
    query_audio = user_audio

    if not llm:
        logger.error("GEMINI_API_KEY is missing or invalid.")
        return "Error: GEMINI_API_KEY is missing or invalid. Please check your .env file.", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
    
    # Safe check for inputs to avoid numpy truth value errors
    has_text = bool(query_text)
    has_image = query_image is not None
    has_audio = query_audio is not None
    if not (has_text or has_image or has_audio):
        logger.warning("Empty query received.")
        return "Please provide text, an image, or audio to search.", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

    logger.info(f"Query received - Text: '{query_text}', Image: {has_image}, Audio: {has_audio}")

    if query_text == "DEBUG":
        try:
            res = search("sound of waves", top_k=50)
            dump = "RAW SCORES: " + ", ".join([f"{r['source']} ({r['score']:.4f})" for r in res])
            return dump, [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
        except Exception as e:
            return f"DEBUG ERROR: {e}", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

    # 1. Retrieve Context from Qdrant via Jina Omni
    try:
        logger.info("Searching Qdrant database...")
        results = search(query_text=query_text, query_image_path=query_image, query_audio_path=query_audio, top_k=10)
        logger.info(f"Found {len(results)} matching vectors before deduplication.")
    except Exception as e:
        logger.error(f"Retrieval Error: {e}", exc_info=True)
        return f"Retrieval Error: {e}", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
        
    logger.info("QDRANT RAW SCORES: " + ", ".join([f"{r.get('source')} ({r.get('score'):.2f})" for r in results]))
    
    if not results:
        return "No relevant context found in the database. Have you run ingest.py yet?", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
    
    # Deduplicate results (in case ingest.py was run multiple times)
    unique_results = []
    seen = set()
    for res in results:
        # Filter out extremely low-scoring garbage matches (like 0.18) to prevent LLM hallucinations
        if res['score'] < 0.35:
            continue
            
        if res['source'] not in seen:
            seen.add(res['source'])
            unique_results.append(res)
    results = unique_results
    type_counts = {}
    for r in results:
        t = r.get('type', 'unknown')
        type_counts[t] = type_counts.get(t, 0) + 1
    count_str = ", ".join([f"{c} {t}s" for t, c in type_counts.items()])
    logger.info(f"Filtered to {len(results)} unique results. Breakdown: {count_str}")

    # 2. Format Retrieved Context
    context_str = "--- Retrieved Context from Database ---\n"
    for idx, res in enumerate(results):
        context_str += f"[{idx+1}] File: {res['source']} (Type: {res['type']})\n"
        if res['type'] == 'text':
            context_str += f"Content: {res['content']}\n"
        else:
            context_str += f"Description: {res['content']}\n"
        context_str += "\n"
        
    # 3. Construct prompt for Gemini
    prompt = (
        "You are an intelligent multimodal assistant answering queries based on a provided database of files.\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. DO NOT state that you cannot provide, play, or show audio or images. The system UI will automatically render and play any files you select. Your ONLY job is to identify which files match the query.\n"
        "2. Deeply analyze visual content. Prioritize visual evidence. For audio context items, trust their descriptions/filenames as valid evidence for sound queries.\n"
        "3. ONLY use context items that are ACTUALLY RELEVANT to the user's query. If a file is irrelevant, completely IGNORE it.\n"
        "4. At the very end of your response, you MUST output a line exactly like this listing ONLY the filenames of the sources that were actually relevant and useful:\n"
        "RELEVANT_SOURCES: file1.jpg, file2.txt, file3.mp3\n\n"
        f"{context_str}\n"
        f"User Query: {user_text if user_text else 'Analyze the provided media'}"
    )
    
    # 4. Generate Response
    try:
        import PIL.Image
        
        contents = [prompt]
        
        # Add user query audio if present
        if query_audio is not None and os.path.exists(query_audio):
            try:
                with open(query_audio, "rb") as f:
                    audio_data = f.read()
                audio_part = {
                    "mime_type": f"audio/{query_audio.split('.')[-1]}",
                    "data": audio_data
                }
                contents.append("User uploaded the following audio clip as their query:")
                contents.append(audio_part)
            except Exception as e:
                logger.error(f"Failed to read audio for Gemini: {e}")
                contents.append("User provided an audio clip as input (could not be uploaded).")

        # Add user query image if present
        if query_image and os.path.exists(query_image):
            try:
                contents.append("User Query Image:")
                contents.append(PIL.Image.open(query_image))
            except Exception as e:
                pass
                
        # Add retrieved images to Gemini context
        for res in results:
            if res['type'] == 'image':
                img_path = os.path.join("data", res['source'])
                if os.path.exists(img_path):
                    try:
                        contents.append(f"Retrieved Image ({res['source']}):")
                        contents.append(PIL.Image.open(img_path))
                    except Exception as e:
                        pass
        
        logger.info("Generating content with Gemini...")
        response = llm.generate_content(contents)
        response_text = response.text
        logger.info(f"Gemini response generated successfully. Raw Text: {response_text}")
        
        # Parse RELEVANT_SOURCES to filter out irrelevant vector matches
        relevant_files = []
        if "RELEVANT_SOURCES:" in response_text.upper():
            # Use upper() for finding the split point, but we need the original text for filenames.
            # A simple way is to find the index:
            idx = response_text.upper().find("RELEVANT_SOURCES:")
            sources_str = response_text[idx + len("RELEVANT_SOURCES:"):].strip()
            response_text = response_text[:idx].strip()
            relevant_files = [s.strip() for s in sources_str.split(',')]
        
        final_answer = f"**LLM Answer:**\n{response_text}\n\n---\n**Verified Sources:**\n"
        
        filtered_image_paths = []
        filtered_audio_paths = []
        found_any = False
        
        for res in results:
            # Check if LLM deemed it relevant, or if parsing failed, fallback to a strict score threshold
            is_relevant = False
            if relevant_files:
                is_relevant = any(res['source'].lower() in f.lower() for f in relevant_files)
            else:
                is_relevant = res['score'] >= 0.60  # Strict fallback threshold
                
            if is_relevant:
                found_any = True
                final_answer += f"- {res['source']} (score: {res['score']:.2f})\n"
                
                if res['type'] == 'image':
                    img_path = os.path.join("data", res['source'])
                    if os.path.exists(img_path):
                        filtered_image_paths.append(img_path)
                elif res['type'] == 'audio':
                    aud_path = os.path.join("data", res['source'])
                    if os.path.exists(aud_path):
                        filtered_audio_paths.append(aud_path)
                        
        if not found_any:
            final_answer += "None of the retrieved files were relevant to your query."

        # Setup audio updates (up to 3 audios)
        audio_updates = []
        for i in range(3):
            if i < len(filtered_audio_paths):
                audio_updates.append(gr.update(value=filtered_audio_paths[i], visible=True))
            else:
                audio_updates.append(gr.update(value=None, visible=False))

        return final_answer, filtered_image_paths, audio_updates[0], audio_updates[1], audio_updates[2]
    except Exception as e:
        logger.error(f"App Crash Error: {e}", exc_info=True)
        return f"App Crash Error: {e}", [], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
# Build Gradio UI
with gr.Blocks(title="Multimodal RAG Chatbot") as demo:
    gr.Markdown("# 🤖 Multimodal RAG Chatbot (Jina v5 Omni + Qdrant + Gemini)")
    gr.Markdown("Ask a question, upload an image, or record audio to search your database!")
    
    with gr.Row():
        with gr.Column(scale=1):
            txt_input = gr.Textbox(label="Text Query", placeholder="e.g. Find pictures of my pets...")
            img_input = gr.Image(label="Image Query", type="filepath")
            aud_input = gr.File(label="Audio Query (Upload mp3/wav)", file_types=["audio"])
            submit_btn = gr.Button("Search & Generate", variant="primary")
            
        with gr.Column(scale=2):
            output_box = gr.Markdown(label="Response")
            gallery = gr.Gallery(label="Retrieved Images")
            audio_1 = gr.Audio(label="Retrieved Audio 1", visible=False)
            audio_2 = gr.Audio(label="Retrieved Audio 2", visible=False)
            audio_3 = gr.Audio(label="Retrieved Audio 3", visible=False)

    submit_btn.click(
        fn=chatbot_response,
        inputs=[txt_input, img_input, aud_input],
        outputs=[output_box, gallery, audio_1, audio_2, audio_3]
    )

if __name__ == "__main__":
    demo.launch()
