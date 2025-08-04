import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import ollama
import os
import json
import datetime
import uvicorn
from starlette.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Allow your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration for conversation storage
OUTPUT_DIR = "llm_conversations"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

class ChatMessage(BaseModel):
    content: str
    role: str

class ChatRequest(BaseModel):
    model_name: str
    messages: list[ChatMessage]

class DownloadRequest(BaseModel):
    model_name: str

@app.get("/models")
async def get_models():
    try:
        ollama_models = ollama.list()["models"]
        return {"models": ollama_models}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing models: {e}")

@app.get("/all_ollama_models")
async def get_all_ollama_models():
    # This would typically involve scraping ollama.com/library or using an official API if available.
    # For now, we'll return a placeholder or a limited list.
    # In a real-world scenario, you'd implement the web scraping logic here.
    return {"models": ["llama2", "mistral", "phi3", "gemma:2b"]} # Placeholder

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        start_time = time.time()
        
        async def generate_response():
            full_response_content = ""
            for chunk in ollama.chat(model=request.model_name, messages=[msg.dict() for msg in request.messages], stream=True):
                content = chunk["message"]["content"]
                full_response_content += content
                yield json.dumps({"type": "chunk", "content": content}) + "\n"
            
            end_time = time.time()
            time_elapsed = end_time - start_time
            yield json.dumps({"type": "end", "time_elapsed": time_elapsed}) + "\n"

        return StreamingResponse(generate_response(), media_type="application/json")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during chat: {e}")

@app.post("/download_model")
async def download_model(request: DownloadRequest):
    try:
        # Ollama pull streams progress, but for a simple API, we'll just trigger the pull
        ollama.pull(request.model_name)
        return {"status": "success", "message": f"Model {request.model_name} downloaded successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error downloading model: {e}")

@app.get("/conversations")
async def get_conversations():
    saved_conversations = []
    for file in os.listdir(OUTPUT_DIR):
        if file.endswith(".json"):
            saved_conversations.append(file)
    return {"conversations": saved_conversations}

@app.get("/conversations/{filename}")
async def load_conversation(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Conversation not found")
    with open(file_path, "r") as f:
        conversation_data = json.load(f)
    return {"chat_data": conversation_data}

@app.post("/save_conversation")
async def save_conversation_endpoint(model_name: str, chat_data: list[ChatMessage], current_chat_filename: str = None):
    if not chat_data:
        raise HTTPException(status_code=400, detail="No chat data to save.")

    if current_chat_filename:
        filename = os.path.join(OUTPUT_DIR, current_chat_filename)
    else:
        # Generate new name for new conversation
        first_user_msg = None
        for msg in chat_data:
            if msg.role == "user":
                first_user_msg = msg.content.strip()
                break
        
        if not first_user_msg:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            chat_name = f"chat_{timestamp}"
        else:
            clean_name = "".join(c for c in first_user_msg if c.isalnum() or c in (' ', '-', '_')).strip()
            clean_name = clean_name.replace(" ", "_").lower()
            if len(clean_name) > 50:
                clean_name = clean_name[:50]
            if not clean_name:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                chat_name = f"chat_{timestamp}"
        
        filename = os.path.join(OUTPUT_DIR, f"{chat_name}.json")

    with open(filename, "w") as f:
        json.dump([msg.dict() for msg in chat_data], f, indent=4)
    
    return {"status": "success", "filename": os.path.basename(filename)}

@app.delete("/conversations/{filename}")
async def delete_conversation(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
        return {"status": "success", "message": f"Conversation {filename} deleted."}
    raise HTTPException(status_code=404, detail="Conversation not found")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
