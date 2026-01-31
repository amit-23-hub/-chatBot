from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from dotenv import load_dotenv
from app.rag_system import RAGSystem
from app.gemini_client import GeminiClient

load_dotenv()

app = FastAPI(title="ML Interview Assistant API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system and Gemini client (lazy initialization)
rag_system = None
gemini_client = None

def get_rag_system():
    global rag_system
    if rag_system is None:
        rag_system = RAGSystem()
    return rag_system

def get_gemini_client():
    global gemini_client
    if gemini_client is None:
        try:
            gemini_client = GeminiClient()
        except ValueError as e:
            raise HTTPException(status_code=500, detail=f"Gemini API configuration error: {str(e)}")
    return gemini_client

class ChatRequest(BaseModel):
    message: str
    conversation_history: Optional[List[dict]] = []

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[str]] = []

@app.get("/")
async def root():
    return {"message": "ML Interview Assistant API is running"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        rag = get_rag_system()
        
        # Initialize RAG if not already initialized
        if not rag.initialized:
            rag.initialize()
        
        # Get relevant context using RAG
        relevant_docs = rag.retrieve_context(request.message, top_k=3)
        
        # Build context for the prompt
        context = "\n\n".join([doc["content"] for doc in relevant_docs])
        sources = [doc.get("source", "Unknown") for doc in relevant_docs]
        
        # Try to get Gemini client, but handle missing API key gracefully
        try:
            gemini = get_gemini_client()
            # Generate response using Gemini
            response = gemini.generate_response(
                user_message=request.message,
                context=context,
                conversation_history=request.conversation_history
            )
        except (ValueError, HTTPException) as e:
            # If API key is missing, return a helpful message with context
            response = f"""I can help you with ML interview questions! However, to get AI-powered responses, please add your Gemini API key to the .env file.

Based on the knowledge base, here's what I found about your question:

{context}

To enable full AI responses:
1. Get your API key from: https://makersuite.google.com/app/apikey
2. Add it to the .env file as: GEMINI_API_KEY=your_key_here
3. Restart the server"""
        
        return ChatResponse(response=response, sources=sources)
    
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=error_detail)

@app.post("/initialize")
async def initialize_rag():
    """Initialize RAG system with documents"""
    try:
        rag = get_rag_system()
        rag.initialize()
        return {"message": "RAG system initialized successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

