"""
Veritas AI - DeepFake Detection Backend
Huawei ICT Competition 2026
"""

# Load environment variables from .env file FIRST
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import analysis
from contextlib import asynccontextmanager
from database import init_db, close_db
import os

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🛡️ Veritas AI Backend Starting...")
    
    # Check LLM configuration
    llm_provider = os.getenv("LLM_PROVIDER", "").lower()
    if llm_provider == "ollama":
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen2:7b")
        print(f"🦙 LLM Provider: Ollama ({ollama_model})")
    elif os.getenv("HUAWEI_API_KEY"):
        print(f"☁️ LLM Provider: Huawei ModelArts")
    else:
        print("⚠️ No LLM configured - AI will use rule-based fallback")
    
    try:
        await init_db()
        print("🔍 DeepFake Detection System Ready")
    except Exception as e:
        print(f"⚠️ Database connection failed: {e}")
        print("📌 Running without database (in-memory mode)")
    yield
    await close_db()
    print("👋 Veritas AI Backend Shutting Down...")

app = FastAPI(
    title="Veritas AI - DeepFake Detection API",
    description="AI-powered deepfake detection system for Huawei ICT Competition 2026",
    version="1.0.0",
    lifespan=lifespan
)

# CORS - Flutter uygulamasının bağlanması için
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Router'ları ekle
app.include_router(analysis.router, prefix="/api/v1", tags=["Analysis"])

@app.get("/")
async def root():
    return {
        "name": "Veritas AI",
        "description": "DeepFake Detection System",
        "version": "1.0.0",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "veritas-ai"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
