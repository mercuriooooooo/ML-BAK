from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llm_service import get_ai_response
from ml_core import prepare_preview, finish_training
from ml_example import prepare_example, finish_example
from ml_optuna import run_optimization_all
from typing import Optional, Dict, Any, List

app = FastAPI(title="ML-VAK API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    context: Optional[Dict[str, Any]] = None

class TrainRequest(BaseModel):
    features: List[str] = []
    task: str = "custom"

class OptimizeRequest(BaseModel):
    n_trials: int = 15
    task: str = "custom"

@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    reply = get_ai_response(req.message, req.context)
    return {"reply": reply}

@app.post("/api/preview")
async def preview_dataset(
    train_file: UploadFile = File(...),
    test_file: UploadFile = File(...)
):
    try:
        results = prepare_preview(train_file.file, test_file.file, task="custom")
        return {"status": "success", "data": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/preview/example")
async def preview_example():
    try:
        results = prepare_example()
        return {"status": "success", "data": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/train")
async def train_endpoint(req: TrainRequest):
    try:
        if req.task == "example":
            results = finish_example(req.features)
        else:
            results = finish_training(req.features, task=req.task)
        return {"status": "success", "data": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/optimize")
async def optimize_endpoint(req: OptimizeRequest):
    try:
        results = run_optimization_all(req.n_trials, task=req.task)
        return {"status": "success", "data": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}
