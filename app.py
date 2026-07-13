from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM
from dotenv import load_dotenv
import torch
import os

# ===========================
# Load Environment Variables
# ===========================

load_dotenv()

SECRET_TOKEN = os.getenv("API_TOKEN")

# ===========================
# Hugging Face Model
# ===========================

MODEL_NAME = "user-12356/distilgpt2-quotes"

print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

print("Model Loaded Successfully!")

# ===========================
# FastAPI App
# ===========================

app = FastAPI(
    title="Fine Tuned Text Generation API",
    version="1.0.0"
)

# ===========================
# Request Schema
# ===========================

class PromptRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=3,
        description="Enter a prompt"
    )

# ===========================
# Authentication
# ===========================

def verify_token(
    authorization: str = Header(None)
):

    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail="Authorization header missing"
        )

    expected = f"Bearer {SECRET_TOKEN}"

    if authorization != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid Token"
        )

# ===========================
# Home Endpoint
# ===========================

@app.get("/")
def home():

    return {
        "message": "Fine Tuned Model API Running Successfully"
    }

# ===========================
# Generate Endpoint
# ===========================

@app.post("/generate")
def generate(
    request: PromptRequest,
    auth=Depends(verify_token)
):

    # Empty Prompt

    if request.prompt.strip() == "":

        raise HTTPException(
            status_code=408,
            detail="Prompt cannot be empty"
        )

    try:

        inputs = tokenizer(
            request.prompt,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model.generate(
            **inputs,
            max_length=80,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )

        generated_text = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )
        return {
            "success": True,
            "prompt": request.prompt,
            "response": generated_text
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )


# ===========================
# Health Check Endpoint
# ===========================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "device": device
    }


# ===========================
# API Information
# ===========================

@app.get("/info")
def info():

    return {
        "api": "Fine Tuned Text Generation API",
        "model": MODEL_NAME,
        "framework": "FastAPI",
        "authentication": "Bearer Token",
        "endpoint": "/generate"
    }


# ===========================
# Run Locally
# ===========================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )