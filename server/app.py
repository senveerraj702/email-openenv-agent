import os
import threading
from fastapi import FastAPI
import uvicorn
from openai import OpenAI
from env import EmailEnv
from models import Action

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "meta-llama/Llama-3.1-8B-Instruct:cerebras"
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
app = FastAPI()
current_env = {"env": EmailEnv("easy")}

@app.post("/reset")
def reset(body: dict = {}):
    task = body.get("task", "easy") if body else "easy"
    if task not in ["easy", "medium", "hard"]:
        task = "easy"
    current_env["env"] = EmailEnv(task)
    obs = current_env["env"].reset()
    return {"observation": {"email": obs.email}, "task": task}

@app.post("/step")
def step(body: dict = {}):
    label = body.get("label", "important")
    action = Action(label=label, response="auto-response")
    obs, reward, done, info = current_env["env"].step(action)
    return {
        "observation": {"email": obs.email} if obs else None,
        "reward": reward.score,
        "done": done,
        "info": info
    }

@app.get("/state")
def state():
    return current_env["env"].state()

@app.get("/")
def root():
    return {"status": "running", "model": MODEL_NAME}

def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == '__main__':
    main()