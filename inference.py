import os
import threading
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn
from openai import OpenAI
from env import EmailEnv
from models import Action

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "meta-llama/Llama-3.1-8B-Instruct:cerebras"
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
BENCHMARK = "email-openenv-agent"

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
app = FastAPI()

current_env = {"env": EmailEnv("easy"), "task": "easy"}

def call_llm(email):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are an email classifier. Reply with exactly one word: spam, important, or urgent."},
                {"role": "user", "content": f"Classify: {email}"}
            ],
            max_tokens=5
        )
        return response.choices[0].message.content.strip().lower(), None
    except Exception as e:
        return None, str(e)

def fallback_agent(email):
    email = email.lower()
    if "win" in email or "free" in email:
        return "spam"
    elif "urgent" in email or "critical" in email:
        return "urgent"
    else:
        return "important"

def log_start(task, model):
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)

def log_step(step, action, reward, done, error):
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error if error else 'null'}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)

@app.post("/reset")
def reset(body: dict = {}):
    task = body.get("task", "easy") if body else "easy"
    if task not in ["easy", "medium", "hard"]:
        task = "easy"
    current_env["env"] = EmailEnv(task)
    current_env["task"] = task
    obs = current_env["env"].reset()
    return {"observation": {"email": obs.email}, "task": task}

@app.post("/step")
def step(body: dict = {}):
    label = body.get("label", "important")
    response_text = body.get("response", "auto-response")
    action = Action(label=label, response=response_text)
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
    return {"status": "running", "model": MODEL_NAME, "env": BENCHMARK}

def run_inference():
    for task_name in ["easy", "medium", "hard"]:
        env = EmailEnv(task_name)
        log_start(task=task_name, model=MODEL_NAME)
        obs = env.reset()
        step_num = 0
        rewards = []

        while True:
            label, error = call_llm(obs.email)
            if label is None:
                label = fallback_agent(obs.email)
            action = Action(label=label, response="auto-response")
            obs, reward, done, _ = env.step(action)
            rewards.append(reward.score)
            log_step(step=step_num, action=label, reward=reward.score, done=done, error=error)
            step_num += 1
            if done:
                break

        score = sum(rewards) / len(rewards) if rewards else 0.0
        success = score > 0.5
        log_end(success=success, steps=step_num, score=score, rewards=rewards)

threading.Thread(target=run_inference, daemon=True).start()
uvicorn.run(app, host="0.0.0.0", port=7860)