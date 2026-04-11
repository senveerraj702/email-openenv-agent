import os
import gradio as gr
from env import EmailEnv
from models import Action
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct:cerebras")
HF_TOKEN = os.getenv("HF_TOKEN")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

def call_llm(email):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": f"Classify this email into exactly one word - spam, important, or urgent. Reply with only one word: {email}"}],
            max_tokens=10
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

def run_agent(difficulty):
    env = EmailEnv(difficulty)
    print(f"[START] task={difficulty} env=email-agent model={MODEL_NAME}")
    obs = env.reset()
    step = 0
    rewards = []
    logs = []

    while True:
        label, error = call_llm(obs.email)
        if label is None:
            label = fallback_agent(obs.email)

        action = Action(label=label, response="auto-response")
        obs, reward, done, _ = env.step(action)
        rewards.append(reward.score)
        log = f"[STEP] step={step} action={label} reward={reward.score:.2f} done={str(done).lower()} error={error if error else 'null'}"
        print(log)
        logs.append(log)
        step += 1
        if done:
            break

    score = sum(rewards) / len(rewards) if rewards else 0.0
    rewards_str = ",".join([f"{r:.2f}" for r in rewards])
    success = score > 0.5
    end_log = f"[END] success={str(success).lower()} steps={step} score={score:.2f} rewards={rewards_str}"
    print(end_log)
    logs.append(end_log)
    return "\n".join(logs)

for task_name in ["easy", "medium", "hard"]:
    run_agent(task_name)

with gr.Blocks() as demo:
    gr.Markdown("# Email Triage Agent")
    difficulty = gr.Dropdown(["easy", "medium", "hard"], value="easy", label="Difficulty")
    run_btn = gr.Button("Run Agent")
    output = gr.Textbox(label="Logs", lines=15)
    run_btn.click(run_agent, inputs=difficulty, outputs=output)

demo.launch(server_name="0.0.0.0", server_port=7860)