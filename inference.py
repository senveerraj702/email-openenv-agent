import os
from env import EmailEnv
from models import Action
from openai import OpenAI

# =========================
# REQUIRED ENV VARIABLES
# =========================
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3-8b-instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

# OpenAI client (MANDATORY)
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)


# =========================
# LLM CALL
# =========================
def call_llm(email):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": f"Classify this email into spam, important, or urgent: {email}"
                }
            ],
            max_tokens=10
        )
        return response.choices[0].message.content.strip().lower(), None
    except Exception as e:
        return None, str(e)


# =========================
# FALLBACK AGENT (NO CRASH)
# =========================
def fallback_agent(email):
    email = email.lower()
    if "win" in email or "free" in email:
        return "spam"
    elif "urgent" in email or "critical" in email:
        return "urgent"
    else:
        return "important"


# =========================
# MAIN LOOP
# =========================
for task_name in ["easy", "medium", "hard"]:
    env = EmailEnv(task_name)

    print(f"[START] task={task_name} env=email-agent model={MODEL_NAME}")

    obs = env.reset()
    step = 0
    rewards = []

    while True:
        label, error = call_llm(obs.email)

        if label is None:
            label = fallback_agent(obs.email)

        action = Action(label=label, response="auto-response")

        obs, reward, done, _ = env.step(action)

        rewards.append(reward.score)

        print(f"[STEP] step={step} action={label} reward={reward.score:.2f} done={str(done).lower()} error={error if error else 'null'}")

        step += 1

        if done:
            break

    # =========================
    # FINAL SCORE
    # =========================
    score = sum(rewards) / len(rewards) if rewards else 0.0
    rewards_str = ",".join([f"{r:.2f}" for r in rewards])

    success = score > 0.5

    print(f"[END] success={str(success).lower()} steps={step} score={score:.2f} rewards={rewards_str}")