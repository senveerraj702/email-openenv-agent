import os
from openai import OpenAI
from env import EmailEnv
from models import Action

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "meta-llama/Llama-3.1-8B-Instruct:cerebras"
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

try:
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
except Exception as e:
    print(f"[DEBUG] OpenAI client error: {e}", flush=True)
    client = None

def call_llm(email):
    if not client:
        return None, "No client"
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

try:
    for task_name in ["easy", "medium", "hard"]:
        try:
            env = EmailEnv(task_name)
            print(f"[START] task={task_name} env=email-openenv-agent model={MODEL_NAME}", flush=True)
            obs = env.reset()
            step = 0
            rewards = []

            while True:
                try:
                    label, error = call_llm(obs.email)
                    if not label or label not in ["spam", "important", "urgent"]:
                        label = fallback_agent(obs.email)
                        error = None
                except Exception as e:
                    label = fallback_agent(obs.email)
                    error = str(e)

                action = Action(label=label, response="auto-response")
                obs, reward, done, _ = env.step(action)
                rewards.append(reward.score)
                print(f"[STEP] step={step} action={label} reward={reward.score:.2f} done={str(done).lower()} error={error if error else 'null'}", flush=True)
                step += 1
                if done:
                    break

            score = sum(rewards) / len(rewards) if rewards else 0.0
            rewards_str = ",".join(f"{r:.2f}" for r in rewards)
            success = score > 0.5
            print(f"[END] success={str(success).lower()} steps={step} score={score:.2f} rewards={rewards_str}", flush=True)

        except Exception as e:
            print(f"[END] success=false steps=0 score=0.00 rewards=0.00 error={e}", flush=True)

except Exception as e:
    print(f"[DEBUG] Fatal error: {e}", flush=True)