from openai import OpenAI
import os

API_BASE_URL = "https://api-inference.huggingface.co/v1"
HF_TOKEN = os.getenv("HF_TOKEN")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

MODEL_NAME = "openai/gpt-4o-mini"

print("Model fixed and running")


