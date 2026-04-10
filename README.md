# email-openenv-agent
email-openenv-agent
=======
# 📧 Email Triage OpenEnv Agent

## 🚀 Overview
This project implements a real-world **email classification environment** using the OpenEnv specification.

The goal is to simulate how humans manage emails — classifying them into:
- Spam
- Important
- Urgent

This environment is designed to evaluate and train AI agents for practical productivity tasks.

---

## 🧠 Motivation
Email overload is a real-world problem. This project models a simplified but meaningful version of email triage, helping evaluate how well AI agents can prioritize communication.

---

## ⚙️ Environment Design

### Observation Space
Each observation contains:
- `email`: The email text content

### Action Space
Each action includes:
- `label`: One of `spam`, `important`, `urgent`
- `response`: Auto-generated reply text

---

## 🔄 OpenEnv API

The environment follows OpenEnv specification:

- `reset()` → returns initial observation
- `step(action)` → returns (observation, reward, done, info)
- `state()` → returns current state

---

## 🎯 Tasks

### 1. Easy
- Clear classification signals (e.g., "Win a free prize" → spam)

### 2. Medium
- Slightly ambiguous emails

### 3. Hard
- Complex emails requiring deeper understanding

---

## 🏆 Reward Function

- Correct classification → reward = 1.0  
- Partial correctness → reward = 0.3  
- Incorrect classification → reward = 0.0  

Provides meaningful feedback across steps.

---

## 🤖 Baseline Agent

- Uses OpenAI-compatible client (Hugging Face inference)
- Falls back to rule-based logic if API fails
- Ensures robustness and reproducibility

---

## 📊 Example Output
>>>>>>> caebbca (final hackathon submission)
