# Local Offline GPT-2 XL Chatbot

A fully local, offline AI chatbot built with GPT-2 XL (1.5B parameters) using Hugging Face Transformers and PyTorch.

**Project Date**: February 2026

## Features
- 100% offline and local (no cloud, no internet required after model download)
- Conversation memory (remembers recent messages)
- Customizable personality prompt ("Bewqetu")
- Safe command execution (`!cmd` prefix for shell commands)
- Runs entirely on CPU

## Technologies
- Python
- GPT-2 XL (Hugging Face)
- PyTorch
- Transformers library

## How to Run
1. Clone the repository
2. Install dependencies:
	pip install -r requirements.txt
3. Download the model (run once, ~6 GB):
	python download_gpt2_xl.py
4. Start the chatbot:
	python chatbot.py

## Note on Model Performance
GPT-2 XL is a 2019 base causal language model, not instruction-tuned for dialogue. Replies are illustrative of offline text generation capabilities and may occasionally exhibit typical base-model behavior (limited coherence, occasional drift). Modern instruction-tuned models (e.g., Phi-3, Gemma-2) offer superior conversational quality.

## Screenshots
(See `screenshots/` folder for example conversations)

## License
MIT License