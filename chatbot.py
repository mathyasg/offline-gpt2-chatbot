from transformers import GPT2Tokenizer, GPT2LMHeadModel
from collections import deque
import subprocess

# ======================
# CONFIGURATION
# ======================
MODEL_PATH = "./gpt2_xl_local"      # Path to your downloaded GPT-2 XL model
MAX_HISTORY = 8                     # Number of previous turns to remember
MAX_NEW_TOKENS = 20                 # Force short replies
TEMPERATURE = 0.3                  # Low = more focused, less random
REPETITION_PENALTY = 1.99          # High = strongly discourages repetition/drift
TOP_P = 0.82
TOP_K = 30

# ======================
# LOAD MODEL & TOKENIZER
# ======================
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.to("cpu")                     # Explicitly use CPU (no GPU needed)

print("Model loaded successfully.")

# ======================
# PERSONALITY & RULES
# ======================
# Strong, repetitive prompt to maximize rule adherence (critical for base GPT-2)
prompt = """
You are Bewqetu, an offline AI assistant.
STRICT RULES YOU MUST FOLLOW EVERY TIME:
- Maximum TWO sentences per reply. Less is better.
- Be helpful, logical, concise, truthful, and accurate.
- If you do not know the answer, reply exactly "I don't know".
- Never ramble, hallucinate, make up facts, invent stories, or go off-topic.
- Never invent names, locations, personal details, or unrelated content.
- Never use emojis, exclamation marks excessively, or casual chit-chat.
- Always stay factual, polite, and in character.
"""

# History keeps the last N exchanges for context
history = deque(maxlen=MAX_HISTORY)

print("Local GPT-2 XL Chatbot ready! Type in English. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()
   
    if user_input.lower() == "exit":
        print("Goodbye!")
        break
       
    # Add user message to history
    history.append(f"You: {user_input}")
   
    # Build full context with strict reminder at the end
    conversation_context = (
        prompt.strip() + "\n" +
        "\n".join(history) + "\n" +
        "[STRICT: max 2 sentences, truthful, no rambling]\nAI:"
    )
   
    # Tokenize input
    inputs = tokenizer(conversation_context, return_tensors="pt", truncation=True, padding=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
   
    try:
        # Generate response
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            repetition_penalty=REPETITION_PENALTY,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
      
        # Decode full output
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # Extract only the new response (remove prompt/context)
        response = generated_text[len(conversation_context):].strip()
        
        # Aggressive cleanup: remove any leftover leakage
        response = response.split("You:")[0].split("AI:")[0].split("[")[0].strip()
        
        # Safety: truncate runaway replies
        if len(response.split()) > 40:
            response = response[:150] + "... (truncated)"
   
        # Safe command execution feature
        if response.startswith("!cmd "):
            cmd = response[5:].strip()
            try:
                result = subprocess.check_output(cmd, shell=True, text=True, timeout=5)
                response = f"Command output:\n{result.strip()}"
            except Exception as e:
                response = f"Command failed: {str(e)}"
   
        print("Bewqetu:", response)
        history.append(f"Bewqetu: {response}")
   
    except Exception as e:
        print(f"Error during generation: {e}")
        print("Resetting conversation history.")
        history.clear()