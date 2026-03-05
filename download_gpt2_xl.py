import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from pathlib import Path

# Your token — keep this private
os.environ["HF_TOKEN"] = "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"

model_id = "gpt2-xl"
save_path = Path("./gpt2_xl_local")

print(f"Starting download of {model_id} (~6 GB)")
print("Token is set for authentication. Do NOT interrupt the process.")

try:
    print("Step 1: Downloading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_id)

    print("Step 2: Downloading model weights...")
    model = GPT2LMHeadModel.from_pretrained(model_id)

    print(f"Step 3: Saving model to {save_path.absolute()}")
    save_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(save_path))
    model.save_pretrained(str(save_path))

    print("\n✅ SUCCESS! Download and save complete.")
    print(f"Folder contents should now include:")
    print("  - config.json")
    print("  - merges.txt")
    print("  - pytorch_model.bin (~6 GB)")
    print("  - vocab.json")
    print(f"Full path: {save_path.absolute()}")
    print("You can now run chatbot.py offline.")

except KeyboardInterrupt:
    print("\nInterrupted by user. Cleaning partial files...")
    if save_path.exists():
        import shutil
        shutil.rmtree(save_path)
    print("Partial files removed. Run again when ready.")

except Exception as e:
    print(f"\nERROR: {type(e).__name__} - {str(e)}")
    print("Common causes & fixes:")
    print("1. Disk full → Free up 10+ GB on C:")
    print("2. Internet dropped → Check connection and retry")
    print("3. Antivirus blocked → Temporarily disable real-time scan")
    print("4. Permissions → Run CMD as Administrator")
    print("5. Partial cache → Delete C:\\Users\\mathy\\.cache\\huggingface\\hub\\models--gpt2-xl")