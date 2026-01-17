import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

import os

# Default to llama if not specified
model_type = os.getenv("MODEL_TYPE", "llama").lower()

print(f"Initializing model type: {model_type}")

if model_type == "falcon":
    BASE_MODEL = "tiiuae/falcon-rw-1b"
    ADAPTER_PATH = "falcon1b_chanakya_ft/checkpoint-7146"
    print("Loading Falcon Model...")
else:
    BASE_MODEL = "meta-llama/Llama-3.2-1B"
    ADAPTER_PATH = "llama1b_chanakya_ft/checkpoint-7146"
    print("Loading Llama Model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model on CPU (4-bit)...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map={"": "cpu"},              # force CPU
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

model.eval()
print("Model ready (CPU mode)")

def generate_answer(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
    **inputs,
    max_new_tokens=100,        # MOST IMPORTANT
    do_sample=False,           # deterministic
    temperature=0.0,           # no randomness
    repetition_penalty=1.1,    # avoid repeating
    pad_token_id=tokenizer.eos_token_id
)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
