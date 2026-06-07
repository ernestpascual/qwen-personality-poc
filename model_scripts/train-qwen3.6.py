import os
import json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

# Tune without editing code: MAX_SEQ=256 TRAIN_BATCH=1
MAX_SEQ = int(os.environ.get("MAX_SEQ", "256"))
TRAIN_BATCH = int(os.environ.get("TRAIN_BATCH", "1"))
TEXT_CHAR_CAP = int(os.environ.get("TEXT_CHAR_CAP", "1200"))

# --- Phase 1: Model Setup (Force to GPU) ---
print("--- 🚀 Loading Qwen 3.6 27B (Force-Materializing on MI300X) ---")
model_id = "Qwen/Qwen3.6-27B"

# Helps avoid fragmentation/failed small allocations on ROCm/HIP.
# Set it in the environment before importing torch for best effect, but keeping it here
# still helps when the script is the main entry point.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# We avoid device_map="auto" (can trigger meta-device grad issues on MI300X),
# but we *do* place everything on cuda deterministically to avoid a .to("cuda") peak.
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    device_map={"": "cuda"},
)

# --- Phase 2: LoRA Configuration ---
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
peft_model = get_peft_model(model, lora_config)

# Gradient checkpointing trades compute for VRAM (needed at 27B + loss fp32 spike).
# If you see MmBackward/meta-device errors, set env GC=0 and lower MAX_SEQ further.
if os.environ.get("GC", "1") != "0":
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable()
    peft_model.config.use_cache = False

# --- Phase 3: Dataset Streaming ---
dataset = load_dataset("Fatima0923/Automated-Personality-Prediction", split="train", streaming=True)

# Dataset is text-only with five float columns (agreeableness, openness, conscientiousness, extraversion, neuroticism).
# We SFT the model to output a compact JSON with those 5 scores.
def format_example(example: dict) -> dict:
    text = str(example.get("text", "")).strip()[:TEXT_CHAR_CAP]
    target = {
        "openness": float(example["openness"]),
        "conscientiousness": float(example["conscientiousness"]),
        "extraversion": float(example["extraversion"]),
        "agreeableness": float(example["agreeableness"]),
        "neuroticism": float(example["neuroticism"]),
    }
    prompt = (
        "You are a psychologist assistant. Predict Big Five trait scores (0-100) from the user's text.\n"
        "Return ONLY valid JSON with keys: openness, conscientiousness, extraversion, agreeableness, neuroticism.\n\n"
        f"Text:\n{text}\n\nJSON:\n"
    )
    # Trainer will concatenate prompt+target and learn to emit the JSON.
    return {"text": prompt + json.dumps(target, ensure_ascii=False)}


dataset = dataset.map(format_example)


def data_collator(features: list[dict]):
    texts = [f["text"] for f in features]
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_SEQ,
        return_tensors="pt",
    )
    batch["labels"] = batch["input_ids"].clone()
    return batch

# --- Phase 4: Training Arguments ---
training_args = SFTConfig(
    output_dir="./qwen3.6-personality-adapter",
    per_device_train_batch_size=TRAIN_BATCH,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    max_steps=500,
    bf16=True,
    dataset_text_field="text",
    # TRL 0.16+ / current SFTConfig: use max_length (max_seq_length was removed).
    max_length=MAX_SEQ,
    logging_steps=5,
    gradient_checkpointing=(os.environ.get("GC", "1") != "0"),
    save_total_limit=1,
    remove_unused_columns=False,
    dataloader_pin_memory=False,
)

# --- Phase 5: Training ---
trainer = SFTTrainer(
    model=peft_model,
    train_dataset=dataset,
    args=training_args,
    data_collator=data_collator,
)

print("--- 🔥 Starting Qwen 3.6 Fine-Tuning Run (Stability Mode) ---")
trainer.train()

trainer.model.save_pretrained("./final-qwen3.6-adapter")
print("--- ✅ Success! Adapter saved. ---")