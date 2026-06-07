import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
peft_model = get_peft_model(model, lora_config)

dataset = load_dataset("Fatima0923/Automated-Personality-Prediction", split="train", streaming=True)

training_args = SFTConfig(
    output_dir="./qwen-personality-adapter",
    per_device_train_batch_size=16, 
    gradient_accumulation_steps=1,
    learning_rate=2e-4,
    max_steps=500, 
    bf16=True,     
    dataset_text_field="text"
)

trainer = SFTTrainer(
    model=peft_model,
    train_dataset=dataset,
    args=training_args,
)

trainer.train()
trainer.model.save_pretrained("./final-qwen-adapter")