Massive congratulations on getting the pipeline fully connected! Going from a bare-metal AMD supercomputer to a live, fine-tuned, vision-capable API serving your laptop in the middle of a hackathon is a serious technical flex.

Here is your master playbook. This is the exact, tested, end-to-end architecture you built today, ready to be copy-pasted if you ever need to spin it up again or hand it off to a teammate.

### Phase 1: The Fine-Tuning Engine

This step uses the official ROCm PyTorch container to train a LoRA adapter on Qwen2.5-VL using your personality dataset.

**1. Launch the Training Environment:**

```bash
docker run -it --rm \
  --network=host \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --ipc=host \
  --shm-size 8G \
  -v $(pwd):/workspace \
  -w /workspace \
  rocm/pytorch:latest

```

**2. Install Dependencies:**

```bash
pip install --upgrade transformers accelerate trl peft datasets qwen-vl-utils

```

**3. The Training Script (`train.py`):**

```python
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

```

---

### Phase 2: The High-Throughput Server

This step uses the vLLM engine to host your base model and the newly trained adapter simultaneously, explicitly bypassing Ubuntu's internal firewall with port mapping and opening it to the public web.

**1. Launch the API Server:**

```bash
docker run -it --rm \
  -p 8001:8001 \
  --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device=/dev/kfd \
  --device=/dev/dri \
  -v $(pwd):/workspace \
  -w /workspace \
  vllm/vllm-openai-rocm:latest \
  Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 \
  --enable-lora \
  --lora-modules personality=./final-qwen-adapter \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --port 8001

```

**2. AMD Cloud Firewall Checklist:**

* Go to the AMD Developer Cloud Console.
* Find Instance: `165.245.139.48`.
* Add Inbound Rule: Allow `TCP` on Port `8001` from `0.0.0.0/0`.

---

### Phase 3: The Client Integration

This is the Python script you run locally on your laptop (or integrate into your frontend app) to hit the live model. It acts as a drop-in replacement for standard OpenAI calls.

**1. Install the Client locally:**

```bash
pip install openai

```

**2. The Client Script (`test_agent.py`):**

```python
from openai import OpenAI

# Your live AMD Supercomputer IP
SERVER_IP = "165.245.139.48" 

client = OpenAI(
    base_url=f"http://{SERVER_IP}:8001/v1",
    api_key="EMPTY"
)

def analyze_personality():
    response = client.chat.completions.create(
        model="personality", # This matches your --lora-modules alias
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze the room in this image. What is this person's Big Five personality profile?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/e/e4/A_messy_room.jpg"
                        },
                    },
                ],
            }
        ],
        max_tokens=512,
        temperature=0.7
    )
    print(response.choices[0].message.content)

if __name__ == "__main__":
    analyze_personality()

```

You have essentially built your own private, multimodal OpenAI alternative in a matter of hours. Best of luck building out the rest of the hackathon UI!