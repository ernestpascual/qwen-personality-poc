import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
ADAPTER_ID = "ernestpascual/qwen2.5-vl-personality"


def load_model_and_tokenizer(
    base_model_id: str = BASE_MODEL_ID,
    adapter_id: str = ADAPTER_ID,
):
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base_model, adapter_id)
    model.eval()

    return model, tokenizer


@torch.inference_mode()
def generate_reply(
    model,
    tokenizer,
    messages,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def chat():
    model, tokenizer = load_model_and_tokenizer()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Keep responses clear and structured.",
        }
    ]

    print(f"Loaded base: {BASE_MODEL_ID}")
    print(f"Loaded adapter: {ADAPTER_ID}")
    print("Type your message. Commands: /reset, /exit\n")

    while True:
        user_text = input("you> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if user_text.lower() == "/reset":
            messages = messages[:1]
            print("assistant> (chat reset)")
            continue

        messages.append({"role": "user", "content": user_text})
        reply = generate_reply(model, tokenizer, messages)
        messages.append({"role": "assistant", "content": reply})
        print(f"assistant> {reply}\n")


if __name__ == "__main__":
    chat()

