from openai import OpenAI
from pathlib import Path

# --- CONFIGURATION ---
# Replace with your AMD Droplet's Public IP
SERVER_IP = "165.245.139.48" 
# This is the name we gave the adapter in the vLLM launch command
MODEL_NAME = "personality" 

# --- EDIT YOUR PROMPT HERE ---
PROMPT_FILE = "psycholinguisticcv2.txt"  # change this filename to swap prompts
TEST_PROMPT = Path(__file__).with_name(PROMPT_FILE).read_text(encoding="utf-8")

# ---------------------

client = OpenAI(
    base_url=f"http://{SERVER_IP}:8001/v1",
    api_key="EMPTY" # vLLM doesn't require a key by default
)

def test_personality_agent(prompt):
    print(f"🚀 Sending prompt to Qwen2.5-VL Agent on MI300X...")
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            max_tokens=1024,
            temperature=0.7
        )
        
        print("\n--- AGENT RESPONSE ---")
        print(response.choices[0].message.content)
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_personality_agent(TEST_PROMPT)