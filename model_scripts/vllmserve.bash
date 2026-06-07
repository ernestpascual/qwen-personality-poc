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