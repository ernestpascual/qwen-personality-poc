docker run -it --rm \
  --network=host \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --ipc=host \
  --shm-size 16G \
  -v $(pwd):/workspace \
  -w /workspace \
  rocm/pytorch:latest