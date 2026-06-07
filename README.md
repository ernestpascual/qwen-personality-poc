# POC: Multimodal Personality Adapter for Qwen

This repository contains a proof-of-concept (PoC) built for a hackathon demonstrating a personality/adaptor approach for multimodal Qwen models (vision + language).

**Models (Hugging Face)**

- Qwen 3.6 (latest checkpoint, unfinished/testing): https://huggingface.co/ernestpascual/qwen3.6-vl-personality
- Qwen 2.5 (adaptor working, tested): https://huggingface.co/ernestpascual/qwen2.5-vl-personality

Status

- The latest `qwen3.6` checkpoint is unfinished and requires more testing and validation.
- The `qwen2.5` adaptor pipeline is functional and is the recommended starting point for experiments.

Notes & Next Steps

- Validate and finish the `qwen3.6` checkpoint experiments (evaluation, stability, and performance tests).
- Add a `requirements.txt` / `environment` YAML and small example run scripts to simplify onboarding.
- (Optional) Add a short demo notebook showing end-to-end inference with the working `qwen2.5` adaptor.
