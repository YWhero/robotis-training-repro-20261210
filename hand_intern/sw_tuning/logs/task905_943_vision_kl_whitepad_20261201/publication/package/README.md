---
library_name: transformers
pipeline_tag: robotics
---
# White sanitary pad mask-KL VLM, step1000

Standalone full VLM export from the completed December1 mask-KL fine-tuning in this session. `vlm.safetensors` contains493 backbone-prefixed tensors (vision + frozen language model); no action expert, TTG or tactile encoder weights. This is an inference/overlay export, not an optimizer-resumable training checkpoint.

Start from original nvidia/GR00T-N1.7-3B; whole vision tower trained with last-valid-prompt-query image attention KL at LLM layer15, LLM/action frozen. Task905+943:174episodes/77860frames, head camera, existing sanitary-pad + acting-hand union masks.1000 optimizer steps,batch8×accum8,LR1e-5,no letterbox. All episode prompts corrected from magenta dot to white sanitary pad:

- Use the right hand to pick up a white sanitary pad from the box and hold it.
- Use the left hand to pick up a white sanitary pad from the box and hold it.

Use the custom GR00T VLM overlay loader with the backbone-prefixed keys. This is not a standalone AutoModel or an action policy. `vlm_metadata.json` records export SHA256, original model config, processor config and training command. Supporting source snapshot and launch/input receipts are included. Configuration files reflect the original GR00T container model; only backbone weights are supplied here. NVIDIA base model licenses/terms apply. No robot rollout validation is claimed.

W&B: https://wandb.ai/donggunkim-kyung-hee-university/sw-tuning-sh5-905-943/runs/whitepad-kl-20261201
