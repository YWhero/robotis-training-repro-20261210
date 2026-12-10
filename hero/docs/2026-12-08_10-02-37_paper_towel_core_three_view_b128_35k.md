# Paper towel core extraction with three-view GR00T N1.7

Tasks 803, 820, 825, and 826 contain 450 source recordings. The four archive SHA-256 values were verified before extraction. Task 803 episode 37 was omitted from the training input because its base yaw command is nonzero in three frames. The stratified train/validation split uses 404/45 entire recordings and 71,767/8,114 usable 24-step windows. Training statistics use the training split. Source segment joins restrict window eligibility because their original timing is unavailable. Every window uses the same full-task instruction.

The run starts from the NVIDIA GR00T N1.7 base with the vision and language backbone frozen. It uses the left head, left wrist, and right wrist cameras in that order, with absolute right arm and gripper state/action (8D each, 24 steps, 15 Hz). Batch is 128 × 1. AdamW uses 1e-4 peak learning rate, 5% warmup, cosine decay, 1e-5 weight decay, BF16/TF32, and 35,000 optimizer steps. Validation uses three fixed windows per held-out recording and fixed RNG every 2,000 steps plus the final step. The launcher retains the latest and lowest-validation-loss checkpoints and publishes only final and best upon completion.

The three-step batch 32 × 4 smoke verified finite gradients, frozen vision gradients, validation, and a complete resumable save. The disposable weights were removed. Separate five-step throughput probes measured 33.19 samples/s and 43.30 GiB CUDA reserved for 64 × 2, versus 33.46 samples/s and 53.53 GiB for 128 × 1. The short probes do not establish long-run throughput or the optimal LR. The planned 4.48 million sampled windows are about 62 times the available training-window count, so validation determines which checkpoint is best.

The tmux session is hero_core_35k on hero/.tmux/core_803_820_825_826.sock. It waits for a task-specific W&B login whose verified email is heroywkim@hanyang.ac.kr. The selected publication destination is a new public model repo named Dongkkka/GR00T-N1.7-PaperTowelCore-803-820-825-826-35k-20261208. The authenticated Hub identity was confirmed. Training and publication status are recorded separately under the run directory.

[Run directory](../groot_workspace/checkpoints/taskset_803_820_825_826/core_3view_b128_35k_20261208) · [Dataset receipt](../data/taskset_803_820_825_826/prepared/receipt.json) · [Launcher](../taskset_803_820_825_826/run.sh) · [Batch 128 probe](../data/taskset_803_820_825_826/preflight/bench128/throughput.json) · [NVIDIA base model](https://huggingface.co/nvidia/GR00T-N1.7-3B)


## Online training and milestone publication

The specified W&B identity was verified and the training run reached optimizer step 30 with the requested batch 128. The separate checkpoints tmux window watches for complete 10,000- and 20,000-step checkpoints and uploads them during training. It stages hardlinks while training continues. Each public checkpoint is checked against its immutable Hub revision, with size and hash checks for every file. After verification the local weight and optimizer payloads are removed and the metadata receipt is retained. Resume can restore an offloaded latest checkpoint from its verified revision. The final publisher uses the same verification and cleanup for 35,000 and the validation best. If best equals a milestone, the final index refers to that existing checkpoint.

[W&B run](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/d03f07437588) · [Publisher](../taskset_803_820_825_826/publish.py)
