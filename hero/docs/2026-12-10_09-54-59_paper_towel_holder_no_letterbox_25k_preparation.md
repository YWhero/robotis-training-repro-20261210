# Paper towel holder GR00T 25k preparation without letterbox

All five ROBOTIS LeRobot v2.1 archives were downloaded and their SHA-256 checks passed. The 15 Hz SG2rev1 inputs provide all four RGB camera keys and the ordered 22D state and action channels from the Cyclo robot YAML. The raw ROS bag topic index and auxiliary streams cannot be verified from these exports.

| Task | Episodes | Frames | Camera MP4s |
|---|---:|---:|---:|
| 784 | 100 | 21,505 | 400 |
| 786 | 100 | 20,518 | 400 |
| 789 | 100 | 22,283 | 400 |
| 875 | 100 | 19,003 | 400 |
| 876 | 100 | 18,011 | 400 |

One whole-recording instruction is used throughout. The train and validation split is seeded and stratified by task at 450 and 50 recordings. The three views are hardlinked. Normalization uses the training split. Source segment joins have unknown original timing. The 24-step window sampler does not cross those joins, and all original episodes remain intact. There are 60,047 train and 6,833 validation candidate windows. All selected inputs passed schema checks and representative decoding.

The local isolated processor patch honors letter_box_transform=false. It directly resizes each view to 256×256 before the existing 0.95 crop and resize. The direct resize changes the aspect ratio of rectangular images. The same transform was verified after saving and reloading the processor, and 15 real validation windows passed CPU preprocessing checks. The prior runtime was not edited.

Proposed training uses fresh NVIDIA GR00T N1.7 weights, frozen vision and language, 3 RGB views, right arm and gripper 8D absolute commands, chunk 24, batch 128 on one MIG, AdamW 1e-4, cosine with 5% warmup, BF16/TF32, and 25,000 updates. Validation is every 2,000 updates and at 25,000. After training the publisher uploads only validation best and final, verifies each file in an immutable Hub revision, and offloads local model and optimizer payloads. The uploaded checkpoints carry the preprocessing patch. The Dongkkka identity and the youngwoong W&B account were verified read-only.

The hero_holder_25k tmux session is idle and the run is awaiting explicit user approval. No GPU training or publication has started.

[Launch plan](../groot_workspace/checkpoints/taskset_784_786_789_875_876/holder_3view_b128_25k_no_letterbox_20261210/launch_plan.json) · [CPU preflight](../data/taskset_784_786_789_875_876/preflight.json) · [Preprocessor patch](../taskset_784_786_789_875_876/letterbox_off.patch) · [SG2rev1 topic contract](../../cyclo_intelligence/shared/shared/robot_configs/ffw_sg2_rev1_config.yaml)


## Approved training launch

The user approved the recorded recipe. The initial attempt ended before its first optimizer step because the pinned Cosmos model snapshot lacked the weight file. The same NVIDIA revision and exact SHA-256 were restored, and the failed startup was preserved. The retry loaded the isolated no-letterbox processor, confirmed nonzero action gradients and a frozen vision path, and reached step 30 with effective batch 128. The tmux status line estimates completion from elapsed time in the existing progress records.

[W&B run](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/62baf9751d5b) · [Startup verification](../groot_workspace/checkpoints/taskset_784_786_789_875_876/holder_3view_b128_25k_no_letterbox_20261210/startup_verified.json)
