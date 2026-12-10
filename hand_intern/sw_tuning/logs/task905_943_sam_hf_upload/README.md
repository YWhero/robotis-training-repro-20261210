---
tags:
- robotics
- segmentation
---
# SH5 Task 905 and Task 943 SAM masks

This repository contains the frame-aligned SAM mask snapshot used for the 905/943 vision KL training run. Task 905 uses the right hand and Task 943 uses the left hand. Each task has 87 episodes from the left head camera, for 77,860 frames total.

Each NPZ has a union array named `arr_0` with axes `[frame, height, width]`. The union covers the target sanitary pad package and the working gripper/arm. These were completed SAM generations used as training inputs. They did not receive full manual mask approval.

`masks_manifest.jsonl` maps each mask to its source dataset, episode index, camera, SAM generation job, shape, and SHA-256. Align by task, camera, episode index, and frame index. The videos and robot state/action are stored separately.
