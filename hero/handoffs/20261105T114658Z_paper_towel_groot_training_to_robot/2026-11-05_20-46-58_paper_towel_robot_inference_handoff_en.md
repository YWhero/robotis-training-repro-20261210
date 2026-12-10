# Robot-side Codex handoff — Paper Towel GR00T N1.7 inference

Handoff ID: `20261105T114658Z_paper_towel_groot_training_to_robot`  
Producer: `robotis-container` training server, `hero` workspace  
Consumer: Codex on the AI Worker robot  
Acknowledgement: pending. This handoff authorizes artifact staging and non-actuating verification only; it does not authorize powered robot execution.

## Request to the robot-side agent

Stage each model in a new path at the pinned revision, verify the selected files against `SHA256SUMS.json`, and inspect the robot's *live* hardware revision, Cyclo image/source, active YAML, camera orientation/modes, calibration, joint units and limits, controller rate, and safety state. The server-side SG2 configuration below is evidence, not proof of the robot's present state. Report any contract mismatch without issuing control commands. Never merge a partial download into a known-good checkpoint directory.

| Task | Public repository and pinned revision | Candidates | Exact full-task instruction |
| --- | --- | --- | --- |
| Place roll on holder | `Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-100k-20261029` @ `b3d4be9f39a6a3cdd344e923d61c0d380baed104` | `best_validation/` = 44k; `final/` = 100k | `Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely.` |
| Extract empty core | `Dongkkka/GR00T-N1.7-EmptyPaperTowel-Core-787-788-799-803-TwoView-100k-20261029` @ `059f8bede322623f143dff20ab569996081eb32d` | `best_validation/` = 67k; `final/` = 100k | `Remove the empty paper towel core from the holder and keep holding it.` |

Each repository also contains complete `step_20000/`, `step_40000/`, `step_60000/`, and `step_100000/` checkpoints. The upload was verified by remote sizes and LFS SHA-256/Git blob IDs. The SHA-256 of pinned `SHA256SUMS.json` is `bc8e99557f8299b08fc85ac6aa9acca93662d6bfd631913d4cd1675d77bc03d8` for the placement model and `317252ec9dee2a583b0e658f3c5f53dd04281a032a39405d174a18cd02c70d5f` for the extraction model. Pass **the selected `best_validation/` or `final/` directory, not the repository root**, as the model path. Best is the minimum fixed offline action validation loss; it has no demonstrated advantage in robot success rate. Compare best and final without actuation, and select tasks explicitly. Do not enable automatic task chaining from this handoff.

Avoid downloading the entire multi-checkpoint repository when disk is constrained. `huggingface_hub.snapshot_download(repo_id=..., revision=..., allow_patterns=["README.md", "SHA256SUMS.json", "best_validation/*", "final/*"], local_dir=new_staging_path)` is one way to select candidates. Download one candidate at a time if necessary. Verify every selected file's path, byte count, and SHA-256 against the manifest before promotion; preserve the existing rollback checkpoint. If creating an inference-only copy, retain all model safetensor shards and index, `config.json`, `processor_config.json`, `statistics.json`, `embodiment_id.json`, and `inference_contract.json`, with verified hashes. The public full checkpoints also retain optimizer, scheduler, RNG, and trainer state for future training. Check whether the robot runtime also needs official Cosmos-Reason2-2B tokenizer/image-processor assets.

## Verified common inference contract

- Base: NVIDIA GR00T N1.7-3B. `robot_type=ffw_sg2_rev1`; `embodiment_tag=new_embodiment` (saved ID 10). Each training recording used **one full-task instruction throughout**, not subtask prompts. Supply the exact task-specific text above as `language.task` for inference.
- Video: one current RGB `uint8` frame per camera, shaped `(B=1,T=1,H,W,C=3)`. Placement camera order: `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`. Extraction camera order: `cam_left_head`, `cam_right_wrist`. Neither model uses `cam_right_head`; extraction also excludes the left wrist camera.
- State: only `state.arm_right`, `float32 (1,1,8)`, ordered right-arm joints 1–7 then right gripper. Left arm state/action is absent. Its fixed collection-time pose must be maintained by a separate controller, especially because the placement model uses its wrist-camera viewpoint.
- Decoded output: only `action.arm_right`, `float32 (1,24,8)`, **absolute** right-arm joint/gripper targets ordered `arm_r_joint1` … `arm_r_joint7`, `gripper_r_joint1`. Target rate 15 Hz (about 66.7 ms/step); 24 predicted steps cover 1.6 s. Do not integrate deltas, manually renormalize, or reorder joints.
- `config.json` advertises internal padding maxima `action_horizon=40`, `max_action_dim=132`. The saved `new_embodiment` modality and processor decode the real **24×8** action. Load the candidate's `processor_config.json`, `statistics.json`, `embodiment_id.json`, and `config.json` together. Let the saved processor perform 256px image preparation/crop and normalization; avoid double transforms.
- Spatial Forcing's frozen VGGT teacher and projector were **training-only** for placement. Neither is required for robot inference. Extraction used no SF.

The Cyclo `ffw_sg2_rev1_config.yaml` inspected on this server maps `cam_left_head` to `/zed/zed_node/left/image_rect_color/compressed`, `cam_left_wrist` to `/camera_left/camera_left/color/image_rect_raw/compressed`, and `cam_right_wrist` to `/camera_right/camera_right/color/image_rect_raw/compressed`. It declares `rotation_deg: 270` for both wrist cameras and no rotation for the head camera. Determine whether the robot inference path already applies this rotation and apply it exactly once. The server YAML reads right-arm state from `/joint_states` and commands `/leader/joint_trajectory_command_broadcaster_right/joint_trajectory`. Its SHA-256 is `a658a870fec8cc3fd4fa3a251203f1dd40148c77084b8387d266be02aa70deaa` in server Cyclo commit `d0ac911c0dd555665b2334aca7b9c4d61f3ce45d`; the robot's active config remains authoritative.

Training Isaac-GR00T commit was `626af89d3e914ec92eab5323e23b9ed44a7b26c8`; the Cyclo policy submodule inspected on the server was `56a695669260908f116bf88a8c8843d07bd7bae6`. These differ. Identify the robot's actual source/image and verify its `Gr00tPolicy` loads the saved processor and statistics. If present in the robot environment, `scripts/smoke_groot_n17.py --model-path <new_staging/candidate> --embodiment-tag new_embodiment --robot-type ffw_sg2_rev1 --synthetic-inference` is a non-actuating load/shape test; adapt the Python environment and path to the robot.

## Robot-side acceptance gates

1. Confirm actual hardware revision, active YAML, camera stream identities/orientation, joint order/units/gripper convention, control rate, and limits. The checkpoint alone cannot establish units or limits. Report mismatch immediately rather than forcing an SG2 profile onto another revision.
2. Verify the selected package hashes and load from the exact directory Cyclo will mount. Confirm camera and state mapping, RGB orientation, freshness, and saved pre/postprocessing with actual recorded or live observations.
3. Run synthetic or offline replay **without publishing commands**. Require finite decoded `(1,24,8)` right-arm actions, correct units/limits and continuity. Compare best and final separately. Placement best 44k action loss was 0.03760; extraction best 67k action loss was 0.04379. These are different tasks and offline losses do not demonstrate powered success.
4. Before shadow or guarded trials, measure real inference latency and the 15Hz command buffer, then determine a bounded execution window; do not blindly execute all 24 predictions open-loop. Reject an entire chunk on range, continuity, freshness, or finite-value failure. Keep the mobile base disabled and maintain the left arm's fixed pose independently.
5. Powered rollout requires separate operator approval after E-stop, reach envelope, watchdog, stop/hold behavior, rollback, and task termination checks. Return an acknowledgement naming exact downloaded revisions and hashes, robot runtime/YAML commits, test evidence, and any unresolved differences.

Evidence: pinned public `README.md`, `SHA256SUMS.json`, `final/inference_contract.json`, `final/processor_config.json`, `final/statistics.json`, `training_complete.json`; server training modality files and the inspected Cyclo YAML/runtime. A machine-readable counterpart is `manifest.json` in this directory.
