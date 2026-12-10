---
base_model: nvidia/GR00T-N1.7-3B
tags:
- robotics
- gr00t
- tactile
- ttg
---

# Task 905/943 TTG masked sequence, stopped 2026-11-25

This archive preserves all checkpoint directories remaining from `masked_sequence_20261120` when the user requested a stop. It is a different experiment from the VisionKL-Tactile repository.

| Artifact | Saved step | Contents |
| --- | ---: | --- |
| `stage1_action/checkpoint-8000/` | 8000 | Complete GR00T action + tactile + TTG model, optimizer/scheduler/RNG/Trainer state, processor, statistics and experiment configuration |
| `stage2_vlm/best/` | 700 | Complete VLM weights, custom optimizer/RNG/sampler training state, processor and statistics |

Stage 1 finished 200000 steps but retained its best validation checkpoint at step 8000 (validation loss 0.01415660240928884). A separate final-200000 checkpoint was not present at archive time. Stage 2 was interrupted after the last recorded step 729; its last complete saved best checkpoint is step 700 (validation KL 0.2960279428020672). Unsaved updates after step 700 are not included. Stage 3 did not start.

Stage 2 trained only the Q/K projection and Q/K normalization weights of language layer index 15 using pad + acting-hand mask supervision. Its VLM file is a backbone state dict, not a standalone complete action policy. Use it with the stage-1 action checkpoint and the included matching TTG source; it is not interchangeable with an arbitrary GR00T overlay loader.

The data contract used 156 training episodes / 70217 frames and 18 validation episodes / 7643 frames from tasks 905 and 943. The original RGB had no magenta overlay; the prompt target was corrected to a white sanitary pad. The selected masks are target-and-hand unions. Dataset selection and validation metadata are included under `data/`; source videos, masks and demonstration Parquet files are not uploaded.

`training_source.tar.gz` contains the exact 83 source files matching `source_manifest.json`, based on Git commit `69c6a3cb2f31c55848b15268773b3253c7564030`. The checkpoint configurations retain original absolute server paths for provenance; relocate paths and restore the matching environment/data before reuse. Stage-2 training state is preserved, but its original script has no turnkey resume flag. This archive does not claim robot deployment validation.

`archive_manifest.json` records every payload file's size, SHA-256 and Git blob hash (excluding itself). The producer verifies remote paths/sizes and LFS SHA-256 or Git blob hashes at the pinned commit before removing only the two local checkpoint directories. Original datasets, logs, metadata and local upload/deletion receipts remain on the producer.
