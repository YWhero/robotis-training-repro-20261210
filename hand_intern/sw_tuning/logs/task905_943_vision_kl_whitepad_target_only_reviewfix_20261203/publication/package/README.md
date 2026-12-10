---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
---
# WhitePad pad-only MaskKL VLM

GR00T-N1.7 VLM overlay at step 1000. The full vision tower was tuned with
last-prompt-query image attention KL on LLM layer index 15, using the
review-corrected target_pad_package mask for Tasks 905 and 943.

The overlay contains backbone-prefixed vision and language tensors. Load it
into the matching GR00T-N1.7 backbone for policy initialization.
