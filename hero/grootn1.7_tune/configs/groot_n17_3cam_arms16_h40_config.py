# SPDX-FileCopyrightText: Copyright (c) 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Three-camera, dual-arm-only modality configuration for GR00T N1.7.

Each action timestep contains 16 values (8 left arm + 8 right arm), and each
training target contains 40 future timesteps.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


CAMERA_KEYS = ["cam_left_head", "cam_left_wrist", "cam_right_wrist"]
ARM_KEYS = ["arm_left", "arm_right"]
ACTION_HORIZON = 40


groot_n17_3cam_arms16_h40_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=CAMERA_KEYS),
    "state": ModalityConfig(delta_indices=[0], modality_keys=ARM_KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(ACTION_HORIZON)),
        modality_keys=ARM_KEYS,
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for _ in ARM_KEYS
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["sub_task"]),
}


register_modality_config(
    groot_n17_3cam_arms16_h40_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
