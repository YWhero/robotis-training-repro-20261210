from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


groot_n17_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "cam_left_head",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "arm_left",
            "arm_right",
            # "head",
            # "lift",
            # "odometry",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 40)),
        modality_keys=[
            "arm_left",
            "arm_right",
            # "head",
            # "lift",
            # "odometry",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # ActionConfig(
            #     rep=ActionRepresentation.ABSOLUTE,
            #     type=ActionType.NON_EEF,
            #     format=ActionFormat.DEFAULT,
            # ),
            # ActionConfig(
            #     rep=ActionRepresentation.ABSOLUTE,
            #     type=ActionType.NON_EEF,
            #     format=ActionFormat.DEFAULT,
            # ),
            # ActionConfig(
            #     rep=ActionRepresentation.ABSOLUTE,
            #     type=ActionType.NON_EEF,
            #     format=ActionFormat.DEFAULT,
            # ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["sub_task"],
    ),
}


register_modality_config(groot_n17_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
