"""Tasks762/773/821/822/824: 15Hz absolute right-arm, 24 valid action steps."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

CONFIG = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["cam_left_head", "cam_left_wrist", "cam_right_wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arm_right"]),
    "action": ModalityConfig(delta_indices=list(range(24)), modality_keys=["arm_right"],
        action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["sub_task"]),
}
register_modality_config(CONFIG, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
