"""Two-view right-arm-only GR00T N1.7 deployment/training contract."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

CONFIG = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["cam_left_head", "cam_right_wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arm_right"]),
    "action": ModalityConfig(delta_indices=list(range(24)), modality_keys=["arm_right"],
        action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE,
            type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
}
register_modality_config(CONFIG, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
