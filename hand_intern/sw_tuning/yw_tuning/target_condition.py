"""Target and predicted waypoint conditions for the SH5 action expert."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature

MASK_HW = (36, 64)
JOINTS = 54
PLAN_FRAMES = 120
PHASES = ("approach", "close", "lift")


def target_geometry(mask, status):
    """Normalized center, spatial spread, area, visibility, age, and hand."""
    height, width = mask.shape[-2:]
    x = (torch.arange(width, device=mask.device, dtype=mask.dtype) + 0.5) / width
    y = (torch.arange(height, device=mask.device, dtype=mask.dtype) + 0.5) / height
    mass = mask.sum(dim=(-2, -1)).clamp_min(1e-6)
    mean_x = (mask * x).sum(dim=(-2, -1)) / mass
    mean_y = (mask * y[:, None]).sum(dim=(-2, -1)) / mass
    spread_x = (mask * (x - mean_x[:, None]).square()[:, None]).sum(dim=(-2, -1)) / mass
    spread_y = (mask * (y - mean_y[:, None]).square()[:, :, None]).sum(dim=(-2, -1)) / mass
    return torch.cat(
        (torch.stack((mean_x, mean_y, spread_x, spread_y, mask.mean((-2, -1))), -1), status),
        dim=-1,
    )


class WaypointPlanner(nn.Module):
    """Predict three (x, y, delay, validity logit) tuples from present observations."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8 + JOINTS, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, len(PHASES) * 4),
        )

    def forward(self, geometry, state):
        raw = self.network(torch.cat((geometry, state.reshape(len(state), -1)[:, :JOINTS]), -1))
        raw = raw.reshape(-1, len(PHASES), 4)
        return raw[..., :3].sigmoid(), raw[..., 3]


class TargetCondition(nn.Module):
    def __init__(self, feature_dim, mode):
        super().__init__()
        self.target_projection = nn.Sequential(
            nn.Linear(feature_dim + 8, feature_dim), nn.LayerNorm(feature_dim)
        )
        self.planner = WaypointPlanner().requires_grad_(False) if mode == "C" else None
        if self.planner is not None:
            self.plan_projection = nn.Sequential(
                nn.Linear(feature_dim + 7, feature_dim), nn.LayerNorm(feature_dim)
            )

    def forward(self, features, image, grid_thw, mask, status, state, disable_plan=False):
        if grid_thw.shape != (features.shape[0], 3):
            raise ValueError("yw_tuning expects one Qwen image per observation")
        if mask.shape != (features.shape[0], *MASK_HW) or status.shape != (features.shape[0], 3):
            raise ValueError("Invalid yw_mask or yw_status shape")
        # Qwen merges each 2x2 set of visual patches. The remaining tokens are row-major.
        height, width = (grid_thw[:, 1:] // 2).unbind(-1)
        rank = (image.long().cumsum(-1) - 1).clamp_min(0)
        x = (rank.remainder(width[:, None]) + 0.5) / width[:, None]
        y = (rank.div(width[:, None], rounding_mode="floor") + 0.5) / height[:, None]
        xy = torch.stack((x, y), -1)
        mask = mask.float()
        status = status.float()
        geometry = target_geometry(mask, status)
        weights = F.grid_sample(mask[:, None], xy[:, None] * 2 - 1, align_corners=False)[:, 0, 0]
        # A small package can fall between patch centers. Keep its centroid as a spatial prior.
        center_weight = torch.exp(-((xy - geometry[:, None, :2]).square().sum(-1)) * 128)
        weights = (weights + 0.1 * center_weight) * image * status[:, :1]
        target_feature = self.pool(features, weights[:, None])[:, 0]
        target = self.target_projection(
            torch.cat((target_feature, geometry.to(features.dtype)), -1)
        )
        valid = torch.ones((len(features), 1), dtype=torch.bool, device=features.device)
        if self.planner is None or disable_plan:
            return target[:, None], valid, None
        with torch.no_grad():
            dtype = next(self.planner.parameters()).dtype
            waypoints, logits = self.planner(geometry.to(dtype), state.to(dtype))
        probability = logits.float().sigmoid()
        weights = torch.exp(-((xy[:, None] - waypoints[:, :, None, :2]).square().sum(-1)) * 128)
        weights = weights * image[:, None]
        visuals = self.pool(features, weights)
        phase = torch.eye(len(PHASES), device=features.device).expand(len(features), -1, -1)
        info = torch.cat((waypoints, probability[..., None], phase), -1).to(features.dtype)
        plans = self.plan_projection(torch.cat((visuals, info), -1))
        use_waypoint = (probability >= 0.5) & status[:, :1].bool()
        return (
            torch.cat((target[:, None], plans), dim=1),
            torch.cat((valid, use_waypoint), dim=1),
            torch.cat((waypoints.float(), probability[..., None]), dim=-1),
        )

    @staticmethod
    def pool(features, weights):
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        return torch.bmm(weights.to(features.dtype), features)


def condition_backbone(adapter, features, backbone, action_input, options=None):
    options = options or {}
    if adapter is None or options.get("disable_target_condition"):
        return features, backbone, None
    required = ("image_grid_thw", "yw_mask", "yw_status", "state")
    if any(key not in action_input for key in required):
        raise ValueError("Supply a synchronized left-head target mask and status for yw_tuning")
    image = backbone.image_mask
    valid = backbone.backbone_attention_mask
    tokens, enabled, plan = adapter(
        features,
        image & valid,
        *(action_input[key] for key in required),
        disable_plan=options.get("disable_target_plan", False),
    )
    conditioned = BatchFeature(
        data={
            "image_mask": torch.cat((image, torch.ones_like(enabled)), -1),
            "backbone_attention_mask": torch.cat((valid, enabled), -1),
        }
    )
    return torch.cat((features, tokens.to(features.dtype)), 1), conditioned, plan
