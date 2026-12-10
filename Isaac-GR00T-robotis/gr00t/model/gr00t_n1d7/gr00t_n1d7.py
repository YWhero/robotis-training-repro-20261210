# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from typing import Any, Tuple

import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT, SelfAttentionTransformer
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
    SmallMLP,
)


logger = logging.getLogger(__name__)


class RelativeGroundingMLP(SmallMLP):
    """Shared pad-only and four-coordinate paths with a smooth output blend."""

    def __init__(self, hidden_dim: int, output_dim: int, margin: float):
        super().__init__(2, hidden_dim, output_dim)
        if not 0 < margin < float("inf"):
            raise ValueError("The hand grounding margin must be finite and positive")
        self.margin = margin
        self.relative_layer = nn.Linear(2, hidden_dim)
        nn.init.zeros_(self.relative_layer.weight)
        nn.init.zeros_(self.relative_layer.bias)

    def hand_weight(self, hand_point: torch.Tensor) -> torch.Tensor:
        point = hand_point.float()
        valid = (point[:, 2:] > 0.5) & torch.isfinite(point).all(dim=-1, keepdim=True)
        xy = torch.where(valid, point[:, :2], 0)
        outside = torch.linalg.vector_norm((xy.abs() - 1).clamp_min(0), dim=-1, keepdim=True)
        t = (1 - outside / self.margin).clamp(0, 1)
        return torch.where(valid, t.square() * (3 - 2 * t), 0)

    def forward(self, pad_xy: torch.Tensor, hand_point: torch.Tensor | None = None):
        pad_hidden = self.layer1(pad_xy)
        if hand_point is None:
            return self.layer2(pad_hidden.relu())
        if hand_point.shape != (pad_xy.shape[0], 3):
            raise ValueError("Expected one (x, y, valid) hand point per RGB frame")
        weight = self.hand_weight(hand_point)
        hand_xy = torch.where(weight > 0, hand_point[:, :2].float(), pad_xy.float())
        relative = (pad_xy.float() - hand_xy).to(pad_xy.dtype)
        paired_hidden = (pad_hidden + self.relative_layer(relative)).relu()
        # The final layer is linear, so interpolating the hidden activations blends the outputs.
        return self.layer2(torch.lerp(pad_hidden.relu(), paired_hidden, weight.to(paired_hidden)))


class Gr00tN1d7ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d7Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
            )
            logger.info("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
            )
            logger.info("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim * config.state_history_length,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.tactile_encoder = None
        if config.use_tactile:
            self.enable_tactile(config)
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.ttg_token = None
        self.ttg_decoder = None
        if config.use_ttg:
            self.enable_ttg(config)

        if config.use_latent_mode:
            self.enable_latent_mode(config)

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if vl_self_attention_cfg and vl_self_attention_cfg.get("num_layers", 0) > 0:
            self.vl_self_attention = SelfAttentionTransformer(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob

        self.grounding_encoder = None
        if config.attention_grounding_layer is not None:
            self.enable_attention_grounding(config)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def enable_attention_grounding(self, config):
        reference = next(self.state_encoder.parameters())
        hidden_dim = config.attention_grounding_hidden_dim
        margin = config.attention_grounding_hand_margin
        if margin is None:
            encoder = SmallMLP(2, hidden_dim, self.model.inner_dim)
        else:
            encoder = RelativeGroundingMLP(hidden_dim, self.model.inner_dim, margin)
        self.grounding_encoder = encoder.to(reference)
        nn.init.zeros_(self.grounding_encoder.layer2.weight)
        nn.init.zeros_(self.grounding_encoder.layer2.bias)
        self.grounding_encoder.requires_grad_(config.tune_projector)

    def encode_grounding(self, backbone_output, action_input=None):
        if self.grounding_encoder is None:
            return None
        xy = backbone_output["grounding_xy"]
        valid = backbone_output["grounding_valid"][:, None]
        safe_xy = torch.where(valid, xy, 0).to(self.grounding_encoder.layer1.weight)
        if isinstance(self.grounding_encoder, RelativeGroundingMLP):
            hand_point = None if action_input is None else action_input.get("grounding_hand_point")
            encoded = self.grounding_encoder(safe_xy, hand_point)
        else:
            encoded = self.grounding_encoder(safe_xy)
        return torch.where(valid, encoded, 0)

    def enable_latent_mode(self, config):
        """Conditional Gaussian mode with a fixed VLM projection (no target collapse)."""
        if (
            config.latent_mode_dim <= 0
            or config.latent_mode_std <= 0
            or config.latent_mi_weight < 0
        ):
            raise ValueError("Invalid latent mode configuration")
        reference = next(self.state_encoder.parameters())
        projection = torch.randn(config.backbone_embedding_dim, config.latent_mode_dim)
        projection = F.normalize(projection, dim=0).to(reference)
        self.register_buffer("mode_projection", projection)
        self.mode_encoder = nn.Sequential(
            nn.Linear(config.latent_mode_dim, self.input_embedding_dim),
            nn.SiLU(),
            nn.Linear(self.input_embedding_dim, self.input_embedding_dim),
        ).to(reference)
        self.mode_recovery = nn.Sequential(
            nn.Linear(config.action_horizon * config.max_action_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, config.latent_mode_dim),
        ).to(reference)
        self.mode_encoder.requires_grad_(config.tune_projector)
        self.mode_recovery.requires_grad_(config.tune_projector)
        for key in ("use_latent_mode", "latent_mode_dim", "latent_mode_std", "latent_mi_weight"):
            setattr(self.config, key, getattr(config, key))

    def sample_mode(self, vl_embeds, attention_mask, mode_noise=None):
        mask = attention_mask.to(vl_embeds).unsqueeze(-1)
        pooled = (vl_embeds * mask).sum(1) / mask.sum(1).clamp_min(1)
        mean = F.layer_norm(pooled @ self.mode_projection, (self.config.latent_mode_dim,))
        if mode_noise is None:
            mode_noise = torch.randn_like(mean)
        if mode_noise.shape != mean.shape or not torch.isfinite(mode_noise).all():
            raise ValueError("mode_noise must be finite with shape [batch, latent_mode_dim]")
        return (mean + self.config.latent_mode_std * mode_noise.to(mean)).detach()

    def enable_ttg(self, config):
        """One learned query, decoded from the second-stage action expert.

        TTG labels are supervision only: never embedded in the input sequence.
        """
        if config.ttg_scale <= 0 or config.ttg_loss_weight < 0 or config.ttg_huber_beta <= 0:
            raise ValueError("Invalid TTG scale, loss weight or Huber beta")
        reference = next(self.state_encoder.parameters())
        self.ttg_token = nn.Parameter(
            torch.empty(
                1, 1, self.input_embedding_dim, device=reference.device, dtype=reference.dtype
            )
        )
        nn.init.normal_(self.ttg_token, std=0.02)
        self.ttg_decoder = nn.Sequential(
            nn.LayerNorm(self.hidden_size), nn.Linear(self.hidden_size, 1)
        ).to(reference)
        self.ttg_token.requires_grad_(config.tune_projector)
        self.ttg_decoder.requires_grad_(config.tune_projector)
        for key in ("use_ttg", "ttg_scale", "ttg_loss_weight", "ttg_huber_beta"):
            setattr(self.config, key, getattr(config, key))

    def _join_expert_tokens(self, state_features, action_features, use_ttg):
        tokens = (state_features, action_features)
        if use_ttg:
            query = self.ttg_token.to(state_features).expand(state_features.shape[0], -1, -1)
            tokens = (query, *tokens)
        return torch.cat(tokens, dim=1)

    def enable_tactile(self, config):
        """Attach touch to existing adapters, including after base weight loading."""
        from gr00t.model.modules.tactile_encoders import build_tactile_encoder

        if not config.tactile_state_keys or len(set(config.tactile_state_keys)) != len(
            config.tactile_state_keys
        ):
            raise ValueError("tactile_state_keys must contain unique ordered state keys")
        if not 0 < config.tactile_embed_dim < self.config.max_state_dim:
            raise ValueError("tactile_embed_dim must leave room for joint state")
        encoder = build_tactile_encoder(
            config.tactile_encoder, config.tactile_embed_dim, config.tactile_input_shape
        )
        reference = next(self.state_encoder.parameters())
        self.tactile_encoder = encoder.to(device=reference.device, dtype=reference.dtype)
        self.tactile_encoder.requires_grad_(config.tune_projector)
        for key in (
            "use_tactile",
            "tactile_encoder",
            "tactile_embed_dim",
            "tactile_state_keys",
            "tactile_input_shape",
        ):
            setattr(self.config, key, getattr(config, key))

    def _encode_state(self, action_input):
        state = action_input.state
        if state.shape[1:] != (self.config.state_history_length, self.config.max_state_dim):
            raise ValueError("State shape must match state_history_length and max_state_dim")
        if self.tactile_encoder is not None:
            tactile = action_input.get("tactile")
            expected = (*state.shape[:2], *self.config.tactile_input_shape)
            if tactile is None or tuple(tactile.shape) != expected:
                raise ValueError(f"tactile must have shape {expected}")
            latent = self.tactile_encoder(tactile)
            if latent.shape != (*state.shape[:2], self.config.tactile_embed_dim):
                raise ValueError("Tactile encoder output does not match tactile_embed_dim")
            # The processor reserves these trailing slots; keep joint slots and
            # pretrained CategorySpecificMLP weights intact.
            state = torch.cat((state[..., : -self.config.tactile_embed_dim], latent), dim=-1)
        elif "tactile" in action_input:
            raise ValueError("Received tactile input for a model without tactile enabled")
        return self.state_encoder(state.reshape(state.shape[0], 1, -1), action_input.embodiment_id)

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            if self.grounding_encoder is not None:
                self.grounding_encoder.requires_grad_(False)
            if self.config.use_latent_mode:
                self.mode_encoder.requires_grad_(False)
                self.mode_recovery.requires_grad_(False)
            if self.ttg_token is not None:
                self.ttg_token.requires_grad_(False)
                self.ttg_decoder.requires_grad_(False)
            self.state_encoder.requires_grad_(False)
            if self.tactile_encoder is not None:
                self.tactile_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)
        logger.debug(f"Tune action head projector: {self.tune_projector}")
        logger.debug(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        logger.debug(f"Tune action head vlln: {self.tune_vlln}")
        # Check if any parameters are still trainable. If not, log a warning.
        if not tune_projector and not tune_diffusion_model and not tune_vlln:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logger.debug(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            logger.warning("No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                if self.tactile_encoder is not None:
                    self.tactile_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        if self.config.use_latent_mode:
            backbone_output["mode_backbone_features"] = backbone_features.detach()
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Forward pass through the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - action: [B, action_horizon, action_dim] (during training)
                - embodiment_id: [B] (embodiment IDs)
                - action_mask: [B, action_horizon, action_dim]

        Returns:
            BatchFeature containing:
                - loss: action prediction loss
        """
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        state_features = self._encode_state(action_input)

        # Dropout state features (training only): zero out dropped states.
        if self.training and self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout)

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        if self.config.use_latent_mode:
            mode = self.sample_mode(
                backbone_output.mode_backbone_features, backbone_output.backbone_attention_mask
            )
            action_features = action_features + self.mode_encoder(mode)[:, None, :]

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = self._join_expert_tokens(state_features, action_features, self.config.use_ttg)
        grounding = self.encode_grounding(backbone_output, action_input)
        vl_attn_mask = backbone_output.backbone_attention_mask

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                cond_emb=grounding,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                cond_emb=grounding,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss = action_loss.sum() / (action_mask.sum() + 1e-6)

        extras = {"action_loss_scalar": loss.detach()}
        if self.config.use_latent_mode:
            # A fixed-variance Gaussian recognition NLL, up to a constant.
            # Decode only valid predicted endpoint actions, never expert hidden states.
            endpoint = (noisy_trajectory + (1 - t) * pred_actions) * action_mask
            recovered = self.mode_recovery(endpoint.flatten(1))
            mi_loss = 0.5 * F.mse_loss(recovered.float(), mode.float())
            extras.update(
                latent_mi_loss=mi_loss, mode_variance=mode.float().var(0, unbiased=False).mean()
            )
            loss = loss + self.config.latent_mi_weight * mi_loss
        if self.config.use_ttg:
            target = action_input.get("time_to_goal")
            if target is None or target.shape != (actions.shape[0], 1):
                raise ValueError("TTG training requires time_to_goal with shape [B, 1]")
            if not torch.isfinite(target).all() or (target < 0).any():
                raise ValueError("TTG targets must be finite nonnegative remaining frame counts")
            prediction = self.ttg_decoder(model_output[:, 0]).float()
            ttg_loss = F.smooth_l1_loss(
                prediction, target.float() / self.config.ttg_scale, beta=self.config.ttg_huber_beta
            )
            extras.update(
                {
                    "ttg_loss": ttg_loss,
                    "ttg_mae_frames": (prediction.detach() * self.config.ttg_scale - target)
                    .abs()
                    .mean(),
                    "ttg_pred": (prediction * self.config.ttg_scale).clamp_min(0),
                }
            )
            loss = loss + self.config.ttg_loss_weight * ttg_loss

        return {
            **extras,
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """
        Encode features for the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_history_length, max_state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - state_features: [B, 1, input_embedding_dim]
        """
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        state_features = self._encode_state(action_input)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_features: [B, seq_len, backbone_embedding_dim]
            state_features: [B, state_horizon, input_embedding_dim]
            embodiment_id: [B] (embodiment IDs)
            backbone_output: Output from the backbone model
        """
        vl_embeds = backbone_features

        # Set initial actions as the sampled noise.
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

        use_ttg = (options or {}).get("use_ttg", self.config.use_ttg)
        if use_ttg and not self.config.use_ttg:
            raise ValueError("use_ttg requires a checkpoint trained with TTG")
        dt = 1.0 / self.num_inference_timesteps
        vel_strength = torch.ones_like(actions)

        if "action" in action_input:
            # If action in input when doing get action, it means we want to use RTC.
            # action_horizon is the action horizon of the input action.
            # rtc_overlap_steps is the number of steps to overlap with the previous action chunks.
            # rtc_frozen_steps is the number of steps to freeze the action, which is the latency of the policy inference.
            # rtc_ramp_rate is the rate of the ramp of denoising the actions.
            assert options is not None, "options is not None"
            assert "action_horizon" in options, "action_horizon is not in options"
            assert "rtc_overlap_steps" in options, "rtc_overlap_steps is not in options"
            assert "rtc_frozen_steps" in options, "rtc_frozen_steps is not in options"
            assert "rtc_ramp_rate" in options, "rtc_ramp_rate is not in options"

            action_horizon_before_padding = options["action_horizon"]

            # Use previous action instead of pure noise to do inpainting
            actions[:, : options["rtc_overlap_steps"], :] = action_input["action"][
                :,
                action_horizon_before_padding
                - options["rtc_overlap_steps"] : action_horizon_before_padding,
                :,
            ]
            vel_strength[:, : options["rtc_frozen_steps"], :] = 0.0
            # NOTE: use an exponential ramp strength to set the remaining unfrozen rtc_steps
            intermediate_steps = options["rtc_overlap_steps"] - options["rtc_frozen_steps"]
            # Create exponential ramp from 0 to 1 over intermediate steps
            t = torch.linspace(0.0, 1.0, intermediate_steps + 2, device=device)
            ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * t)
            ramp = ramp / ramp[-1].clamp_min(1e-8)  # normalize to [0,1]
            ramp = ramp[
                1:-1
            ]  # we will only take the middle part of the ramp, ignore the 0.0 and 1.0
            # Apply ramp to the intermediate steps [batch, intermediate_steps, action_dim]
            vel_strength[
                :,
                options["rtc_frozen_steps"] : options["rtc_overlap_steps"],
                :,
            ] = ramp[None, :, None].to(device)

        mode_embedding = None
        if self.config.use_latent_mode:
            mode = self.sample_mode(
                backbone_output.mode_backbone_features,
                backbone_output.backbone_attention_mask,
                (options or {}).get("mode_noise"),
            )
            mode_embedding = self.mode_encoder(mode)[:, None, :]

        grounding = self.encode_grounding(backbone_output, action_input)

        # Run denoising steps. The same mode is held fixed for the entire chunk.
        for t in range(self.num_inference_timesteps):
            t_cont = t / float(self.num_inference_timesteps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            # Add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            if mode_embedding is not None:
                action_features = action_features + mode_embedding

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = self._join_expert_tokens(state_features, action_features, use_ttg)

            # Run model forward.
            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    cond_emb=grounding,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    cond_emb=grounding,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity * vel_strength

        return BatchFeature(
            data={
                **(
                    {
                        "ttg_pred": (
                            self.ttg_decoder(model_output[:, 0]).float() * self.config.ttg_scale
                        ).clamp_min(0)
                    }
                    if use_ttg
                    else {}
                ),
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )

    @torch.no_grad()
    def get_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - action_pred: [B, action_horizon, action_dim] predicted actions
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
            action_input=action_input,
            options=options,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """Prepare input batch for the action head."""
        return BatchFeature(data=batch)


def get_backbone_cls(config: Gr00tN1d7Config):
    if "nvidia/Cosmos-Reason2" in config.model_name or "Qwen/Qwen3-VL" in config.model_name:
        # We import here as Qwen3Backbone depends on newer transformers versions than the rest of the code.
        from gr00t.model.modules.qwen3_backbone import Qwen3Backbone

        return Qwen3Backbone
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")


class Gr00tN1d7(PreTrainedModel):
    """Gr00tN1d7: VLA model with Cosmos-Reason2-2B (Qwen3-VL) backbone."""

    config_class = Gr00tN1d7Config
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Gr00tN1d7Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """
        Initialize Gr00tN1d7 model.

        Args:
            config: Model configuration
            transformers_loading_kwargs: Dict with transformers loading parameters:
                - transformers_trust_remote_code: Whether to trust remote code when loading from HF Hub
                - transformers_local_files_only: Whether to only use local files
                - model_revision: Specific model revision to use
                - transformers_cache_dir: Directory to cache downloaded models
                - transformers_access_token: HuggingFace access token for gated models

        Note: During training, transformers parameters are passed from training config.
              During inference (e.g., from_pretrained), defaults are used.
        """
        super().__init__(config)
        self.config = config

        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        # Initialize action head
        if config.use_tactile and hasattr(self.backbone, "restore_tactile_rotary_buffers"):
            self.backbone.restore_tactile_rotary_buffers()
        self.action_head = Gr00tN1d7ActionHead(config)
        if config.attention_grounding_layer is not None:
            self.enable_backbone_grounding(config)
        from .processing_gr00t_n1d7 import Gr00tN1d7DataCollator

        self.collator = Gr00tN1d7DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def enable_backbone_grounding(self, config):
        layer = config.attention_grounding_layer
        if (
            not 0 <= layer < len(self.backbone.model.language_model.layers)
            or config.attention_grounding_hidden_dim <= 0
            or not 1 < config.attention_grounding_min_peak < float("inf")
            or config.tune_visual or config.tune_llm or config.tune_top_llm_layers
        ):
            raise ValueError("Attention grounding requires a valid layer and a frozen VLM")
        self.backbone.attention_grounding_layer = layer
        self.backbone.attention_grounding_min_peak = config.attention_grounding_min_peak
        for name in (
            "attention_grounding_layer", "attention_grounding_hidden_dim", "attention_grounding_min_peak",
            "attention_grounding_hand_margin",
        ):
            setattr(self.config, name, getattr(config, name))

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """Prepare inputs for backbone and action head."""

        # NOTE -- currently the eval code doesn't use collator, so we need to add it here
        # this should ideally be fixed upstream
        if "vlm_content" in inputs:
            # Fix for n_envs > 1: Process all environments' VLM content, not just the first
            vlm_content_list = inputs["vlm_content"]
            # Ensure vlm_content_list is always a list for consistent processing
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # Process all VLM contents through the collator
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        hand_point = inputs.get("grounding_hand_point")
        model_inputs = {k: v for k, v in inputs.items() if k != "grounding_hand_point"}
        backbone_inputs = self.backbone.prepare_input(model_inputs)
        action_inputs = self.action_head.prepare_input(model_inputs)

        # Move to device and dtype
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)
        if hand_point is not None:
            action_inputs["grounding_hand_point"] = hand_point.to(self.device, dtype=torch.float32)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """
        Forward pass through the complete model.

        Args:
            inputs: Dictionary containing:
                - Action inputs (state, action, embodiment_id, etc.)

        Returns:
            BatchFeature containing loss and other outputs
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict, options: dict[str, Any] | None = None) -> BatchFeature:
        """
        Generate actions using the complete model.
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # Forward through backbone
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs, options)

        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Register the model with HuggingFace
AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)
