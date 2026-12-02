import copy as _copy_mod
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion.model.builder import MODELS

# Ensure the top-level pixdit_core repo (shared components) is importable when running inside job sandboxes
try:
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from pixdit_core.pixeldit_t2i import PixDiT_T2I  # type: ignore
except Exception:
    PixDiT_T2I = None  # type: ignore



@MODELS.register_module()
class PixDiTTrainer(nn.Module):
    """
    Pixel-space PixDiT trainer/wrapper for text-to-image.

    Expects:
    - x: [B, 3, H, W] in [-1, 1]
    - timestep: [B]
    - y: [B, 1, L, C] text embeddings (Gemma/Qwen), will be squeezed to [B, L, C]
    Returns dict with key "x": predicted image in pixel space.
    """

    def __init__(
        self,
        input_size=32,
        in_channels=3,
        image_size=512,
        class_dropout_prob: float = 0.0,
        pred_sigma: bool = False,
        learn_sigma: bool = False,
        config=None,
        caption_channels: int = 2304,
        model_max_length: int = 300,
        extra=None,
        **kwargs,
    ):
        super().__init__()

        extra = extra or {}

        patch_size = int(extra.get("patch_size", 32))
        num_groups = int(extra.get("num_groups", 24))
        hidden_size = int(extra.get("hidden_size", 1920))
        pixel_hidden_size = int(extra.get("pixel_hidden_size", extra.get("hidden_size_x", 32)))
        pixel_attn_hidden_size = int(extra.get("pixel_attn_hidden_size", hidden_size))
        pixel_num_groups = int(extra.get("pixel_num_groups", num_groups))
        total_depth = int(extra.get("depth", extra.get("num_blocks", 18)))
        patch_depth = int(extra.get("patch_depth", extra.get("num_cond_blocks", total_depth)))
        pixel_depth = int(extra.get("pixel_depth", max(total_depth - patch_depth, 1)))
        num_text_blocks = int(extra.get("num_text_blocks", 4))
        txt_embed_dim = int(extra.get("txt_embed_dim", caption_channels))
        txt_max_length = int(extra.get("txt_max_length", model_max_length))
        use_text_rope = bool(extra.get("use_text_rope", True))
        text_rope_theta = float(extra.get("text_rope_theta", 10000.0))
        repa_encoder_index = int(extra.get("repa_encoder_index", -1))
        use_pixel_abs_pos = bool(extra.get("use_pixel_abs_pos", True))
        pit_adaln_post_modulation = bool(extra.get("pit_adaln_post_modulation", False))
        patch_geometry_kwargs = {}
        patch_correspondence_kwargs = {}
        patch_local_attention_kwargs = {}
        patch_grid_fusion_kwargs = {}
        patch_prope_kwargs = {}
        patch_render_query_kwargs = {}
        wrapped_reference_kwargs = {}
        reference_pit_kwargs = {}
        patch_skip_kwargs = {}
        ref_output_kwargs = {}
        depth_channel_kwargs = {}
        try:
            from restore.config import get_active

            restore_cfg = get_active()
        except ImportError:
            restore_cfg = None
        if restore_cfg is not None and restore_cfg.patch_geometry:
            patch_geometry_kwargs = {
                "patch_geometry_enabled": True,
                "patch_geometry_input_dim": 11,
                "patch_geometry_hidden_dim": restore_cfg.patch_geometry_hidden_dim,
                "patch_geometry_dropout": restore_cfg.patch_geometry_dropout,
            }
        if (
            restore_cfg is not None
            and restore_cfg.patch_correspondence_pooling
        ):
            patch_correspondence_kwargs = {
                "patch_correspondence_enabled": True,
                "patch_correspondence_fusion": (
                    restore_cfg.patch_correspondence_fusion
                ),
                "patch_correspondence_weighting": (
                    restore_cfg.patch_correspondence_weighting
                ),
                "patch_correspondence_include_render": (
                    restore_cfg.patch_correspondence_include_render
                ),
            }
        if (
            restore_cfg is not None
            and restore_cfg.local_patch_attention_enabled()
        ):
            patch_local_attention_kwargs = {
                "patch_reference_attention_mode": (
                    restore_cfg.patch_reference_attention_mode
                ),
                "patch_wrapped_attention_mode": (
                    restore_cfg.patch_wrapped_attention_mode
                ),
                "patch_local_attention_neighbourhood": (
                    restore_cfg.patch_correspondence_neighborhood
                ),
                "patch_local_attention_logit_bias": (
                    restore_cfg.patch_local_attention_logit_bias
                ),
            }
        if restore_cfg is not None and restore_cfg.patch_grid_fusion:
            patch_grid_fusion_kwargs = {
                "patch_grid_fusion_enabled": True,
                "patch_grid_fusion_block": (
                    restore_cfg.patch_grid_fusion_block
                ),
                "patch_grid_fusion_neighborhood": (
                    restore_cfg.patch_grid_fusion_neighborhood
                ),
                "patch_grid_fusion_neighborhood_mode": (
                    restore_cfg.patch_grid_fusion_neighborhood_mode
                ),
                "patch_grid_fusion_mode": (
                    restore_cfg.patch_grid_fusion_mode
                ),
                "patch_grid_fusion_gate_hidden_dim": (
                    restore_cfg.patch_grid_fusion_gate_hidden_dim
                ),
                "patch_grid_fusion_detach_reference": (
                    restore_cfg.patch_grid_fusion_detach_reference
                ),
                "patch_grid_fusion_isolate_reference": (
                    restore_cfg.patch_grid_fusion_isolate_reference
                ),
            }
        if (
            restore_cfg is not None
            and restore_cfg.patch_prope_attention
        ):
            patch_prope_kwargs = {
                "patch_prope_attention_enabled": True,
                "prope_freq_base": restore_cfg.prope_freq_base,
            }
        if restore_cfg is not None and getattr(restore_cfg, "patch_pos_enc", "rope2d") == "worldrope":
            patch_prope_kwargs = {
                **patch_prope_kwargs,
                "patch_pos_enc": "worldrope",
                "worldrope_kwargs": {
                    "components": restore_cfg.worldrope_components,
                    "min_depth": restore_cfg.worldrope_min_depth,
                    "max_depth": restore_cfg.worldrope_max_depth,
                },
            }
        if restore_cfg is not None:
            patch_render_query_kwargs = {
                "patch_render_query_source": (
                    restore_cfg.patch_render_query_source
                ),
                "patch_render_query_detach_source": (
                    restore_cfg.patch_render_query_detach_source
                ),
            }
        if (
            restore_cfg is not None
            and restore_cfg.wrapped_reference_model_view_enabled()
        ):
            wrapped_reference_kwargs = {
                "wrapped_reference_view_enabled": True,
                "wrapped_reference_patch_valid_fraction": (
                    restore_cfg.wrapped_reference_patch_valid_fraction
                ),
                "wrapped_reference_query_mask": (
                    restore_cfg.wrapped_reference_query_mask
                ),
                "wrapped_reference_key_mask": (
                    restore_cfg.wrapped_reference_key_mask
                ),
                "wrapped_reference_sparse_tokens": (
                    restore_cfg.wrapped_reference_sparse_tokens
                ),
                "wrapped_reference_sparse_attention_backend": (
                    restore_cfg.wrapped_reference_sparse_attention_backend
                ),
                "wrapped_reference_flow_apply_mask": (
                    restore_cfg.wrapped_reference_flow_apply_mask
                ),
                "wrapped_reference_transplant_enabled": (
                    restore_cfg.wrapped_reference_transplant
                ),
                "wrapped_reference_transplant_block": (
                    restore_cfg.wrapped_reference_transplant_block
                ),
                "wrapped_reference_transplant_valid_fraction": (
                    restore_cfg.wrapped_reference_transplant_valid_fraction
                ),
                "wrapped_reference_transplant_confidence": (
                    restore_cfg.wrapped_reference_transplant_confidence
                ),
                "view_attention_policy": (
                    restore_cfg.view_attention_policy
                ),
                "view_attention_matrix": (
                    restore_cfg.view_attention_matrix
                ),
            }
        if restore_cfg is not None:
            reference_pit_kwargs = {
                "render_pit_enabled": restore_cfg.render_pit_enabled,
                "pit_attention_mode": restore_cfg.pit_attention_mode,
                "reference_pit_enabled": (
                    restore_cfg.reference_pit_enabled
                ),
            }
        if restore_cfg is not None and restore_cfg.patch_skip_enabled:
            patch_skip_kwargs = {
                "patch_skip_enabled": True,
                "patch_skip_connections": (
                    restore_cfg.patch_skip_connections
                ),
                "patch_skip_default_gate": (
                    restore_cfg.patch_skip_default_gate
                ),
                "patch_skip_token_hidden_dim": (
                    restore_cfg.patch_skip_token_hidden_dim
                ),
                "patch_skip_norm": restore_cfg.patch_skip_norm,
            }
        if restore_cfg is not None and restore_cfg.ref_output_target_enabled():
            ref_output_kwargs = {"ref_output_enabled": True}
        if (
            restore_cfg is not None
            and restore_cfg.depth_conditioning_enabled()
        ):
            depth_channel_kwargs = {
                "depth_channel_enabled": True,
                "depth_channel_dim": restore_cfg.depth_conditioning_channels(),
            }

        if PixDiT_T2I is None:
            raise ImportError("Failed to import PixDiT_T2I from pixdit_core.pixeldit_t2i. Check repo layout and PYTHONPATH.")
        self.core = PixDiT_T2I(
            in_channels=in_channels,
            num_groups=num_groups,
            hidden_size=hidden_size,
            pixel_hidden_size=pixel_hidden_size,
            pixel_attn_hidden_size=pixel_attn_hidden_size,
            pixel_num_groups=pixel_num_groups,
            patch_depth=patch_depth,
            pixel_depth=pixel_depth,
            num_text_blocks=num_text_blocks,
            patch_size=patch_size,
            txt_embed_dim=txt_embed_dim,
            txt_max_length=txt_max_length,
            use_text_rope=use_text_rope,
            text_rope_theta=text_rope_theta,
            repa_encoder_index=repa_encoder_index,
            use_pixel_abs_pos=use_pixel_abs_pos,
            pit_adaln_post_modulation=pit_adaln_post_modulation,
            **patch_geometry_kwargs,
            **patch_correspondence_kwargs,
            **patch_local_attention_kwargs,
            **patch_grid_fusion_kwargs,
            **patch_prope_kwargs,
            **patch_render_query_kwargs,
            **wrapped_reference_kwargs,
            **reference_pit_kwargs,
            **patch_skip_kwargs,
            **ref_output_kwargs,
            **depth_channel_kwargs,
        )
        if restore_cfg is not None and getattr(restore_cfg, "dtm", False):
            # DTM head time sigma gets its OWN embedder (the backbone t_embedder now encodes the chain level). It is
            # initialised as a copy of the PRETRAINED t_embedder at the first DTM forward (after the checkpoint is
            # loaded), so the pixel head starts as the pretrained "denoise at noise level sigma" decoder. The
            # persistent buffer records that the copy happened, so resumed runs keep their trained head embedder.
            import copy as _copy
            self.core.dtm_head_t_embedder = _copy.deepcopy(self.core.t_embedder)
            self.core.register_buffer("dtm_head_init_done", torch.zeros((), dtype=torch.uint8), persistent=True)
            # The head also sees the CURRENT state's pixels (not only 16x16-patch backbone tokens): a second pixel
            # embedder added to the head's input tokens, projection zero-initialised (exact no-op at start).
            pe = self.core.pixel_embedder
            self.core.dtm_cond_pixel_embedder = type(pe)(pe.in_channels, pe.hidden_size_output, use_pixel_abs_pos=False)
            torch.nn.init.zeros_(self.core.dtm_cond_pixel_embedder.proj.weight)
            torch.nn.init.zeros_(self.core.dtm_cond_pixel_embedder.proj.bias)
            # Scale of the normalised backbone tokens fed to the head (set at the first DTM forward).
            self.core.dtm_s_gain = torch.nn.Parameter(torch.ones(()))
            # DTM paper: the head also receives the outer step t (head(h_t, t, Y_s, s)). Zero-init output so the
            # head starts exactly as the pretrained sigma-conditioned decoder.
            if getattr(restore_cfg, "dtm_head_type", "pit") == "mlp":
                from pixdit_core.pixeldit_t2i import DTMMLPHead
                P = self.core.patch_size
                self.core.dtm_mlp_head = DTMMLPHead(self.core.in_channels * P * P, self.core.hidden_size)
            self.core.dtm_head_outer_embedder = _copy.deepcopy(self.core.t_embedder)
            for prm in self.core.dtm_head_outer_embedder.mlp[-1].parameters():
                torch.nn.init.zeros_(prm)
            self.core.register_buffer("dtm_s_gain_init", torch.zeros((), dtype=torch.uint8), persistent=True)

        if restore_cfg is not None and getattr(restore_cfg, "dtm", False) and getattr(restore_cfg, "dtm_kernel", "") == "cond":
            # S_k enters the render row pixel-aligned: extra patch + pixel embedders whose outputs are ADDED to the
            # x_t tokens. Initialised lazily from the pretrained embedders (weights copied, bias zero) at the first
            # forward, or left zero if DTM_COND_INIT=zero.
            self.core.dtm_cond_patch_embedder = _copy_mod.deepcopy(self.core.s_embedder)
            pe = self.core.pixel_embedder
            self.core.dtm_cond_pix_embedder = type(pe)(pe.in_channels, pe.hidden_size_output, use_pixel_abs_pos=False)
            for mod in (self.core.dtm_cond_patch_embedder, self.core.dtm_cond_pix_embedder):
                for prm in mod.parameters():
                    torch.nn.init.zeros_(prm)
            self.core.register_buffer("dtm_cond_init_done", torch.zeros((), dtype=torch.uint8), persistent=True)

        self.image_size = int(image_size)
        self.patch_size = patch_size
        self.pred_sigma = bool(pred_sigma)
        self.config = config
        self._txt_embed_dim = int(txt_embed_dim)
        if int(caption_channels) != self._txt_embed_dim:
            raise ValueError(f"caption_channels {caption_channels} != txt_embed_dim {self._txt_embed_dim}")

        projector_dim = 2048
        self._repa_projector = nn.Sequential(
            nn.Linear(self.core.hidden_size, projector_dim),
            nn.SiLU(),
            nn.Linear(projector_dim, projector_dim),
            nn.SiLU(),
            nn.Linear(projector_dim, 768),
        )

    def forward(self, x, timestep, y=None, mask=None, data_info=None, repa_tokens=None, num_views=1, **kwargs):
        """``num_views`` > 1: ``x`` and ``timestep`` are per ROW (``B*V``, b-major), while ``y``
        and ``mask`` are per SAMPLE (``B``) because the text stream is shared across a sample's
        views. Forwarded verbatim to the core; the return shape is unchanged (``[B*V,3,H,W]``
        under key ``"x"``), so every per-row loss downstream keeps working untouched.
        """
        x = x.to(self.dtype)
        timestep = timestep.to(self.dtype)
        patch_geometry = (
            data_info.get("patch_geometry")
            if isinstance(data_info, dict)
            else None
        )
        patch_correspondence_indices = (
            data_info.get("patch_correspondence_indices")
            if isinstance(data_info, dict)
            else None
        )
        patch_correspondence_valid = (
            data_info.get("patch_correspondence_valid")
            if isinstance(data_info, dict)
            else None
        )
        patch_correspondence_support = (
            data_info.get("patch_correspondence_support")
            if isinstance(data_info, dict)
            else None
        )
        prope_w2cs = (
            data_info.get("prope_w2cs")
            if isinstance(data_info, dict)
            else None
        )
        prope_intrinsics = (
            data_info.get("prope_intrinsics")
            if isinstance(data_info, dict)
            else None
        )
        wrapped_reference_validity = (
            data_info.get("wrapped_reference_validity")
            if isinstance(data_info, dict)
            else None
        )
        wrapped_reference_confidence = (
            data_info.get("wrapped_reference_confidence")
            if isinstance(data_info, dict)
            else None
        )
        render_reference_query_image = (
            data_info.get("render_reference_query_image")
            if isinstance(data_info, dict)
            else None
        )
        depth = (
            data_info.get("depth")
            if isinstance(data_info, dict)
            else None
        )
        ref_output_target = bool(
            isinstance(data_info, dict) and data_info.get("ref_output_target", False)
        )
        if y is None:
            # Text stream disabled: nothing to squeeze, check or cast. The core skips every
            # text-shaped module rather than being fed zeros, so no text weight is touched.
            if hasattr(self.core, "last_repa_tokens"):
                self.core.last_repa_tokens = None
            out = self.core(
                x,
                timestep,
                None,
                s=None,
                mask=None,
                num_views=num_views,
                patch_geometry=patch_geometry,
                patch_correspondence_indices=patch_correspondence_indices,
                patch_correspondence_valid=patch_correspondence_valid,
                patch_correspondence_support=patch_correspondence_support,
                prope_w2cs=prope_w2cs,
                prope_intrinsics=prope_intrinsics,
                wrapped_reference_validity=wrapped_reference_validity,
                wrapped_reference_confidence=wrapped_reference_confidence,
                render_reference_query_image=(
                    render_reference_query_image
                ),
                depth=depth,
                ref_output_target=ref_output_target,
                dtm_backbone_x=(data_info.get("dtm_backbone_x") if isinstance(data_info, dict) else None),
                dtm_level_t=(data_info.get("dtm_level_t") if isinstance(data_info, dict) else None),
                dtm_cond_x=(data_info.get("dtm_cond_x") if isinstance(data_info, dict) else None),
                dtm_outer_t=(data_info.get("dtm_outer_t") if isinstance(data_info, dict) else None),
                dtm_cache=(data_info.get("dtm_cache") if isinstance(data_info, dict) else None),
            )
            out = self._dtm_x0_to_velocity(x, timestep, out)
            return self._with_ref_output({"x": out, "repa_loss": None})
        if y.dim() == 4:
            y_proc = y.squeeze(1)
        elif y.dim() == 3:
            y_proc = y
        else:
            raise ValueError("PixDiTTrainer expects y of shape [B,1,L,C] or [B,L,C]")
        y_proc = y_proc.to(self.dtype)

        if y_proc.shape[-1] != self._txt_embed_dim:
            raise RuntimeError(
                f"PixDiTTrainer: text embedding dim {y_proc.shape[-1]} != expected {self._txt_embed_dim}. "
                f"Please set config.text_encoder.caption_channels to {self._txt_embed_dim} or set extra.txt_embed_dim to {y_proc.shape[-1]}."
            )

        if hasattr(self.core, "last_repa_tokens"):
            self.core.last_repa_tokens = None

        out = self.core(
            x,
            timestep,
            y_proc,
            s=None,
            mask=None,
            num_views=num_views,
            patch_geometry=patch_geometry,
            patch_correspondence_indices=patch_correspondence_indices,
            patch_correspondence_valid=patch_correspondence_valid,
            patch_correspondence_support=patch_correspondence_support,
            prope_w2cs=prope_w2cs,
            prope_intrinsics=prope_intrinsics,
            wrapped_reference_validity=wrapped_reference_validity,
            wrapped_reference_confidence=wrapped_reference_confidence,
            render_reference_query_image=render_reference_query_image,
            depth=depth,
            ref_output_target=ref_output_target,
            dtm_backbone_x=(data_info.get("dtm_backbone_x") if isinstance(data_info, dict) else None),
            dtm_level_t=(data_info.get("dtm_level_t") if isinstance(data_info, dict) else None),
                dtm_cond_x=(data_info.get("dtm_cond_x") if isinstance(data_info, dict) else None),
                dtm_outer_t=(data_info.get("dtm_outer_t") if isinstance(data_info, dict) else None),
                dtm_cache=(data_info.get("dtm_cache") if isinstance(data_info, dict) else None),
        )
        repa_loss = None
        if repa_tokens is not None:
            repa_tokens = repa_tokens.to(self.dtype)
            
        if repa_tokens is not None and getattr(self.core, "last_repa_tokens", None) is not None and self.core.last_repa_tokens is not None:
            proj_tokens = self._repa_projector(self.core.last_repa_tokens)  # [B, L, 768]
            proj_tokens = F.normalize(proj_tokens, dim=-1)
            B, Td, C = repa_tokens.shape
            Bu, Tu, Cu = proj_tokens.shape
            h_u = int(Tu ** 0.5)
            h_d = int(Td ** 0.5)
            if h_u * h_u == Tu and h_d * h_d == Td:
                if Td > Tu:
                    dino_2d = repa_tokens.permute(0, 2, 1).reshape(B, C, h_d, h_d)
                    dino_resized = F.interpolate(dino_2d, size=(h_u, h_u), mode="bilinear", align_corners=False)
                    dino_resized = dino_resized.flatten(2).permute(0, 2, 1)
                    dino_resized = F.normalize(dino_resized, dim=-1)
                    repa_loss = -((proj_tokens * dino_resized).sum(dim=-1)).mean()
                elif Td < Tu:
                    usit_2d = proj_tokens.permute(0, 2, 1).reshape(Bu, Cu, h_u, h_u)
                    usit_resized = F.interpolate(usit_2d, size=(h_d, h_d), mode="bilinear", align_corners=False)
                    usit_resized = usit_resized.flatten(2).permute(0, 2, 1)
                    usit_resized = F.normalize(usit_resized, dim=-1)
                    repa_tokens = F.normalize(repa_tokens, dim=-1)
                    repa_loss = -((usit_resized * repa_tokens).sum(dim=-1)).mean()
                else:
                    repa_tokens = F.normalize(repa_tokens, dim=-1)
                    repa_loss = -((proj_tokens * repa_tokens).sum(dim=-1)).mean()
        out = self._dtm_x0_to_velocity(x, timestep, out)
        return self._with_ref_output({"x": out, "repa_loss": repa_loss})

    def _with_ref_output(self, result):
        """Attach optional core diagnostics/auxiliaries without changing the velocity output."""
        ref_output = getattr(self.core, "last_ref_output", None)
        if ref_output is not None:
            result["ref_output"] = ref_output
        patch_grid = getattr(self.core, "last_patch_grid_fusion", None)
        if patch_grid is not None:
            result["patch_grid_fusion"] = patch_grid
        transplant = getattr(
            self.core, "last_wrapped_reference_transplant", None
        )
        if transplant is not None:
            result["wrapped_reference_transplant"] = transplant
        patch_skips = getattr(self.core, "last_patch_skips", None)
        if patch_skips is not None:
            result["patch_skips"] = patch_skips
        return result

    @staticmethod
    def _dtm_x0_to_velocity(x, timestep, out):
        """restore.dtm anchored kernel: the network predicts the clean NEXT state x0_hat and the flow velocity is
        derived as v = (x_t - x0_hat) / sigma, so v carries the exact noise term of x_t. (Regressing v directly let the
        model ignore the noise in x_t at a cost of only (1 - w)^2, and every sampler then ended at x0 + (1 - w) eps.)
        Applied here so training and every sampler see the same parameterisation."""
        try:
            from restore.config import get_active
        except ImportError:
            return out
        rcfg = get_active()
        if (rcfg is None or not getattr(rcfg, "dtm", False) or getattr(rcfg, "dtm_kernel", "head") != "anchored"
                or not getattr(rcfg, "dtm_x0_param", False)):
            return out
        sig = (torch.as_tensor(timestep, device=out.device).float().reshape(-1) / 1000.0).clamp_min(0.02).view(-1, 1, 1, 1)
        return ((x.float() - out.float()) / sig).to(out.dtype)

    def forward_with_dpmsolver(self, x, timestep, y=None, mask=None, **kwargs):
        out = self.forward(x, timestep, y, mask, **kwargs)
        if isinstance(out, dict):
            return out["x"]
        return out

    @property
    def dtype(self):
        return next(self.parameters()).dtype

