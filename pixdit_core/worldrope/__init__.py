"""WorldRoPE for PixelDiT's multi-view patch attention.

Kim, Lim, Han, "WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention",
arXiv:2610.16337. Reference code: https://github.com/mjmjeong/WorldRoPE (Apache-2.0, see LICENSE and
licenses/). The geometry and expected-rotary math in token_with_gaussian_splatting.py,
integration_probabilistic_rope.py, rotary.py and geometry.py are vendored unchanged; this module
only adapts the reference ``MultiheadAttention`` GMM heads and ``multiview_rope_dot_product_attention``
(paper default: ``uvd_axial`` coordinates, learned Gaussian-mixture depth supports with learned
means, fixed patch footprint, GTA-style value/output rotation) to PixelDiT's attention, so it can
REPLACE the per-view 2D RoPE of the patch blocks.

Conventions: PixelDiT passes OpenCV world-to-camera matrices (x right, y down, z forward) and pixel
intrinsics of the patch-grid image. The reference expects Blender/OpenGL world-to-camera and converts
internally with diag(1, -1, -1, 1); we pre-apply the same flip so its conversion lands back on OpenCV.
Token order is (view, row, column), the same as PixelDiT's merged-view patch sequence.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary import _logspace_frequencies
from .token_with_gaussian_splatting import _prepare_apply_fns_uvd

__all__ = ["WorldRoPE"]

_OPENGL_FLIP = (1.0, -1.0, -1.0, 1.0)


class WorldRoPE(nn.Module):
    """Per-layer WorldRoPE: Gaussian-mixture depth heads + expected-rotary multi-view attention.

    ``components`` depth hypotheses per token (paper: 4), shared across heads. The heads read the
    pre-QKV token features; weights/sigmas start uniform/1 and the means start on evenly spaced bins of
    [min_depth, max_depth) (zero weights + bias init, exactly as the reference).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        components: int = 4,
        min_depth: float = 2.0,
        max_depth: float = 20.0,
        uv_frequency_min: float = 100.0 ** (-11.0 / 12.0),
        uv_frequency_max: float = 1.0,
        depth_frequency_min: float = 2.0 * 100.0 ** (-11.0 / 12.0),
        depth_frequency_max: float = 2.0,
    ):
        super().__init__()
        head_dim = dim // num_heads
        if head_dim * num_heads != dim:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        if head_dim % 6 != 0:
            raise ValueError(f"WorldRoPE uvd_axial needs head_dim divisible by 6, got {head_dim}")
        if not 0.0 <= min_depth < max_depth:
            raise ValueError(f"invalid WorldRoPE depth range [{min_depth}, {max_depth}]")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.components, self.min_depth, self.max_depth = components, float(min_depth), float(max_depth)
        bin_size = (self.max_depth - self.min_depth) / components
        means = tuple(self.min_depth + bin_size * i for i in range(components))
        # Gaussian-mixture heads (reference initialize_gmm_heads): zero weights, mean biases on the bins.
        self.anchor_proj_weight = nn.Parameter(torch.zeros(components, dim))
        self.anchor_proj_bias = nn.Parameter(torch.zeros(components))
        self.anchor_sigma_proj_weight = nn.Parameter(torch.zeros(components, dim))
        self.anchor_sigma_proj_bias = nn.Parameter(torch.zeros(components))
        self.anchor_mean_proj_weight = nn.Parameter(torch.zeros(components, dim))
        self.anchor_mean_proj_bias = nn.Parameter(torch.tensor(means, dtype=torch.float32))
        n = head_dim // 6
        self.register_buffer("uv_axial_freqs", _logspace_frequencies(uv_frequency_min, uv_frequency_max, n),
                             persistent=False)
        self.register_buffer("depth_axial_freqs",
                             _logspace_frequencies(depth_frequency_min, depth_frequency_max, n), persistent=False)

    def predict_supports(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """tokens [B, T, C] (pre-QKV) -> mixture weights, sigmas, means, each [B, T, G] in FP32."""
        weights = F.softmax(F.linear(tokens, self.anchor_proj_weight.to(tokens.dtype),
                                     self.anchor_proj_bias.to(tokens.dtype)).float(), dim=-1)
        sigmas = torch.exp(F.linear(tokens, self.anchor_sigma_proj_weight.to(tokens.dtype),
                                    self.anchor_sigma_proj_bias.to(tokens.dtype)).float())
        means = torch.clamp(F.linear(tokens, self.anchor_mean_proj_weight.to(tokens.dtype),
                                     self.anchor_mean_proj_bias.to(tokens.dtype)).float(), min=0.0)
        return weights, sigmas, means

    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        supports: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        w2c: torch.Tensor,
        Ks: torch.Tensor,
        patches_x: int,
        patches_y: int,
        image_width: float,
        image_height: float,
    ) -> torch.Tensor:
        """q/k/v [B, H, V*P, D] (views b-major, patches row-major) -> output [B, H, V*P, D].

        ``w2c`` [B, V, 4, 4] OpenCV world-to-camera, ``Ks`` [B, V, 3, 3] pixel intrinsics of the
        (patches_x * patch, patches_y * patch) image. Each query view gets its own copy of every key and
        value, rotated by the expected WorldRoPE operator into that view (reference implementation).
        """
        batch, heads, seqlen, head_dim = q.shape
        cameras = w2c.shape[1]
        patch_num = patches_x * patches_y
        if seqlen != cameras * patch_num:
            raise ValueError(f"WorldRoPE: seqlen {seqlen} != views {cameras} x patches {patch_num}")
        weights, sigmas, means = supports
        flip = torch.tensor(_OPENGL_FLIP, device=w2c.device, dtype=torch.float32).diag()
        viewmats_gl = flip @ w2c.float()
        apply_q, apply_kv, apply_o = _prepare_apply_fns_uvd(
            head_dim=head_dim, viewmats=viewmats_gl, Ks=Ks.float(),
            patches_x=patches_x, patches_y=patches_y,
            image_width=float(image_width), image_height=float(image_height),
            group_size=1, depth_num=self.components, max_depth=self.max_depth, min_depth=self.min_depth,
            anchor_weights=weights, anchor_sigmas=sigmas, anchor_means=means,
            fixed_lateral_footprint_kv=True, coordinate_mode="uvd_axial",
            uv_axial_freqs=self.uv_axial_freqs, depth_axial_freqs=self.depth_axial_freqs,
        )
        qv = q.reshape(batch, heads, cameras, patch_num, head_dim).permute(0, 2, 1, 3, 4)
        qv = qv.reshape(batch * cameras, heads, patch_num, head_dim)
        kv_rep = lambda t: t[:, None].expand(batch, cameras, heads, seqlen, head_dim).reshape(
            batch * cameras, heads, seqlen, head_dim)
        qv = apply_q(qv)
        kr = apply_kv(kv_rep(k))
        vr = apply_kv(kv_rep(v))
        out = F.scaled_dot_product_attention(qv.to(v.dtype), kr.to(v.dtype), vr.to(v.dtype))
        out = apply_o(out)
        out = out.reshape(batch, cameras, heads, patch_num, head_dim).permute(0, 2, 1, 3, 4)
        return out.reshape(batch, heads, seqlen, head_dim).to(v.dtype)
