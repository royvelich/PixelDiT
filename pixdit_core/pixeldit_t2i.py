import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple

from .pixeldit_c2i import PatchTokenEmbedder, PixelTokenEmbedder, PiTBlock
from .prope import PropeDotProductAttention
from .modules import (
    FinalLayer,
    FeedForward,
    RMSNorm,
    TimestepConditioner,
    apply_adaln,
    apply_rotary_emb,
    precompute_freqs_cis_2d,
)


def merge_views(t: torch.Tensor, num_views: int) -> torch.Tensor:
    """``[B*V, H, N, D]`` -> ``[B, H, V*N, D]``: put every view of a sample on one token axis.

    This is what makes cross-view attention possible: after the merge a query from any view of
    sample ``b`` can see the keys of every view of sample ``b``, and of no other sample.

    Correctness rests on ONE convention -- the row axis is **b-major**, i.e. row ``r = b*V + v``,
    which is what ``rearrange('b v c h w -> (b v) c h w')`` produces. Rows ``[b*V .. b*V+V-1]``
    are then sample ``b``'s views, contiguous, so ``view(B, V, ...)`` splits them correctly.
    Building the batch as a ``cat`` of per-view batches instead would be v-major and would
    silently let sample 0 attend to sample 1's reference -- invisible at batch size 1, which is
    what we train at.

    The output token index is ``v*N + n`` (view slowest), so each view occupies one contiguous
    block. ``split_views`` is the exact inverse.
    """
    if num_views == 1:
        return t
    BV, H, N, D = t.shape
    if BV % num_views:
        raise ValueError(f"batch {BV} is not divisible by num_views {num_views}")
    B = BV // num_views
    return t.view(B, num_views, H, N, D).permute(0, 2, 1, 3, 4).reshape(B, H, num_views * N, D)


def split_views(t: torch.Tensor, num_views: int, tokens_per_view: int) -> torch.Tensor:
    """``[B, H, V*N, D]`` -> ``[B*V, H, N, D]``: the exact inverse of ``merge_views``."""
    if num_views == 1:
        return t
    B, H, VN, D = t.shape
    if VN != num_views * tokens_per_view:
        raise ValueError(f"token axis {VN} != num_views {num_views} * {tokens_per_view}")
    return (
        t.view(B, H, num_views, tokens_per_view, D)
        .permute(0, 2, 1, 3, 4)
        .reshape(B * num_views, H, tokens_per_view, D)
    )


def view_attention_sources(
    policy: str,
    query_view: int,
    num_views: int,
    isolate_refs: bool = False,
):
    """Return the image views visible to one query view.

    Wrapped-view policies use row order
    ``[render, unwrapped references..., wrapped reference]``.
    """
    all_views = list(range(num_views))
    if policy == "legacy":
        if isolate_refs and query_view > 0:
            return all_views[1:]
        return all_views
    if num_views < 3:
        raise ValueError(
            f"view attention policy {policy!r} requires a wrapped third view"
        )
    reference_views = list(range(1, num_views - 1))
    wrapped_view = num_views - 1
    if policy == "joint":
        return all_views
    if policy == "dual_restore":
        if query_view == 0:
            return [0] + reference_views
        if query_view == wrapped_view:
            return reference_views + [wrapped_view]
        return reference_views
    if policy == "render_all":
        if query_view == 0:
            return all_views
        if query_view == wrapped_view:
            return reference_views + [wrapped_view]
        return reference_views
    raise ValueError(f"unknown view attention policy {policy!r}")


def apply_view_attention_policy(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    num_views: int,
    tokens_per_view: int,
    policy: str,
    view_valid_mask: torch.Tensor = None,
    isolate_refs: bool = False,
) -> torch.Tensor:
    """Run image-only SDPA with directional per-view visibility.

    ``view_valid_mask`` is ``[B,V,L]`` and masks invalid warped patches as
    both keys and query outputs without materializing a quadratic mask.
    """
    batch, _, sequence, _ = query.shape
    expected = num_views * tokens_per_view
    if sequence != expected or key.shape[2] != expected or value.shape[2] != expected:
        raise ValueError(
            f"view attention sequence must be V*L={expected}, got "
            f"{sequence}, {key.shape[2]}, {value.shape[2]}"
        )
    if view_valid_mask is not None:
        expected_mask = (batch, num_views, tokens_per_view)
        if tuple(view_valid_mask.shape) != expected_mask:
            raise ValueError(
                f"view_valid_mask must be {expected_mask}, got "
                f"{tuple(view_valid_mask.shape)}"
            )
        view_valid_mask = view_valid_mask.to(device=query.device, dtype=torch.bool)

    outputs = []
    for query_view in range(num_views):
        query_start = query_view * tokens_per_view
        query_end = query_start + tokens_per_view
        sources = view_attention_sources(
            policy,
            query_view,
            num_views,
            isolate_refs=isolate_refs,
        )
        key_parts = [
            key[
                :,
                :,
                source * tokens_per_view:(source + 1) * tokens_per_view,
            ]
            for source in sources
        ]
        value_parts = [
            value[
                :,
                :,
                source * tokens_per_view:(source + 1) * tokens_per_view,
            ]
            for source in sources
        ]
        attention_mask = None
        if view_valid_mask is not None:
            key_valid = torch.cat(
                [view_valid_mask[:, source] for source in sources],
                dim=1,
            )
            attention_mask = key_valid[:, None, None, :]
        output = F.scaled_dot_product_attention(
            query[:, :, query_start:query_end],
            torch.cat(key_parts, dim=2),
            torch.cat(value_parts, dim=2),
            dropout_p=0.0,
            attn_mask=attention_mask,
        )
        if view_valid_mask is not None:
            output = output * view_valid_mask[
                :, query_view, None, :, None
            ].to(output.dtype)
        outputs.append(output)
    return torch.cat(outputs, dim=2)


class PatchGeometryEmbedder(nn.Module):
    """Project per-patch camera/depth features into the image-token space.

    The final projection is zero-initialized, so enabling the module leaves the
    pretrained PixelDiT function exactly unchanged at step zero.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout_probability: float = 0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.dropout_probability = float(dropout_probability)
        self.proj_in = nn.Linear(self.input_dim, int(hidden_dim))
        self.proj_out = nn.Linear(int(hidden_dim), int(output_dim))
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, geometry: torch.Tensor, num_views: int) -> torch.Tensor:
        if geometry.dim() != 3 or geometry.shape[-1] != self.input_dim:
            raise ValueError(
                "patch geometry must be [B*V,L,F] with "
                f"F={self.input_dim}, got {tuple(geometry.shape)}"
            )
        if geometry.shape[0] % num_views:
            raise ValueError(
                f"patch geometry rows {geometry.shape[0]} are not divisible by "
                f"num_views={num_views}"
            )
        if self.training and self.dropout_probability > 0:
            samples = geometry.shape[0] // num_views
            keep = (
                torch.rand(
                    samples, 1, 1, 1, device=geometry.device
                )
                >= self.dropout_probability
            )
            geometry = (
                geometry.view(samples, num_views, *geometry.shape[1:])
                * keep.to(geometry.dtype)
            ).reshape_as(geometry)
        return self.proj_out(F.silu(self.proj_in(geometry)))


def align_reference_features(
    features: torch.Tensor,
    indices: torch.Tensor,
    valid: torch.Tensor,
    support: torch.Tensor,
):
    """Place reference features on the render token grid with support-weighted aggregation.

    ``features`` is ``[B,K,L,*F]`` (reference token axis ``L`` is dim 2, any trailing feature
    shape), ``indices/valid/support`` are the GS-depth patch correspondence tensors
    ``[B,K,L,S]``: for render token ``l`` slot ``s`` of reference ``k``, ``indices`` names the
    source token, ``valid`` says the slot is in bounds around a supported centre, and ``support``
    is the number of z-buffered, target-depth-consistent pixel votes.

    Every (k,s) candidate is weighted by its vote count, so the result is a convex combination of
    source tokens -- never a hard whole-token transplant. ``coverage[b,l]`` is True iff some
    candidate has ``valid`` and positive support; uncovered tokens get exactly zero features.
    Returns ``(aligned [B,L,*F] float32, coverage [B,L] bool)``.
    """
    if features.dim() < 4:
        raise ValueError(f"features must be [B,K,L,...], got {tuple(features.shape)}")
    batch, refs, tokens = features.shape[:3]
    if indices.shape != valid.shape or indices.shape != support.shape:
        raise ValueError("indices, valid and support must share one [B,K,L,S] shape")
    if tuple(indices.shape[:3]) != (batch, refs, tokens):
        raise ValueError(
            f"correspondence {tuple(indices.shape)} does not match features {tuple(features.shape)}"
        )
    if indices.numel() and (indices.min() < 0 or indices.max() >= tokens):
        raise ValueError("correspondence indices fall outside the reference token grid")
    feature_shape = features.shape[3:]
    flat = features.reshape(batch, refs, tokens, -1).float()
    width = flat.shape[-1]
    weights = (support.float() * valid.to(torch.float32)).clamp_min(0.0)
    weights = weights.to(device=flat.device)
    indices = indices.to(device=flat.device, dtype=torch.long)
    total = weights.sum(dim=(1, 3))
    coverage = total > 0
    accumulated = flat.new_zeros(batch, tokens, width)
    # Loop over (k,s) instead of materialising [B,K,L,S,F]: the gathered tensors are large and
    # autograd only needs the integer indices to route gradients back.
    for k in range(refs):
        for slot in range(indices.shape[-1]):
            gathered = torch.gather(
                flat[:, k],
                1,
                indices[:, k, :, slot, None].expand(-1, -1, width),
            )
            accumulated = accumulated + gathered * weights[:, k, :, slot, None]
    aligned = accumulated / total.clamp_min(1e-12)[..., None]
    aligned = torch.where(coverage[..., None], aligned, torch.zeros_like(aligned))
    return aligned.reshape(batch, tokens, *feature_shape), coverage


class PatchGridReferenceFusion(nn.Module):
    """Align reference states after a patch block, then fuse only the render grid.

    The GS correspondence first maps reference tokens onto the target/render patch
    grid.  An optional target-grid ``k x k`` aggregation then lets each render cell
    use nearby aligned cells.  This neighborhood is deliberately separate from the
    source-grid candidate neighborhood stored in the correspondence tensor.
    """

    NEIGHBORHOOD_MODES = {"center", "best_support", "support_mean"}
    FUSION_MODES = {"transplant", "residual", "gated_residual", "pool"}

    def __init__(
        self,
        hidden_size: int,
        neighborhood: int = 1,
        neighborhood_mode: str = "center",
        fusion_mode: str = "transplant",
        gate_hidden_dim: int = 128,
        detach_reference: bool = False,
    ):
        super().__init__()
        if neighborhood < 1 or neighborhood % 2 == 0:
            raise ValueError("patch-grid neighborhood must be a positive odd integer")
        if neighborhood_mode not in self.NEIGHBORHOOD_MODES:
            raise ValueError(
                "patch-grid neighborhood mode must be "
                f"{'|'.join(sorted(self.NEIGHBORHOOD_MODES))}, got "
                f"{neighborhood_mode!r}"
            )
        if fusion_mode not in self.FUSION_MODES:
            raise ValueError(
                "patch-grid fusion mode must be "
                f"{'|'.join(sorted(self.FUSION_MODES))}, got {fusion_mode!r}"
            )
        if gate_hidden_dim < 1:
            raise ValueError("patch-grid gate_hidden_dim must be >= 1")
        self.hidden_size = int(hidden_size)
        self.neighborhood = int(neighborhood)
        self.neighborhood_mode = neighborhood_mode
        self.fusion_mode = fusion_mode
        self.detach_reference = bool(detach_reference)
        self.last_diagnostics = None

        self.render_norm = None
        self.reference_norm = None
        self.reference_projection = None
        self.gate_mlp = None
        if self.fusion_mode == "gated_residual":
            self.render_norm = RMSNorm(self.hidden_size)
            self.reference_norm = RMSNorm(self.hidden_size)
            self.reference_projection = nn.Linear(
                self.hidden_size, self.hidden_size, bias=False
            )
            self.gate_mlp = nn.Sequential(
                nn.Linear(2 * self.hidden_size + 1, int(gate_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(gate_hidden_dim), 1),
            )
            # The pretrained model is exactly unchanged at step zero. The
            # projection receives a gradient immediately (the initial gate is
            # 0.5); gate parameters begin learning after the projection moves.
            nn.init.zeros_(self.reference_projection.weight)
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)

    @staticmethod
    def _prepare(
        tensor: torch.Tensor,
        *,
        samples: int,
        num_refs: int,
        token_count: int,
        name: str,
    ) -> torch.Tensor:
        if tensor.dim() != 4:
            raise ValueError(f"{name} must be [B,K,L,S], got {tuple(tensor.shape)}")
        if tensor.shape[1] != num_refs or tensor.shape[2] != token_count:
            raise ValueError(
                f"{name} expected [B,{num_refs},{token_count},S], got "
                f"{tuple(tensor.shape)}"
            )
        if samples % tensor.shape[0]:
            raise ValueError(
                f"{name} batch {tensor.shape[0]} does not divide model samples {samples}"
            )
        if tensor.shape[0] != samples:
            tensor = tensor.repeat(samples // tensor.shape[0], 1, 1, 1)
        return tensor

    def _aggregate_target_neighborhood(
        self,
        aligned: torch.Tensor,
        aligned_support: torch.Tensor,
        grid_height: int,
        grid_width: int,
    ):
        samples, token_count, hidden_size = aligned.shape
        if token_count != grid_height * grid_width:
            raise ValueError(
                f"patch-grid token count {token_count} != "
                f"{grid_height} * {grid_width}"
            )
        if self.neighborhood_mode == "center" or self.neighborhood == 1:
            return aligned, aligned_support, None

        kernel = self.neighborhood
        feature_windows = F.unfold(
            aligned.transpose(1, 2).reshape(
                samples, hidden_size, grid_height, grid_width
            ),
            kernel_size=kernel,
            padding=kernel // 2,
        )
        feature_windows = feature_windows.view(
            samples, hidden_size, kernel * kernel, token_count
        ).permute(0, 3, 2, 1)
        support_windows = F.unfold(
            aligned_support.reshape(
                samples, 1, grid_height, grid_width
            ),
            kernel_size=kernel,
            padding=kernel // 2,
        ).transpose(1, 2)

        if self.neighborhood_mode == "best_support":
            candidate_support, selected_slot = support_windows.max(dim=-1)
            candidate = torch.gather(
                feature_windows,
                2,
                selected_slot[..., None, None].expand(
                    -1, -1, 1, hidden_size
                ),
            ).squeeze(2)
            candidate = torch.where(
                candidate_support[..., None] > 0,
                candidate,
                torch.zeros_like(candidate),
            )
            return candidate, candidate_support, selected_slot

        candidate_support = support_windows.sum(dim=-1)
        candidate = (
            feature_windows * support_windows[..., None]
        ).sum(dim=2) / candidate_support.clamp_min(1e-12)[..., None]
        candidate = torch.where(
            candidate_support[..., None] > 0,
            candidate,
            torch.zeros_like(candidate),
        )
        return candidate, candidate_support, None

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        indices: torch.Tensor,
        valid: torch.Tensor,
        support: torch.Tensor,
        num_views: int,
        grid_height: int,
        grid_width: int,
    ) -> torch.Tensor:
        if num_views < 2:
            raise ValueError("patch-grid fusion requires at least one reference view")
        if tokens.dim() != 3 or tokens.shape[0] % num_views:
            raise ValueError(
                f"tokens must be [B*V,L,D] divisible by V={num_views}"
            )
        samples = tokens.shape[0] // num_views
        num_refs = num_views - 1
        token_count, hidden_size = tokens.shape[1:]
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"patch-grid token width {hidden_size} != configured {self.hidden_size}"
            )
        indices = self._prepare(
            indices,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_indices",
        ).to(device=tokens.device, dtype=torch.long)
        valid = self._prepare(
            valid,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_valid",
        ).to(device=tokens.device, dtype=torch.bool)
        support = self._prepare(
            support,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_support",
        ).to(device=tokens.device)

        views = tokens.view(samples, num_views, token_count, hidden_size)
        render = views[:, 0]
        references = views[:, 1:]
        if self.detach_reference:
            references = references.detach()
        aligned, aligned_coverage = align_reference_features(
            references, indices, valid, support
        )
        aligned = aligned.to(dtype=tokens.dtype)
        aligned_support = (
            support.float() * valid.to(torch.float32)
        ).sum(dim=(1, 3))
        aligned_support = torch.where(
            aligned_coverage, aligned_support, torch.zeros_like(aligned_support)
        )
        candidate, candidate_support, selected_slot = (
            self._aggregate_target_neighborhood(
                aligned,
                aligned_support,
                grid_height,
                grid_width,
            )
        )
        candidate = candidate.to(dtype=tokens.dtype)
        candidate_valid = candidate_support > 0
        valid_mask = candidate_valid[..., None]
        gate = None

        if self.fusion_mode == "transplant":
            fused = torch.where(valid_mask, candidate, render)
        elif self.fusion_mode == "residual":
            fused = torch.where(valid_mask, render + candidate, render)
        elif self.fusion_mode == "pool":
            fused = torch.where(valid_mask, 0.5 * (render + candidate), render)
        else:
            confidence = torch.log1p(candidate_support)
            confidence = confidence / confidence.amax(
                dim=1, keepdim=True
            ).clamp_min(1e-12)
            gate = torch.sigmoid(
                self.gate_mlp(
                    torch.cat(
                        [
                            self.render_norm(render),
                            self.reference_norm(candidate),
                            confidence[..., None].to(tokens.dtype),
                        ],
                        dim=-1,
                    )
                )
            )
            update = self.reference_projection(
                self.reference_norm(candidate)
            )
            fused = render + valid_mask.to(tokens.dtype) * gate * update

        output = views.clone()
        output[:, 0] = fused
        self.last_diagnostics = {
            "aligned_coverage": aligned_coverage.detach().view(
                samples, grid_height, grid_width
            ),
            "aligned_support": aligned_support.detach().view(
                samples, grid_height, grid_width
            ),
            "candidate_coverage": candidate_valid.detach().view(
                samples, grid_height, grid_width
            ),
            "candidate_support": candidate_support.detach().view(
                samples, grid_height, grid_width
            ),
            "gate": (
                gate.detach().view(samples, grid_height, grid_width)
                if gate is not None
                else None
            ),
            "selected_slot": (
                selected_slot.detach().view(
                    samples, grid_height, grid_width
                )
                if selected_slot is not None
                else None
            ),
            "reference_projection_weight_norm": (
                self.reference_projection.weight.detach().float().norm()
                if self.reference_projection is not None
                else None
            ),
            "gate_output_weight_norm": (
                self.gate_mlp[-1].weight.detach().float().norm()
                if self.gate_mlp is not None
                else None
            ),
            "gate_output_bias_mean": (
                self.gate_mlp[-1].bias.detach().float().mean()
                if self.gate_mlp is not None
                else None
            ),
        }
        return output.reshape_as(tokens)


class PatchCorrespondenceFusion(nn.Module):
    """Fuse reference patch embeddings into render-aligned patch tokens.

    The input rows remain b-major ``[render, ref0, ...]`` for compatibility
    with the existing restoration runtime. Only render rows are replaced.
    """

    MODES = {"joint_mean", "joint_sum", "joint_max", "residual_mean"}

    def __init__(
        self,
        hidden_size: int,
        mode: str = "residual_mean",
        weighting: str = "support",
        include_render: bool = True,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unsupported patch correspondence fusion {mode!r}")
        if weighting not in {"uniform", "support"}:
            raise ValueError(
                f"patch correspondence weighting must be uniform|support, got {weighting!r}"
            )
        if mode == "residual_mean" and not include_render:
            raise ValueError("residual_mean always includes the render token")
        self.mode = mode
        self.weighting = weighting
        self.include_render = bool(include_render)
        self.residual_projection = (
            nn.Linear(hidden_size, hidden_size, bias=False)
            if mode == "residual_mean"
            else None
        )
        if self.residual_projection is not None:
            # Exact pretrained identity at step zero, with nonzero gradients to
            # the projection weights on the first optimization step.
            nn.init.zeros_(self.residual_projection.weight)

    @staticmethod
    def _prepare(
        tensor: torch.Tensor,
        *,
        samples: int,
        num_refs: int,
        token_count: int,
        name: str,
    ) -> torch.Tensor:
        if tensor.dim() != 4:
            raise ValueError(
                f"{name} must be [B,K,L,S], got {tuple(tensor.shape)}"
            )
        if tensor.shape[1] != num_refs or tensor.shape[2] != token_count:
            raise ValueError(
                f"{name} expected [B,{num_refs},{token_count},S], got "
                f"{tuple(tensor.shape)}"
            )
        if samples % tensor.shape[0]:
            raise ValueError(
                f"{name} batch {tensor.shape[0]} does not divide model samples {samples}"
            )
        if tensor.shape[0] != samples:
            tensor = tensor.repeat(samples // tensor.shape[0], 1, 1, 1)
        return tensor

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        indices: torch.Tensor,
        valid: torch.Tensor,
        support: torch.Tensor,
        num_views: int,
    ) -> torch.Tensor:
        if num_views < 2:
            raise ValueError("patch correspondence fusion requires references")
        if tokens.dim() != 3 or tokens.shape[0] % num_views:
            raise ValueError(
                f"tokens must be [B*V,L,D] divisible by V={num_views}"
            )
        samples = tokens.shape[0] // num_views
        num_refs = num_views - 1
        token_count, hidden_size = tokens.shape[1:]
        indices = self._prepare(
            indices,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_indices",
        ).to(device=tokens.device, dtype=torch.long)
        valid = self._prepare(
            valid,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_valid",
        ).to(device=tokens.device, dtype=torch.bool)
        support = self._prepare(
            support,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_support",
        ).to(device=tokens.device, dtype=tokens.dtype)

        views = tokens.view(samples, num_views, token_count, hidden_size)
        render = views[:, 0]
        refs = views[:, 1:]
        slots = indices.shape[-1]
        refs_flat = refs.reshape(samples * num_refs, token_count, hidden_size)
        gather_index = indices.reshape(samples * num_refs, token_count * slots)
        gathered = torch.gather(
            refs_flat,
            1,
            gather_index[..., None].expand(-1, -1, hidden_size),
        ).view(samples, num_refs, token_count, slots, hidden_size)
        candidate_valid = valid[..., None]
        has_reference = valid.any(dim=(1, 3))

        if self.mode == "residual_mean":
            weights = (
                support
                if self.weighting == "support"
                else valid.to(tokens.dtype)
            )
            weights = weights * valid.to(weights.dtype)
            denominator = weights.sum(dim=(1, 3)).clamp_min(1e-6)
            pooled = (
                gathered * weights[..., None]
            ).sum(dim=(1, 3)) / denominator[..., None]
            fused = render + self.residual_projection(pooled)
        elif self.mode in {"joint_mean", "joint_sum"}:
            reference_sum = torch.where(
                candidate_valid, gathered, torch.zeros_like(gathered)
            ).sum(dim=(1, 3))
            reference_count = valid.sum(dim=(1, 3)).to(tokens.dtype)
            if self.include_render:
                fused = render + reference_sum
                count = reference_count + 1
            else:
                fused = reference_sum
                count = reference_count
            if self.mode == "joint_mean":
                fused = fused / count.clamp_min(1)[..., None]
        else:
            masked = torch.where(
                candidate_valid,
                gathered,
                torch.full_like(gathered, -float("inf")),
            )
            reference_max = masked.amax(dim=(1, 3))
            fused = (
                torch.maximum(render, reference_max)
                if self.include_render
                else reference_max
            )

        fused = torch.where(has_reference[..., None], fused, render)
        output = views.clone()
        output[:, 0] = fused
        return output.reshape_as(tokens)


class MMDiTJointAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv_x = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_y = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.q_norm_x = RMSNorm(self.head_dim)
        self.k_norm_x = RMSNorm(self.head_dim)
        self.q_norm_y = RMSNorm(self.head_dim)
        self.k_norm_y = RMSNorm(self.head_dim)

        self.proj_x = nn.Linear(dim, dim)
        self.proj_y = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop_x = nn.Dropout(proj_drop)
        self.proj_drop_y = nn.Dropout(proj_drop)

    def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            pos_img: torch.Tensor,
            pos_txt: torch.Tensor = None,
            attn_mask: torch.Tensor = None,
            num_views: int = 1,
            joint_views: bool = True,
            isolate_refs: bool = False,
            view_attention_policy: str = "legacy",
            view_valid_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # y is None when the text stream is disabled: the attention then runs single-stream over
        # the image tokens alone. Everything text-shaped below is skipped rather than fed zeros, so
        # no text weight is touched and none of its compute is paid.
        #
        # With text present: image tokens arrive at B*V (one row per view) while the TEXT stream
        # stays at B, shared across a sample's views. Merging text as well would duplicate it V
        # times and let the copies diverge, so only the image slice joins the cross-view token axis.
        B, Nx, C = x.shape
        text_on = y is not None
        By = B // num_views
        if text_on:
            By, Ny, Cy = y.shape
            assert C == Cy, "x and y must share the channel dim"
            assert B == By * num_views, (
                f"image batch {B} must be text batch {By} * num_views {num_views}"
            )

        qkv_x = self.qkv_x(x).reshape(B, Nx, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qx, kx, vx = qkv_x[0], qkv_x[1], qkv_x[2]
        qx = self.q_norm_x(qx)
        kx = self.k_norm_x(kx)

        # Note the batch: image tokens are at B (== B*V), text at By. Using B here would be a
        # shape error at V>1 and a silent no-op at V=1.
        if text_on:
            qkv_y = self.qkv_y(y).reshape(By, Ny, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
            qy, ky, vy = qkv_y[0], qkv_y[1], qkv_y[2]
            qy = self.q_norm_y(qy)
            ky = self.k_norm_y(ky)

        qx, kx = apply_rotary_emb(qx, kx, freqs_cis=pos_img)
        if text_on and pos_txt is not None:
            qy, ky = apply_rotary_emb(qy, ky, freqs_cis=pos_txt)

        qx = qx.transpose(1, 2)
        kx = kx.transpose(1, 2)
        vx = vx.transpose(1, 2)

        if text_on:
            qy = qy.transpose(1, 2)
            ky = ky.transpose(1, 2)
            vy = vy.transpose(1, 2)

        if joint_views:
            # Merge AFTER RoPE: every view shares the same H_s x W_s grid, so each view must get
            # the same positional phase. Merging first would be identical here, but doing it last
            # keeps the invariant obvious.
            qx = merge_views(qx, num_views)
            kx = merge_views(kx, num_views)
            vx = merge_views(vx, num_views)
            if text_on:
                q_joint = torch.cat([qy, qx], dim=2)
                k_joint = torch.cat([ky, kx], dim=2)
                v_joint = torch.cat([vy, vx], dim=2)
            else:
                q_joint, k_joint, v_joint = qx, kx, vx
        else:
            # Embedding-level correspondence fusion has already injected references into the
            # render tokens. Keep subsequent image attention independent per view so unrestricted
            # cross-view softmax cannot reintroduce the alignment/competition problem. Text stays
            # sample-level; repeat the same normalized text keys/values for each image row and
            # retain only the render row's updated text stream for the next block.
            if text_on:
                qy_rows = qy.repeat_interleave(num_views, dim=0)
                ky_rows = ky.repeat_interleave(num_views, dim=0)
                vy_rows = vy.repeat_interleave(num_views, dim=0)
                q_joint = torch.cat([qy_rows, qx], dim=2)
                k_joint = torch.cat([ky_rows, kx], dim=2)
                v_joint = torch.cat([vy_rows, vx], dim=2)
            else:
                q_joint, k_joint, v_joint = qx, kx, vx

        n_txt = Ny if text_on else 0
        if view_attention_policy != "legacy":
            if text_on:
                raise ValueError(
                    "non-legacy view attention policies are image-only"
                )
            if not joint_views:
                raise ValueError(
                    "directional view attention requires merged views"
                )
            out_joint = apply_view_attention_policy(
                q_joint,
                k_joint,
                v_joint,
                num_views=num_views,
                tokens_per_view=Nx,
                policy=view_attention_policy,
                view_valid_mask=view_valid_mask,
                isolate_refs=isolate_refs,
            )
        elif isolate_refs and num_views > 1:
            if not joint_views:
                raise NotImplementedError("reference isolation needs merged views")
            # Directional isolation. Token axis is [text | render | ref_1 .. ref_K]. Text and
            # render queries see every key (render may USE references); reference queries see
            # reference keys only, so no render- or text-derived information (text is updated
            # from render tokens) can enter a reference token. Two SDPA calls instead of a
            # [Q,K] boolean mask keeps the fused kernels and costs no mask memory.
            #
            # ``attn_mask`` here follows torch SDPA semantics (True = may attend), shaped
            # [B_txt,1,1,n_txt + V*L] over the KEY axis. The open call takes it whole; the
            # reference-only call takes the slice over reference keys, so a text padding mask
            # applies to the open queries and an (always-attendable) image slice to the rest.
            split = n_txt + Nx
            mask_open = attn_mask
            mask_refs = attn_mask[..., split:] if attn_mask is not None else None
            out_open = F.scaled_dot_product_attention(
                q_joint[:, :, :split], k_joint, v_joint, dropout_p=0.0, attn_mask=mask_open
            )
            out_refs = F.scaled_dot_product_attention(
                q_joint[:, :, split:],
                k_joint[:, :, split:],
                v_joint[:, :, split:],
                dropout_p=0.0,
                attn_mask=mask_refs,
            )
            out_joint = torch.cat([out_open, out_refs], dim=2)
        else:
            out_joint = F.scaled_dot_product_attention(q_joint, k_joint, v_joint, dropout_p=0.0, attn_mask=attn_mask)
        out_x = out_joint[:, :, n_txt:, :]
        if joint_views:
            out_x = split_views(out_x, num_views, Nx)
        out_x = out_x.transpose(1, 2).reshape(B, Nx, C)
        out_x = self.proj_drop_x(self.proj_x(out_x))

        if not text_on:
            return out_x, None
        out_y = out_joint[:, :, :Ny, :].transpose(1, 2).reshape(
            B if not joint_views else By, Ny, C
        )
        if not joint_views:
            out_y = out_y.view(By, num_views, Ny, C)[:, 0]
        out_y = self.proj_drop_y(self.proj_y(out_y))
        return out_x, out_y


class PatchPropeAttention(nn.Module):
    """Camera-relative sidecar attention over patch-level image tokens only.

    The pretrained 2D-RoPE image/text attention runs first and remains unchanged.
    This module has separate weights, and its output projection starts at zero so
    enabling it is an exact no-op before training.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        freq_base: float = 100.0,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim % 8:
            raise ValueError(
                "PRoPE attention head width must be divisible by 8, got "
                f"{self.head_dim}"
            )
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.prope = PropeDotProductAttention(
            self.head_dim,
            freq_base=freq_base,
        )
        self.proj = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        num_views: int,
        prope_w2cs: torch.Tensor,
        prope_intrinsics: torch.Tensor,
        grid_height: int,
        grid_width: int,
        isolate_refs: bool = False,
        view_attention_policy: str = "legacy",
        view_valid_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        rows, tokens_per_view, channels = x.shape
        if num_views < 2:
            raise ValueError(
                "patch PRoPE attention requires at least one reference view"
            )
        if rows % num_views:
            raise ValueError(
                f"image rows {rows} are not divisible by num_views={num_views}"
            )
        if tokens_per_view != grid_height * grid_width:
            raise ValueError(
                f"patch token count {tokens_per_view} != "
                f"grid {grid_height}x{grid_width}"
            )
        batch = rows // num_views
        if tuple(prope_w2cs.shape) != (batch, num_views, 4, 4):
            raise ValueError(
                "PRoPE w2cs must be "
                f"{(batch, num_views, 4, 4)}, got {tuple(prope_w2cs.shape)}"
            )
        if tuple(prope_intrinsics.shape) != (batch, num_views, 3, 3):
            raise ValueError(
                "PRoPE intrinsics must be "
                f"{(batch, num_views, 3, 3)}, got "
                f"{tuple(prope_intrinsics.shape)}"
            )

        qkv = self.qkv(x).reshape(
            rows,
            tokens_per_view,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        query = merge_views(self.q_norm(query), num_views)
        key = merge_views(self.k_norm(key), num_views)
        value = merge_views(value, num_views)

        self.prope.update_coeffs(grid_width, grid_height, x.device)
        self.prope.prepare(prope_w2cs, prope_intrinsics)
        query_pose = self.prope.apply_to_q(query).to(query.dtype)
        key_pose = self.prope.apply_to_kv(key).to(key.dtype)
        value_pose = self.prope.apply_to_kv(value).to(value.dtype)

        if view_attention_policy != "legacy":
            output = apply_view_attention_policy(
                query_pose,
                key_pose,
                value_pose,
                num_views=num_views,
                tokens_per_view=tokens_per_view,
                policy=view_attention_policy,
                view_valid_mask=view_valid_mask,
                isolate_refs=isolate_refs,
            )
        elif isolate_refs:
            # View-major tokens are [render | ref_1 | ...]. Render queries may
            # use every view; reference queries remain reference-only.
            split = tokens_per_view
            render_output = F.scaled_dot_product_attention(
                query_pose[:, :, :split],
                key_pose,
                value_pose,
                dropout_p=0.0,
            )
            reference_output = F.scaled_dot_product_attention(
                query_pose[:, :, split:],
                key_pose[:, :, split:],
                value_pose[:, :, split:],
                dropout_p=0.0,
            )
            output = torch.cat([render_output, reference_output], dim=2)
        else:
            output = F.scaled_dot_product_attention(
                query_pose,
                key_pose,
                value_pose,
                dropout_p=0.0,
            )

        output = self.prope.apply_to_output(output).to(value.dtype)
        output = split_views(output, num_views, tokens_per_view)
        output = output.transpose(1, 2).reshape(
            rows, tokens_per_view, channels
        )
        return self.proj(output)


class MMDiTBlockT2I(nn.Module):
    def __init__(
        self,
        hidden_size,
        groups,
        mlp_ratio=4.0,
        adaLN_modulation_img=None,
        adaLN_modulation_txt=None,
        patch_prope_attention=False,
        prope_freq_base=100.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.groups = groups
        self.head_dim = hidden_size // groups

        self.norm_x1 = RMSNorm(hidden_size, eps=1e-6)
        self.norm_y1 = RMSNorm(hidden_size, eps=1e-6)

        self.attn = MMDiTJointAttention(hidden_size, num_heads=groups, qkv_bias=False)
        self.patch_prope_norm = None
        self.patch_prope_attention = None
        if patch_prope_attention:
            self.patch_prope_norm = RMSNorm(hidden_size, eps=1e-6)
            self.patch_prope_attention = PatchPropeAttention(
                hidden_size,
                num_heads=groups,
                qkv_bias=False,
                freq_base=prope_freq_base,
            )

        self.norm_x2 = RMSNorm(hidden_size, eps=1e-6)
        self.norm_y2 = RMSNorm(hidden_size, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp_x = FeedForward(hidden_size, mlp_hidden_dim)
        self.mlp_y = FeedForward(hidden_size, mlp_hidden_dim)

        self.adaLN_modulation_img = adaLN_modulation_img if adaLN_modulation_img is not None else nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        self.adaLN_modulation_txt = adaLN_modulation_txt if adaLN_modulation_txt is not None else nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(
        self,
        x,
        y,
        c,
        pos_img,
        pos_txt=None,
        attn_mask=None,
        num_views=1,
        joint_views=True,
        isolate_refs=False,
        view_attention_policy="legacy",
        view_valid_mask=None,
        prope_w2cs=None,
        prope_intrinsics=None,
        grid_height=None,
        grid_width=None,
    ):
        # `c` is per IMAGE row, i.e. at B*V. The text stream is at B, so its modulation must be
        # fed the render rows only: b-major rows mean sample b's render is row b*V, which is
        # exactly `c[::num_views]`. A no-op at num_views=1.
        text_on = y is not None
        shift_msa_x, scale_msa_x, gate_msa_x, shift_mlp_x, scale_mlp_x, gate_mlp_x = self.adaLN_modulation_img(c).chunk(6, dim=-1)
        if text_on:
            c_txt = c if num_views == 1 else c[::num_views]
            shift_msa_y, scale_msa_y, gate_msa_y, shift_mlp_y, scale_mlp_y, gate_mlp_y = self.adaLN_modulation_txt(c_txt).chunk(6, dim=-1)

        x_norm = apply_adaln(self.norm_x1(x), shift_msa_x, scale_msa_x)
        y_norm = apply_adaln(self.norm_y1(y), shift_msa_y, scale_msa_y) if text_on else None
        attn_x, attn_y = self.attn(
            x_norm,
            y_norm,
            pos_img,
            pos_txt,
            attn_mask,
            num_views,
            joint_views,
            isolate_refs,
            view_attention_policy,
            view_valid_mask,
        )
        x = x + gate_msa_x * attn_x
        if self.patch_prope_attention is not None:
            if not joint_views:
                raise ValueError(
                    "patch PRoPE attention requires joint render/reference views"
                )
            if prope_w2cs is None or prope_intrinsics is None:
                raise ValueError(
                    "patch PRoPE attention requires calibrated w2cs and "
                    "intrinsics"
                )
            x = x + self.patch_prope_attention(
                self.patch_prope_norm(x),
                num_views,
                prope_w2cs,
                prope_intrinsics,
                grid_height,
                grid_width,
                isolate_refs=isolate_refs,
                view_attention_policy=view_attention_policy,
                view_valid_mask=view_valid_mask,
            )
        x = x + gate_mlp_x * self.mlp_x(apply_adaln(self.norm_x2(x), shift_mlp_x, scale_mlp_x))
        if not text_on:
            return x, None

        y = y + gate_msa_y * attn_y
        y = y + gate_mlp_y * self.mlp_y(apply_adaln(self.norm_y2(y), shift_mlp_y, scale_mlp_y))
        return x, y


class PixDiT_T2I(nn.Module):
    def __init__(
        self,
        in_channels=3,
        num_groups=16,
        hidden_size=1152,
        pixel_hidden_size=64,
        pixel_attn_hidden_size=None,
        pixel_num_groups=None,
        patch_depth=26,
        pixel_depth=2,
        num_text_blocks=4,
        patch_size=16,
        txt_embed_dim=4096,
        txt_max_length=1024,
        use_text_rope: bool = True,
        text_rope_theta: float = 10000.0,
        repa_encoder_index: int = -1,
        use_pixel_abs_pos: bool = True,
        pit_adaln_post_modulation: bool = False,
        patch_geometry_enabled: bool = False,
        patch_geometry_input_dim: int = 11,
        patch_geometry_hidden_dim: int = 256,
        patch_geometry_dropout: float = 0.0,
        patch_correspondence_enabled: bool = False,
        patch_correspondence_fusion: str = "residual_mean",
        patch_correspondence_weighting: str = "support",
        patch_correspondence_include_render: bool = True,
        patch_grid_fusion_enabled: bool = False,
        patch_grid_fusion_block: int = 14,
        patch_grid_fusion_neighborhood: int = 1,
        patch_grid_fusion_neighborhood_mode: str = "center",
        patch_grid_fusion_mode: str = "transplant",
        patch_grid_fusion_gate_hidden_dim: int = 128,
        patch_grid_fusion_detach_reference: bool = False,
        patch_grid_fusion_isolate_reference: bool = True,
        patch_prope_attention_enabled: bool = False,
        prope_freq_base: float = 100.0,
        wrapped_reference_view_enabled: bool = False,
        wrapped_reference_patch_valid_fraction: float = 0.5,
        view_attention_policy: str = "legacy",
        ref_output_enabled: bool = False,
        depth_channel_enabled: bool = False,
        depth_channel_dim: int = 1,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_groups = int(num_groups)
        self.patch_depth = int(patch_depth)
        self.pixel_depth = int(pixel_depth)
        self.num_text_blocks = int(num_text_blocks)
        self.patch_size = int(patch_size)
        self.pixel_hidden_size = int(pixel_hidden_size)
        self.txt_embed_dim = int(txt_embed_dim)
        self.txt_max_length = int(txt_max_length)
        self.use_text_rope = bool(use_text_rope)
        self.text_rope_theta = float(text_rope_theta)
        self.repa_encoder_index = int(repa_encoder_index)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.pit_adaln_post_modulation = bool(pit_adaln_post_modulation)
        self.patch_geometry_enabled = bool(patch_geometry_enabled)
        self.patch_correspondence_enabled = bool(
            patch_correspondence_enabled
        )
        self.patch_grid_fusion_enabled = bool(patch_grid_fusion_enabled)
        self.patch_grid_fusion_block = int(patch_grid_fusion_block)
        self.patch_grid_fusion_isolate_reference = bool(
            patch_grid_fusion_isolate_reference
        )
        self.patch_prope_attention_enabled = bool(
            patch_prope_attention_enabled
        )
        self.prope_freq_base = float(prope_freq_base)
        self.wrapped_reference_view_enabled = bool(
            wrapped_reference_view_enabled
        )
        self.wrapped_reference_patch_valid_fraction = float(
            wrapped_reference_patch_valid_fraction
        )
        self.view_attention_policy = str(view_attention_policy)
        # Reference-output auxiliary mode: reference tokens are isolated from render/text tokens
        # (see MMDiTJointAttention), and reference pixel features can be aligned onto the render
        # grid and decoded by the shared final_layer. No parameters are added.
        self.ref_output_enabled = bool(ref_output_enabled)
        if self.ref_output_enabled and self.patch_correspondence_enabled:
            raise ValueError(
                "ref_output_enabled is incompatible with embedding-level patch correspondence "
                "fusion (it needs the merged cross-view attention)"
            )
        if self.patch_grid_fusion_enabled and self.patch_correspondence_enabled:
            raise ValueError(
                "patch-grid fusion is incompatible with embedding-level patch "
                "correspondence pooling"
            )
        if (
            self.patch_prope_attention_enabled
            and self.patch_correspondence_enabled
        ):
            raise ValueError(
                "patch PRoPE attention is incompatible with embedding-level "
                "patch correspondence pooling"
            )
        if self.wrapped_reference_view_enabled and self.patch_grid_fusion_enabled:
            raise ValueError(
                "wrapped-reference view is incompatible with patch-grid fusion"
            )
        if (
            self.wrapped_reference_view_enabled
            and self.patch_correspondence_enabled
        ):
            raise ValueError(
                "wrapped-reference view is incompatible with embedding-level "
                "patch correspondence pooling"
            )
        if self.wrapped_reference_view_enabled and self.ref_output_enabled:
            raise ValueError(
                "wrapped-reference view is incompatible with reference-output mode"
            )
        if self.view_attention_policy not in (
            "legacy",
            "dual_restore",
            "render_all",
            "joint",
        ):
            raise ValueError(
                f"unknown view attention policy {self.view_attention_policy!r}"
            )
        if (
            self.wrapped_reference_view_enabled
            and self.view_attention_policy == "legacy"
        ):
            raise ValueError(
                "wrapped-reference view requires an explicit non-legacy "
                "view attention policy"
            )
        if (
            not self.wrapped_reference_view_enabled
            and self.view_attention_policy != "legacy"
        ):
            raise ValueError(
                "non-legacy view attention policy requires wrapped-reference view"
            )
        if not (
            0.0 < self.wrapped_reference_patch_valid_fraction <= 1.0
        ):
            raise ValueError(
                "wrapped-reference patch-valid fraction must be in (0,1]"
            )
        if self.patch_grid_fusion_enabled and self.ref_output_enabled:
            raise ValueError(
                "patch-grid fusion is incompatible with the auxiliary reference-output target"
            )
        if self.patch_grid_fusion_enabled and not (
            1 <= self.patch_grid_fusion_block <= self.patch_depth
        ):
            raise ValueError(
                "patch_grid_fusion_block must be in "
                f"[1,{self.patch_depth}], got {self.patch_grid_fusion_block}"
            )
        self.last_ref_output = None
        self.last_patch_grid_fusion = None
        self.depth_channel_enabled = bool(depth_channel_enabled)
        self.depth_channel_dim = int(depth_channel_dim)
        if self.depth_channel_enabled and self.depth_channel_dim < 1:
            raise ValueError("depth_channel_dim must be >= 1 when enabled")
        if self.pixel_depth <= 0:
            raise ValueError("PixDiT_T2I expects pixel_depth > 0 to retain the pixel pathway")

        self.pixel_embedder = PixelTokenEmbedder(in_channels, self.pixel_hidden_size, use_pixel_abs_pos=self.use_pixel_abs_pos)
        self.s_embedder = PatchTokenEmbedder(in_channels * patch_size ** 2, hidden_size, bias=True)
        self.t_embedder = TimestepConditioner(hidden_size)
        self.y_embedder = PatchTokenEmbedder(self.txt_embed_dim, hidden_size, bias=True, norm_layer=RMSNorm)
        self.y_pos_embedding = nn.Parameter(torch.randn(1, self.txt_max_length, hidden_size))

        self._shared_cond_adaln = None
        self._shared_cond_adaln_img = None
        self._shared_cond_adaln_txt = None
        self.patch_blocks = nn.ModuleList([
            MMDiTBlockT2I(
                self.hidden_size,
                self.num_groups,
                adaLN_modulation_img=self._shared_cond_adaln_img,
                adaLN_modulation_txt=self._shared_cond_adaln_txt,
                patch_prope_attention=self.patch_prope_attention_enabled,
                prope_freq_base=self.prope_freq_base,
            )
            for _ in range(self.patch_depth)
        ])
        self.text_refine_blocks = None
        self.pixel_attn_hidden_size = (
            int(pixel_attn_hidden_size) if pixel_attn_hidden_size is not None else self.hidden_size
        )
        self.pixel_num_groups = int(pixel_num_groups) if pixel_num_groups is not None else self.num_groups
        self.pixel_blocks = nn.ModuleList(
            [
                PiTBlock(
                    self.pixel_hidden_size,
                    self.hidden_size,
                    patch_size=self.patch_size,
                    num_heads=self.num_groups,
                    mlp_ratio=4.0,
                    attn_hidden_size=self.pixel_attn_hidden_size,
                    attn_num_heads=self.pixel_num_groups,
                    rope_fn=precompute_freqs_cis_2d,
                    adaln_post_modulation=self.pit_adaln_post_modulation,
                )
                for _ in range(self.pixel_depth)
            ]
        )

        self.patch_geometry_embedder = None
        if self.patch_geometry_enabled:
            self.patch_geometry_embedder = PatchGeometryEmbedder(
                patch_geometry_input_dim,
                patch_geometry_hidden_dim,
                self.hidden_size,
                patch_geometry_dropout,
            )

        self.patch_correspondence_fusion = None
        if self.patch_correspondence_enabled:
            self.patch_correspondence_fusion = PatchCorrespondenceFusion(
                self.hidden_size,
                mode=patch_correspondence_fusion,
                weighting=patch_correspondence_weighting,
                include_render=patch_correspondence_include_render,
            )

        self.patch_grid_fusion = None
        if self.patch_grid_fusion_enabled:
            self.patch_grid_fusion = PatchGridReferenceFusion(
                self.hidden_size,
                neighborhood=patch_grid_fusion_neighborhood,
                neighborhood_mode=patch_grid_fusion_neighborhood_mode,
                fusion_mode=patch_grid_fusion_mode,
                gate_hidden_dim=patch_grid_fusion_gate_hidden_dim,
                detach_reference=patch_grid_fusion_detach_reference,
            )

        # Algebraically this is a projection of concatenated RGBD, split into the pretrained RGB
        # weights plus two new depth-only terms. Splitting it preserves every RGB checkpoint
        # tensor and lets depth start as an exact no-op.
        self.patch_depth_embedder = None
        self.pixel_depth_embedder = None
        if self.depth_channel_enabled:
            self.patch_depth_embedder = nn.Linear(
                self.depth_channel_dim * self.patch_size * self.patch_size,
                self.hidden_size,
                bias=False,
            )
            self.pixel_depth_embedder = nn.Linear(
                self.depth_channel_dim,
                self.pixel_hidden_size,
                bias=False,
            )

        self.final_layer = FinalLayer(self.pixel_hidden_size, self.out_channels)

        self.precompute_pos = dict()
        self.precompute_pos_txt = dict()
        self.last_repa_tokens = None

        self.initialize_weights()

    def fetch_pos(self, height, width, device):
        if (height, width) in self.precompute_pos:
            return self.precompute_pos[(height, width)].to(device)
        else:
            pos = precompute_freqs_cis_2d(self.hidden_size // self.num_groups, height, width).to(device)
            self.precompute_pos[(height, width)] = pos
            return pos

    def fetch_pos_text(self, length, device):
        if length in self.precompute_pos_txt:
            return self.precompute_pos_txt[length].to(device)
        head_dim = self.hidden_size // self.num_groups
        freqs = 1.0 / (self.text_rope_theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        positions = torch.arange(0, length, device=device).float().unsqueeze(1)
        angles = positions * freqs.unsqueeze(0)
        freqs_cis = torch.polar(torch.ones_like(angles), angles)
        self.precompute_pos_txt[length] = freqs_cis
        return freqs_cis

    def initialize_weights(self):
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        if self.patch_depth_embedder is not None:
            nn.init.zeros_(self.patch_depth_embedder.weight)
            nn.init.zeros_(self.pixel_depth_embedder.weight)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def _prepare_depth(
        self,
        depth: torch.Tensor,
        model_rows: int,
        height: int,
        width: int,
        device,
        dtype,
    ) -> torch.Tensor:
        if depth is None:
            if self.depth_channel_enabled:
                raise ValueError(
                    "depth_channel_enabled=True requires depth "
                    f"[B*V,{self.depth_channel_dim},H,W]"
                )
            return None
        if not self.depth_channel_enabled:
            raise ValueError(
                "depth was supplied but depth_channel_enabled=False"
            )
        if depth.dim() != 4 or depth.shape[1] != self.depth_channel_dim:
            raise ValueError(
                "depth must be "
                f"[B*V,{self.depth_channel_dim},H,W], got {tuple(depth.shape)}"
            )
        if tuple(depth.shape[-2:]) != (height, width):
            raise ValueError(
                f"depth spatial shape {tuple(depth.shape[-2:])} != {(height, width)}"
            )
        if model_rows % depth.shape[0]:
            raise ValueError(
                f"depth rows {depth.shape[0]} do not divide model rows {model_rows}"
            )
        if depth.shape[0] != model_rows:
            depth = depth.repeat(model_rows // depth.shape[0], 1, 1, 1)
        return depth.to(device=device, dtype=dtype)

    def _embed_pixel_depth(
        self,
        depth: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        B = depth.shape[0]
        Hs, Ws = height // self.patch_size, width // self.patch_size
        projected = self.pixel_depth_embedder(
            depth.permute(0, 2, 3, 1).contiguous()
        )
        projected = projected.view(
            B,
            Hs,
            self.patch_size,
            Ws,
            self.patch_size,
            self.pixel_hidden_size,
        )
        projected = projected.permute(0, 1, 3, 2, 4, 5).contiguous()
        return projected.view(
            B * Hs * Ws,
            self.patch_size * self.patch_size,
            self.pixel_hidden_size,
        )

    @staticmethod
    def _prepare_patch_geometry(
        geometry: torch.Tensor,
        model_rows: int,
        num_views: int,
        token_count: int,
        device,
        dtype,
    ) -> torch.Tensor:
        if geometry.dim() == 4:
            if geometry.shape[1] != num_views:
                raise ValueError(
                    f"patch geometry has {geometry.shape[1]} views, "
                    f"expected {num_views}"
                )
            geometry = geometry.reshape(
                geometry.shape[0] * geometry.shape[1],
                geometry.shape[2],
                geometry.shape[3],
            )
        if geometry.dim() != 3:
            raise ValueError(
                f"patch geometry must be [B,V,L,F] or [B*V,L,F], "
                f"got {tuple(geometry.shape)}"
            )
        if geometry.shape[1] != token_count:
            raise ValueError(
                f"patch geometry token count {geometry.shape[1]} != {token_count}"
            )
        if model_rows % geometry.shape[0]:
            raise ValueError(
                f"patch geometry rows {geometry.shape[0]} do not divide "
                f"model rows {model_rows}"
            )
        if geometry.shape[0] != model_rows:
            geometry = geometry.repeat(
                model_rows // geometry.shape[0], 1, 1
            )
        return geometry.to(device=device, dtype=dtype)

    @staticmethod
    def _prepare_prope_cameras(
        w2cs: torch.Tensor,
        intrinsics: torch.Tensor,
        model_rows: int,
        num_views: int,
        device,
    ):
        if w2cs is None or intrinsics is None:
            raise ValueError(
                "patch_prope_attention_enabled=True requires prope_w2cs and "
                "prope_intrinsics"
            )
        if w2cs.dim() == 3:
            w2cs = w2cs.unsqueeze(0)
        if intrinsics.dim() == 3:
            intrinsics = intrinsics.unsqueeze(0)
        if w2cs.dim() != 4 or tuple(w2cs.shape[1:]) != (
            num_views,
            4,
            4,
        ):
            raise ValueError(
                "prope_w2cs must be [B,V,4,4], got "
                f"{tuple(w2cs.shape)} for V={num_views}"
            )
        if intrinsics.dim() != 4 or tuple(intrinsics.shape[1:]) != (
            num_views,
            3,
            3,
        ):
            raise ValueError(
                "prope_intrinsics must be [B,V,3,3], got "
                f"{tuple(intrinsics.shape)} for V={num_views}"
            )
        if w2cs.shape[0] != intrinsics.shape[0]:
            raise ValueError("PRoPE camera tensors have different batch sizes")
        if model_rows % num_views:
            raise ValueError(
                f"model rows {model_rows} are not divisible by "
                f"num_views={num_views}"
            )
        model_batch = model_rows // num_views
        camera_batch = w2cs.shape[0]
        if model_batch % camera_batch:
            raise ValueError(
                f"PRoPE camera batch {camera_batch} does not divide model "
                f"batch {model_batch}"
            )
        if camera_batch != model_batch:
            repeats = model_batch // camera_batch
            w2cs = w2cs.repeat(repeats, 1, 1, 1)
            intrinsics = intrinsics.repeat(repeats, 1, 1, 1)
        return (
            w2cs.to(device=device, dtype=torch.float32),
            intrinsics.to(device=device, dtype=torch.float32),
        )

    def _prepare_view_valid_mask(
        self,
        wrapped_validity: torch.Tensor,
        model_rows: int,
        num_views: int,
        height: int,
        width: int,
        device,
    ) -> torch.Tensor:
        if wrapped_validity is None:
            raise ValueError(
                "wrapped-reference view requires wrapped_reference_validity"
            )
        if wrapped_validity.dim() == 3:
            wrapped_validity = wrapped_validity.unsqueeze(1)
        if wrapped_validity.dim() != 4 or wrapped_validity.shape[1] != 1:
            raise ValueError(
                "wrapped_reference_validity must be [B,1,H,W], got "
                f"{tuple(wrapped_validity.shape)}"
            )
        if tuple(wrapped_validity.shape[-2:]) != (height, width):
            raise ValueError(
                "wrapped-reference validity spatial shape "
                f"{tuple(wrapped_validity.shape[-2:])} != {(height, width)}"
            )
        model_batch = model_rows // num_views
        validity_batch = wrapped_validity.shape[0]
        if model_batch % validity_batch:
            raise ValueError(
                f"wrapped validity batch {validity_batch} does not divide "
                f"model batch {model_batch}"
            )
        if validity_batch != model_batch:
            wrapped_validity = wrapped_validity.repeat(
                model_batch // validity_batch, 1, 1, 1
            )
        patch_fraction = F.avg_pool2d(
            wrapped_validity.to(device=device, dtype=torch.float32),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).flatten(1)
        # Attention can only include/exclude whole patch tokens. This threshold
        # is therefore intentionally coarser than the exact pixel-valid mask
        # used by the wrapped restoration loss.
        wrapped_valid = (
            patch_fraction
            >= self.wrapped_reference_patch_valid_fraction
        )
        view_valid = torch.ones(
            model_batch,
            num_views,
            patch_fraction.shape[1],
            dtype=torch.bool,
            device=device,
        )
        view_valid[:, -1] = wrapped_valid
        return view_valid

    def forward(
        self,
        x,
        t,
        y=None,
        s=None,
        mask=None,
        num_views=1,
        patch_geometry=None,
        patch_correspondence_indices=None,
        patch_correspondence_valid=None,
        patch_correspondence_support=None,
        prope_w2cs=None,
        prope_intrinsics=None,
        wrapped_reference_validity=None,
        depth=None,
        ref_output_target=False,
    ):
        """``num_views`` > 1 means ``x`` holds V views per sample, stacked **b-major** on the
        batch axis (row ``b*V + v``); see ``merge_views``. The views meet only inside the patch
        blocks' joint attention. Everything else -- the pixel blocks, ``final_layer``, the
        returned shape -- treats them as independent rows, so the output stays ``[B*V,3,H,W]``
        and the caller reshapes if it wants a view axis. ``num_views=1`` is a bit-exact no-op.

        ``t`` is per row (length ``B*V``); ``y`` and ``mask`` are per SAMPLE (length ``B``),
        because the text stream is shared across a sample's views.
        """
        B, _, H, W = x.shape          # B here is B*V: one row per (sample, view)
        self.last_ref_output = None
        self.last_patch_grid_fusion = None
        if self.patch_grid_fusion_enabled and num_views < 2:
            raise ValueError(
                "patch-grid fusion is enabled but num_views has no reference row"
            )
        if self.patch_prope_attention_enabled and num_views < 2:
            raise ValueError(
                "patch PRoPE attention is enabled but num_views has no "
                "reference row"
            )
        if self.wrapped_reference_view_enabled and num_views != 3:
            raise ValueError(
                "wrapped-reference view requires exactly three model rows "
                "(render, rank-0 reference, wrapped reference)"
            )
        isolate_refs = (
            self.ref_output_enabled
            or (
                self.patch_grid_fusion_enabled
                and self.patch_grid_fusion_isolate_reference
            )
        ) and num_views > 1
        Hs = H // self.patch_size
        Ws = W // self.patch_size
        L = Hs * Ws
        view_valid_mask = None
        if self.wrapped_reference_view_enabled:
            view_valid_mask = self._prepare_view_valid_mask(
                wrapped_reference_validity,
                B,
                num_views,
                H,
                W,
                x.device,
            )
        if self.patch_prope_attention_enabled:
            prope_w2cs, prope_intrinsics = self._prepare_prope_cameras(
                prope_w2cs,
                prope_intrinsics,
                B,
                num_views,
                x.device,
            )
        depth = self._prepare_depth(
            depth,
            B,
            H,
            W,
            x.device,
            x.dtype,
        )

        pos = self.fetch_pos(Hs, Ws, x.device)
        x_patches = torch.nn.functional.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)

        t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)

        text_on = y is not None
        y_emb, Ltxt, Btxt = None, 0, B // num_views
        if text_on:
            if y.dim() != 3:
                raise ValueError("Text embedding y must be [B, L, D]")
            Ltxt = min(y.shape[1], self.txt_max_length)
            y = y[:, :Ltxt, :]
            Btxt = y.shape[0]                 # == B // num_views
            y_emb = self.y_embedder(y).view(Btxt, Ltxt, self.hidden_size)
            y_emb = y_emb + self.y_pos_embedding[:, :Ltxt, :].to(y_emb.dtype)

        condition = torch.nn.functional.silu(t_emb)

        if s is None:
            s0 = self.s_embedder(x_patches)
            if depth is not None:
                depth_patches = F.unfold(
                    depth,
                    kernel_size=self.patch_size,
                    stride=self.patch_size,
                ).transpose(1, 2)
                s0 = s0 + self.patch_depth_embedder(depth_patches)
            if self.patch_geometry_embedder is not None and patch_geometry is not None:
                geometry = self._prepare_patch_geometry(
                    patch_geometry,
                    B,
                    num_views,
                    L,
                    x.device,
                    s0.dtype,
                )
                s0 = s0 + self.patch_geometry_embedder(geometry, num_views)
            if self.patch_correspondence_fusion is not None and num_views > 1:
                supplied = (
                    patch_correspondence_indices is not None,
                    patch_correspondence_valid is not None,
                    patch_correspondence_support is not None,
                )
                if not all(supplied):
                    raise ValueError(
                        "patch correspondence pooling requires indices, valid, "
                        "and support tensors"
                    )
                s0 = self.patch_correspondence_fusion(
                    s0,
                    indices=patch_correspondence_indices,
                    valid=patch_correspondence_valid,
                    support=patch_correspondence_support,
                    num_views=num_views,
                )
            pos_txt = (self.fetch_pos_text(Ltxt, x.device)
                       if (text_on and self.use_text_rope) else None)
            attn_mask_joint = None
            # The mask exists only to pad the TEXT axis; the image half is always all-False, so
            # with no text there is nothing to mask and the whole tensor is skipped.
            if text_on and mask is not None and isinstance(mask, torch.Tensor):
                m = mask
                while m.dim() > 2 and m.size(1) == 1:
                    m = m.squeeze(1)
                if m.dim() == 3 and m.size(1) == 1:
                    m = m.squeeze(1)
                if m.dim() == 2 and isolate_refs:
                    # Directional-isolation path: build the mask with SDPA polarity (True =
                    # attend). Real text tokens and every image token are attendable; only
                    # padded text keys are not. (The legacy branch below marks PADDING as True,
                    # the opposite polarity, and is left untouched for the default path.)
                    attend_text = (m[:, :Ltxt] != 0)
                    attend_img = torch.ones(
                        (Btxt, num_views * L), dtype=torch.bool, device=x.device
                    )
                    attn_mask_joint = torch.cat([attend_text, attend_img], dim=1).view(
                        Btxt, 1, 1, Ltxt + num_views * L
                    )
                elif m.dim() == 2:
                    pad = (m == 0)
                    joint_views = not self.patch_correspondence_enabled
                    image_tokens = num_views * L if joint_views else L
                    mask_batch = Btxt if joint_views else B
                    pad_text = (
                        pad[:, :Ltxt]
                        if joint_views
                        else pad[:, :Ltxt].repeat_interleave(num_views, dim=0)
                    )
                    # Image tokens are never padded.
                    pad_img = torch.zeros(
                        (mask_batch, image_tokens),
                        dtype=torch.bool,
                        device=x.device,
                    )
                    attn_mask_joint = torch.cat(
                        [pad_text, pad_img], dim=1
                    ).view(mask_batch, 1, 1, Ltxt + image_tokens)
            self.last_repa_tokens = None
            s = s0
            for i in range(self.patch_depth):
                s, y_emb = self.patch_blocks[i](
                    s,
                    y_emb,
                    condition,
                    pos,
                    pos_txt,
                    attn_mask_joint,
                    num_views,
                    joint_views=not self.patch_correspondence_enabled,
                    isolate_refs=isolate_refs,
                    view_attention_policy=self.view_attention_policy,
                    view_valid_mask=view_valid_mask,
                    prope_w2cs=prope_w2cs,
                    prope_intrinsics=prope_intrinsics,
                    grid_height=Hs,
                    grid_width=Ws,
                )
                if 0 < self.repa_encoder_index == (i + 1):
                    self.last_repa_tokens = s
                if (
                    self.patch_grid_fusion is not None
                    and self.patch_grid_fusion_block == (i + 1)
                ):
                    supplied = (
                        patch_correspondence_indices is not None,
                        patch_correspondence_valid is not None,
                        patch_correspondence_support is not None,
                    )
                    if not all(supplied):
                        raise ValueError(
                            "patch-grid fusion requires correspondence indices, "
                            "valid, and support tensors"
                        )
                    s = self.patch_grid_fusion(
                        s,
                        indices=patch_correspondence_indices,
                        valid=patch_correspondence_valid,
                        support=patch_correspondence_support,
                        num_views=num_views,
                        grid_height=Hs,
                        grid_width=Ws,
                    )
                    self.last_patch_grid_fusion = (
                        self.patch_grid_fusion.last_diagnostics
                    )
            s = torch.nn.functional.silu(t_emb + s)
        elif self.patch_grid_fusion is not None:
            raise ValueError(
                "patch-grid fusion requires internally computed patch tokens (s=None)"
            )
        if not (0 < self.repa_encoder_index <= self.patch_depth):
            self.last_repa_tokens = s

        batch_size, length, _ = s.shape
        if length != L:
            if length > L:
                s = s[:, :L, :]
            else:
                pad_len = L - length
                s = torch.cat([s, s.new_zeros(B, pad_len, s.shape[2])], dim=1)
            length = L

        s_cond = s.view(B * L, self.hidden_size)
        x_pixels = self.pixel_embedder(x, img_height=H, img_width=W, patch_size=self.patch_size)
        if depth is not None:
            x_pixels = x_pixels + self._embed_pixel_depth(depth, H, W)
        # The text padding mask only concerns the patch blocks' text keys; pixel attention is
        # image-only. The legacy path forwards it anyway (unchanged); the isolation path, which
        # builds a correct text-key mask, must not hand a [B,1,1,Ltxt+V*L] key mask to it.
        pixel_mask = None if isolate_refs else mask
        for blk in self.pixel_blocks:
            x_pixels = blk(x_pixels, s_cond, H, W, self.patch_size, pixel_mask)

        pixel_features = x_pixels
        if (
            ref_output_target
            and isolate_refs
            and patch_correspondence_indices is not None
        ):
            self.last_ref_output = self._decode_aligned_references(
                pixel_features,
                num_views,
                L,
                H,
                W,
                patch_correspondence_indices,
                patch_correspondence_valid,
                patch_correspondence_support,
            )
        return self._decode_pixels(pixel_features, B, L, H, W)

    def _decode_pixels(self, x_pixels, rows, L, H, W):
        """Shared image head: ``[rows*L, P2, D]`` pixel features -> ``[rows, C, H, W]``."""
        x_pixels = self.final_layer(x_pixels)
        C_out = self.out_channels
        P2 = self.patch_size * self.patch_size
        x_pixels = x_pixels.view(rows, L, P2, C_out).permute(0, 3, 2, 1).contiguous()
        x_pixels = x_pixels.view(rows, C_out * P2, L)
        return torch.nn.functional.fold(
            x_pixels, (H, W), kernel_size=self.patch_size, stride=self.patch_size
        )

    def _decode_aligned_references(
        self, pixel_features, num_views, L, H, W, indices, valid, support
    ):
        """Decode reference pixel features aligned onto the render token grid.

        Returns ``{"x": [S,C,H,W] shared-head output, "patch_coverage": [S,L] bool}``. The
        output is a DIRECT clean-image (x0) prediction of the target view: it is not a velocity
        and no render ``x_t``/sigma enters it. Only reference rows are read, and with
        ``isolate_refs`` they carry no render information.
        """
        samples = pixel_features.shape[0] // (num_views * L)
        pixel_count = pixel_features.shape[1]
        refs = pixel_features.view(samples, num_views, L, pixel_count, -1)[:, 1:]
        expected = (samples, num_views - 1, L)
        for name, tensor in (("indices", indices), ("valid", valid), ("support", support)):
            if tuple(tensor.shape[:3]) != expected:
                raise ValueError(
                    f"patch_correspondence_{name} expected [B={samples},K={num_views - 1},"
                    f"L={L},S], got {tuple(tensor.shape)}"
                )
        aligned, coverage = align_reference_features(refs, indices, valid, support)
        aligned = aligned.to(pixel_features.dtype).reshape(samples * L, pixel_count, -1)
        return {
            "x": self._decode_pixels(aligned, samples, L, H, W),
            "patch_coverage": coverage,
        }
