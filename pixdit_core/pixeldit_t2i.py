import os
import math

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
    packed_variable_length_attention,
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


VIEW_ATTENTION_EDGE_MODES = {"none", "all", "valid_only"}
PATCH_REFERENCE_ATTENTION_MODES = {"global", "correspondence"}
PATCH_WRAPPED_ATTENTION_MODES = {"global", "aligned"}


def parse_view_attention_matrix(matrix, num_views: int):
    """Parse a query-row/key-column attention matrix.

    Rows are separated by ``;`` and columns by ``,``. Each edge is one of:
    ``none`` (edge disabled), ``all`` (all source tokens), or ``valid_only``
    (only geometrically valid source tokens).
    """
    if isinstance(matrix, str):
        rows = [
            [cell.strip().lower() for cell in row.split(",")]
            for row in matrix.split(";")
            if row.strip()
        ]
    else:
        rows = [
            [str(cell).strip().lower() for cell in row]
            for row in matrix
        ]
    if len(rows) != num_views:
        raise ValueError(
            "view attention matrix must have "
            f"{num_views} rows, got {len(rows)}"
        )
    for row_index, row in enumerate(rows):
        if len(row) != num_views:
            raise ValueError(
                "view attention matrix row "
                f"{row_index} must have {num_views} columns, got {len(row)}"
            )
        for column_index, mode in enumerate(row):
            if mode not in VIEW_ATTENTION_EDGE_MODES:
                raise ValueError(
                    "view attention matrix entries must be "
                    "none|all|valid_only, got "
                    f"{mode!r} at row {row_index}, column {column_index}"
                )
    return tuple(tuple(row) for row in rows)


def view_attention_sources(
    policy: str,
    query_view: int,
    num_views: int,
    isolate_refs: bool = False,
    view_attention_matrix=None,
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
    if policy == "directed_reference":
        if query_view == 0:
            return reference_views + [wrapped_view]
        if query_view == wrapped_view:
            return reference_views
        return []
    if policy == "custom":
        matrix = parse_view_attention_matrix(
            view_attention_matrix,
            num_views,
        )
        return [
            source
            for source, mode in enumerate(matrix[query_view])
            if mode != "none"
        ]
    raise ValueError(f"unknown view attention policy {policy!r}")


def _local_reference_key_mask(
    correspondence_indices: torch.Tensor,
    correspondence_valid: torch.Tensor,
    *,
    reference_index: int,
    query_token_indices: torch.Tensor,
    key_token_indices: torch.Tensor,
    dense_tokens_per_view: int,
) -> torch.Tensor:
    """Return ``[B,Q,K]`` for one depth-corresponded reference edge."""
    if correspondence_indices is None or correspondence_valid is None:
        raise ValueError(
            "correspondence-local reference attention requires indices and valid"
        )
    if (
        correspondence_indices.dim() != 4
        or correspondence_valid.shape != correspondence_indices.shape
    ):
        raise ValueError(
            "patch correspondence indices/valid must be matching [B,R,L,S]"
        )
    if correspondence_indices.shape[2] != dense_tokens_per_view:
        raise ValueError(
            "patch correspondence token count does not match the patch grid"
        )
    if not (0 <= reference_index < correspondence_indices.shape[1]):
        raise ValueError(
            f"reference index {reference_index} is outside correspondence "
            f"count {correspondence_indices.shape[1]}"
        )
    query_token_indices = query_token_indices.to(
        device=correspondence_indices.device,
        dtype=torch.long,
    )
    key_token_indices = key_token_indices.to(
        device=correspondence_indices.device,
        dtype=torch.long,
    )
    selected_indices = correspondence_indices[
        :, reference_index
    ].index_select(1, query_token_indices)
    selected_valid = correspondence_valid[
        :, reference_index
    ].index_select(1, query_token_indices)
    inverse = torch.full(
        (dense_tokens_per_view,),
        -1,
        dtype=torch.long,
        device=correspondence_indices.device,
    )
    inverse[key_token_indices] = torch.arange(
        key_token_indices.numel(),
        device=correspondence_indices.device,
    )
    key_positions = inverse[selected_indices.clamp(
        min=0,
        max=dense_tokens_per_view - 1,
    )]
    selected_valid = selected_valid & (key_positions >= 0)
    output = torch.zeros(
        correspondence_indices.shape[0],
        query_token_indices.numel(),
        key_token_indices.numel(),
        dtype=torch.int16,
        device=correspondence_indices.device,
    )
    output.scatter_add_(
        2,
        key_positions.clamp_min(0),
        selected_valid.to(output.dtype),
    )
    return output > 0


def _local_aligned_key_mask(
    *,
    query_token_indices: torch.Tensor,
    key_token_indices: torch.Tensor,
    grid_width: int,
    neighbourhood: int,
) -> torch.Tensor:
    """Return ``[1,Q,K]`` for a same-grid square patch neighbourhood."""
    if grid_width < 1:
        raise ValueError("local aligned attention requires grid_width >= 1")
    if neighbourhood < 1 or neighbourhood % 2 == 0:
        raise ValueError(
            "local attention neighbourhood must be a positive odd integer"
        )
    query_token_indices = query_token_indices.to(dtype=torch.long)
    key_token_indices = key_token_indices.to(
        device=query_token_indices.device,
        dtype=torch.long,
    )
    radius = neighbourhood // 2
    query_row = torch.div(
        query_token_indices,
        grid_width,
        rounding_mode="floor",
    )[:, None]
    query_col = query_token_indices.remainder(grid_width)[:, None]
    key_row = torch.div(
        key_token_indices,
        grid_width,
        rounding_mode="floor",
    )[None, :]
    key_col = key_token_indices.remainder(grid_width)[None, :]
    return (
        (query_row - key_row).abs() <= radius
    ).logical_and(
        (query_col - key_col).abs() <= radius
    )[None]


def _local_source_key_mask(
    *,
    query_view: int,
    source_view: int,
    num_views: int,
    wrapped_reference_view: bool,
    reference_attention_mode: str,
    wrapped_attention_mode: str,
    correspondence_indices: torch.Tensor,
    correspondence_valid: torch.Tensor,
    query_token_indices: torch.Tensor,
    key_token_indices: torch.Tensor,
    dense_tokens_per_view: int,
    grid_width: int,
    neighbourhood: int,
):
    """Return a query-dependent mask for a local edge, or ``None`` if global."""
    if query_view != 0:
        return None
    wrapped_view = num_views - 1 if wrapped_reference_view else None
    if (
        wrapped_view is not None
        and source_view == wrapped_view
        and wrapped_attention_mode == "aligned"
    ):
        return _local_aligned_key_mask(
            query_token_indices=query_token_indices,
            key_token_indices=key_token_indices,
            grid_width=grid_width,
            neighbourhood=neighbourhood,
        )
    reference_end = num_views - int(wrapped_reference_view)
    if (
        1 <= source_view < reference_end
        and reference_attention_mode == "correspondence"
    ):
        return _local_reference_key_mask(
            correspondence_indices,
            correspondence_valid,
            reference_index=source_view - 1,
            query_token_indices=query_token_indices,
            key_token_indices=key_token_indices,
            dense_tokens_per_view=dense_tokens_per_view,
        )
    return None


def apply_view_attention_policy(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    num_views: int,
    tokens_per_view: int,
    policy: str,
    view_valid_mask: torch.Tensor = None,
    view_key_valid_mask: torch.Tensor = None,
    view_query_valid_mask: torch.Tensor = None,
    isolate_refs: bool = False,
    view_attention_matrix=None,
    wrapped_reference_view: bool = False,
    reference_attention_mode: str = "global",
    wrapped_attention_mode: str = "global",
    patch_correspondence_indices: torch.Tensor = None,
    patch_correspondence_valid: torch.Tensor = None,
    grid_width: int = None,
    local_neighbourhood: int = 3,
    local_attention_logit_bias: float = 0.0,
    render_reference_query: torch.Tensor = None,
) -> torch.Tensor:
    """Run image-only SDPA with directional per-view visibility.

    Key and query masks are independently configurable ``[B,V,L]`` tensors.
    ``view_valid_mask`` is the backward-compatible shorthand that applies one
    mask to both directions.
    """
    batch, _, sequence, _ = query.shape
    expected = num_views * tokens_per_view
    if sequence != expected or key.shape[2] != expected or value.shape[2] != expected:
        raise ValueError(
            f"view attention sequence must be V*L={expected}, got "
            f"{sequence}, {key.shape[2]}, {value.shape[2]}"
        )
    if view_valid_mask is not None:
        if (
            view_key_valid_mask is not None
            or view_query_valid_mask is not None
        ):
            raise ValueError(
                "view_valid_mask cannot be combined with separate key/query "
                "validity masks"
            )
        view_key_valid_mask = view_valid_mask
        view_query_valid_mask = view_valid_mask
    for mask_name, mask in (
        ("view_key_valid_mask", view_key_valid_mask),
        ("view_query_valid_mask", view_query_valid_mask),
    ):
        if mask is None:
            continue
        expected_mask = (batch, num_views, tokens_per_view)
        if tuple(mask.shape) != expected_mask:
            raise ValueError(
                f"{mask_name} must be {expected_mask}, got "
                f"{tuple(mask.shape)}"
            )
    if view_key_valid_mask is not None:
        view_key_valid_mask = view_key_valid_mask.to(
            device=query.device,
            dtype=torch.bool,
        )
    if view_query_valid_mask is not None:
        view_query_valid_mask = view_query_valid_mask.to(
            device=query.device,
            dtype=torch.bool,
        )
    if render_reference_query is not None:
        expected_query = (
            batch,
            query.shape[1],
            tokens_per_view,
            query.shape[-1],
        )
        if tuple(render_reference_query.shape) != expected_query:
            raise ValueError(
                "render-reference query must be "
                f"{expected_query}, got "
                f"{tuple(render_reference_query.shape)}"
            )
        render_reference_query = render_reference_query.to(
            device=query.device,
            dtype=query.dtype,
        )
    if reference_attention_mode not in PATCH_REFERENCE_ATTENTION_MODES:
        raise ValueError(
            "reference attention mode must be global|correspondence"
        )
    if wrapped_attention_mode not in PATCH_WRAPPED_ATTENTION_MODES:
        raise ValueError("wrapped attention mode must be global|aligned")
    local_attention = (
        reference_attention_mode == "correspondence"
        or wrapped_attention_mode == "aligned"
    )
    if local_attention and grid_width is None:
        raise ValueError("local patch attention requires grid_width")
    dense_indices = torch.arange(
        tokens_per_view,
        device=query.device,
        dtype=torch.long,
    )

    custom_matrix = (
        parse_view_attention_matrix(view_attention_matrix, num_views)
        if policy == "custom"
        else None
    )
    outputs = []
    for query_view in range(num_views):
        query_start = query_view * tokens_per_view
        query_end = query_start + tokens_per_view
        sources = view_attention_sources(
            policy,
            query_view,
            num_views,
            isolate_refs=isolate_refs,
            view_attention_matrix=custom_matrix,
        )
        if not sources:
            outputs.append(
                torch.zeros_like(query[:, :, query_start:query_end])
            )
            continue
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
        key_valid_parts = []
        local_bias_parts = []
        query_dependent_mask = False
        local_bias_applies = False
        for source in sources:
            local_mask = _local_source_key_mask(
                query_view=query_view,
                source_view=source,
                num_views=num_views,
                wrapped_reference_view=wrapped_reference_view,
                reference_attention_mode=reference_attention_mode,
                wrapped_attention_mode=wrapped_attention_mode,
                correspondence_indices=patch_correspondence_indices,
                correspondence_valid=patch_correspondence_valid,
                query_token_indices=dense_indices,
                key_token_indices=dense_indices,
                dense_tokens_per_view=tokens_per_view,
                grid_width=grid_width,
                neighbourhood=local_neighbourhood,
            )
            if custom_matrix is not None:
                edge_mode = custom_matrix[query_view][source]
                if edge_mode == "valid_only":
                    if view_key_valid_mask is None:
                        raise ValueError(
                            "custom view attention uses valid_only but no "
                            "geometric key-validity mask was supplied"
                        )
                    base_valid = view_key_valid_mask[:, source]
                elif edge_mode == "all":
                    base_valid = torch.ones(
                        batch,
                        tokens_per_view,
                        device=query.device,
                        dtype=torch.bool,
                    )
                else:
                    raise AssertionError(
                        f"disabled edge {query_view}->{source} reached SDPA"
                    )
            elif view_key_valid_mask is not None:
                base_valid = view_key_valid_mask[:, source]
            else:
                base_valid = torch.ones(
                    batch,
                    tokens_per_view,
                    device=query.device,
                    dtype=torch.bool,
                )
            # Aligned wrapped attention is defined over valid wrapped patches
            # even if the broader edge policy says "all".
            if (
                query_view == 0
                and wrapped_reference_view
                and source == num_views - 1
                and wrapped_attention_mode == "aligned"
            ):
                if view_key_valid_mask is None:
                    raise ValueError(
                        "aligned wrapped attention requires wrapped validity"
                    )
                base_valid = base_valid & view_key_valid_mask[:, source]
            if local_mask is None:
                allowed = base_valid[:, None, :]
                key_valid_parts.append(allowed)
                local_bias_parts.append(torch.zeros_like(allowed))
            else:
                query_dependent_mask = True
                local_bias_applies = True
                if local_mask.shape[0] == 1 and batch != 1:
                    local_mask = local_mask.expand(batch, -1, -1)
                allowed = local_mask & base_valid[:, None, :]
                key_valid_parts.append(allowed)
                local_bias_parts.append(allowed)
        attention_mask = None
        if key_valid_parts:
            if query_dependent_mask:
                key_valid_parts = [
                    part.expand(batch, tokens_per_view, -1)
                    if part.shape[1] == 1
                    else part
                    for part in key_valid_parts
                ]
                attention_mask = torch.cat(
                    key_valid_parts,
                    dim=2,
                )[:, None]
                if local_bias_applies and local_attention_logit_bias != 0.0:
                    local_bias_parts = [
                        part.expand(batch, tokens_per_view, -1)
                        if part.shape[1] == 1
                        else part
                        for part in local_bias_parts
                    ]
                    local_bias_mask = torch.cat(
                        local_bias_parts,
                        dim=2,
                    )[:, None]
                    allowed_mask = attention_mask
                    attention_mask = torch.zeros(
                        allowed_mask.shape,
                        device=query.device,
                        dtype=query.dtype,
                    ).masked_fill(
                        ~allowed_mask,
                        -float("inf"),
                    )
                    attention_mask = attention_mask + (
                        local_bias_mask.to(query.dtype)
                        * float(local_attention_logit_bias)
                    )
            else:
                attention_mask = torch.cat(
                    key_valid_parts,
                    dim=2,
                )[:, None, :1]
        query_part = query[:, :, query_start:query_end]
        attention_key = torch.cat(key_parts, dim=2)
        attention_scale = None
        if query_view == 0 and render_reference_query is not None:
            # One render query participates in a single joint softmax over
            # render/self and reference keys, but its source is edge-specific:
            # evolving render features score non-reference keys, while the
            # fixed pre-noise combined-render features score reference keys.
            #
            # Source-gated doubled Q/K dimensions express those two dot
            # products exactly without materializing a per-head score-bias
            # tensor. Values keep the original head dimension.
            original_head_dim = query_part.shape[-1]
            query_part = torch.cat(
                [query_part, render_reference_query],
                dim=-1,
            )
            reference_end = num_views - int(wrapped_reference_view)
            gated_key_parts = []
            for source, key_part in zip(sources, key_parts):
                zeros = torch.zeros_like(key_part)
                if 1 <= source < reference_end:
                    gated_key_parts.append(
                        torch.cat([zeros, key_part], dim=-1)
                    )
                else:
                    gated_key_parts.append(
                        torch.cat([key_part, zeros], dim=-1)
                    )
            attention_key = torch.cat(gated_key_parts, dim=2)
            attention_scale = original_head_dim ** -0.5
        output = F.scaled_dot_product_attention(
            query_part,
            attention_key,
            torch.cat(value_parts, dim=2),
            dropout_p=0.0,
            attn_mask=attention_mask,
            scale=attention_scale,
        )
        if view_query_valid_mask is not None:
            output = output * view_query_valid_mask[
                :, query_view, None, :, None
            ].to(output.dtype)
        outputs.append(output)
    return torch.cat(outputs, dim=2)


PATCH_SKIP_GATE_TYPES = {"scalar", "channel", "token", "add"}


def parse_patch_skip_connections(
    connections: str,
    default_gate: str,
    patch_depth: int,
):
    """Parse one-based ``source:destination[:gate]`` DiT skip edges."""
    default_gate = str(default_gate).lower()
    if default_gate not in PATCH_SKIP_GATE_TYPES:
        raise ValueError(
            "patch skip default gate must be scalar|channel|token|add, got "
            f"{default_gate!r}"
        )
    parsed = []
    seen_edges = set()
    seen_destinations = set()
    for raw in str(connections).split(","):
        raw = raw.strip()
        if not raw:
            continue
        parts = [part.strip() for part in raw.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(
                "patch skip entries must be source:destination[:gate], got "
                f"{raw!r}"
            )
        try:
            source = int(parts[0])
            destination = int(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"patch skip block indices must be integers, got {raw!r}"
            ) from exc
        gate = parts[2].lower() if len(parts) == 3 else default_gate
        if source < 1 or destination < 1 or source >= destination:
            raise ValueError(
                "patch skip connections require "
                f"1 <= source < destination, got {raw!r}"
            )
        if destination > int(patch_depth):
            raise ValueError(
                f"patch skip destination {destination} exceeds "
                f"patch_depth={patch_depth}"
            )
        if gate not in PATCH_SKIP_GATE_TYPES:
            raise ValueError(
                "patch skip gate must be scalar|channel|token|add, got "
                f"{gate!r}"
            )
        edge = (source, destination)
        if edge in seen_edges:
            raise ValueError(
                f"duplicate patch skip connection {source}:{destination}"
            )
        if destination in seen_destinations:
            raise ValueError(
                "each patch skip destination may have only one source; "
                f"block {destination} is repeated"
            )
        seen_edges.add(edge)
        seen_destinations.add(destination)
        parsed.append((source, destination, gate))
    return parsed


class PatchSkipFusion(nn.Module):
    """Fuse one earlier patch-token state into a later DiT state.

    ``scalar``, ``channel``, and dynamic per-token gates are zero-initialized,
    so adding them to a pretrained checkpoint is an exact no-op at step zero.
    ``add`` is the explicit ungated ablation and therefore changes the state
    immediately.
    """

    def __init__(
        self,
        hidden_size: int,
        gate_type: str = "scalar",
        token_hidden_dim: int = 128,
        normalize: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.gate_type = str(gate_type).lower()
        self.normalize = bool(normalize)
        if self.gate_type not in PATCH_SKIP_GATE_TYPES:
            raise ValueError(
                "patch skip gate must be scalar|channel|token|add, got "
                f"{self.gate_type!r}"
            )
        if int(token_hidden_dim) < 1:
            raise ValueError("patch skip token_hidden_dim must be >= 1")

        # Parameter-free pre-normalization prevents a long skip from changing
        # feature scale merely because its source comes from a shallower block.
        self.source_norm = (
            nn.LayerNorm(self.hidden_size, elementwise_affine=False)
            if self.normalize
            else nn.Identity()
        )
        self.destination_norm = (
            nn.LayerNorm(self.hidden_size, elementwise_affine=False)
            if self.normalize
            else nn.Identity()
        )
        self.gate = None
        self.token_gate = None
        if self.gate_type == "scalar":
            self.gate = nn.Parameter(torch.zeros(1))
        elif self.gate_type == "channel":
            self.gate = nn.Parameter(torch.zeros(self.hidden_size))
        elif self.gate_type == "token":
            self.token_gate = nn.Sequential(
                nn.Linear(2 * self.hidden_size, int(token_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(token_hidden_dim), 1),
            )
            nn.init.zeros_(self.token_gate[-1].weight)
            nn.init.zeros_(self.token_gate[-1].bias)

    def forward(
        self,
        destination: torch.Tensor,
        source: torch.Tensor,
    ):
        if tuple(destination.shape) != tuple(source.shape):
            raise ValueError(
                "patch skip source and destination shapes must match, got "
                f"{tuple(source.shape)} and {tuple(destination.shape)}"
            )
        if destination.dim() != 3 or destination.shape[-1] != self.hidden_size:
            raise ValueError(
                "patch skip states must be [B*V,L,H] with "
                f"H={self.hidden_size}, got {tuple(destination.shape)}"
            )

        source_value = self.source_norm(source)
        if self.gate_type == "add":
            effective_gate = destination.new_ones(1)
        elif self.gate_type == "token":
            effective_gate = torch.tanh(
                self.token_gate(
                    torch.cat(
                        [
                            self.destination_norm(destination),
                            source_value,
                        ],
                        dim=-1,
                    )
                )
            )
        else:
            effective_gate = torch.tanh(self.gate).to(
                device=destination.device,
                dtype=destination.dtype,
            )
            if self.gate_type == "channel":
                effective_gate = effective_gate.view(1, 1, -1)

        update = source_value * effective_gate
        output = destination + update
        gate_float = effective_gate.detach().float()
        update_rms = update.detach().float().square().mean().sqrt()
        destination_rms = (
            destination.detach().float().square().mean().sqrt()
        )
        diagnostics = {
            "gate_mean": gate_float.mean(),
            "gate_abs_mean": gate_float.abs().mean(),
            "gate_std": gate_float.std(unbiased=False),
            "update_to_destination_rms": (
                update_rms / destination_rms.clamp_min(1e-8)
            ),
        }
        return output, diagnostics


class PatchSkipRouter(nn.Module):
    """Own and route a configurable set of acyclic patch-level DiT skips."""

    def __init__(
        self,
        hidden_size: int,
        patch_depth: int,
        connections: str,
        default_gate: str = "scalar",
        token_hidden_dim: int = 128,
        normalize: bool = True,
    ):
        super().__init__()
        self.specs = tuple(
            parse_patch_skip_connections(
                connections,
                default_gate,
                patch_depth,
            )
        )
        if not self.specs:
            raise ValueError(
                "patch skip routing requires at least one connection"
            )
        self.fusions = nn.ModuleDict()
        self._source_blocks = set()
        self._destination_keys = {}
        for source, destination, gate_type in self.specs:
            key = f"b{source}_to_b{destination}"
            self.fusions[key] = PatchSkipFusion(
                hidden_size,
                gate_type=gate_type,
                token_hidden_dim=token_hidden_dim,
                normalize=normalize,
            )
            self._source_blocks.add(source)
            self._destination_keys[destination] = key

    def is_source(self, block_number: int) -> bool:
        return int(block_number) in self._source_blocks

    def has_destination(self, block_number: int) -> bool:
        return int(block_number) in self._destination_keys

    def save_after(
        self,
        block_number: int,
        state: torch.Tensor,
        saved_states: dict,
    ) -> None:
        if self.is_source(block_number):
            saved_states[int(block_number)] = state

    def fuse_before(
        self,
        block_number: int,
        state: torch.Tensor,
        saved_states: dict,
    ):
        key = self._destination_keys.get(int(block_number))
        if key is None:
            return state, None
        source = next(
            source
            for source, destination, _ in self.specs
            if destination == int(block_number)
        )
        if source not in saved_states:
            raise RuntimeError(
                f"patch skip source block {source} was not captured before "
                f"destination block {block_number}"
            )
        state, diagnostics = self.fusions[key](
            state,
            saved_states[source],
        )
        return state, (key, diagnostics)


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
            worldrope: bool = False,
            worldrope_kwargs: dict = None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        # patch_pos_enc=worldrope: WorldRoPE (arXiv:2610.16337) REPLACES the per-view 2D image RoPE of this
        # attention: per-token Gaussian depth supports + expected rotary operator across views.
        self.worldrope = None
        if worldrope:
            from .worldrope import WorldRoPE
            self.worldrope = WorldRoPE(dim, num_heads, **(worldrope_kwargs or {}))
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

    def _project_image_query(self, x: torch.Tensor) -> torch.Tensor:
        """Project a replacement query through the complete wrapped module.

        Calling ``qkv_x`` rather than slicing its raw weight is essential when
        the fused projection is LoRA- or distributed-module wrapped: adapters,
        dropout, hooks, and sharding live in ``forward``.
        """
        return self.qkv_x(x)[..., :self.dim]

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
            view_attention_matrix=None,
            view_key_valid_mask: torch.Tensor = None,
            view_query_valid_mask: torch.Tensor = None,
            wrapped_reference_view: bool = False,
            reference_attention_mode: str = "global",
            wrapped_attention_mode: str = "global",
            patch_correspondence_indices: torch.Tensor = None,
            patch_correspondence_valid: torch.Tensor = None,
            grid_width: int = None,
            local_neighbourhood: int = 3,
            local_attention_logit_bias: float = 0.0,
            render_query_x: torch.Tensor = None,
            render_query_mask: torch.Tensor = None,
            render_reference_query_x: torch.Tensor = None,
            worldrope_w2cs: torch.Tensor = None,
            worldrope_Ks: torch.Tensor = None,
            worldrope_image_hw: Tuple[int, int] = None,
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
        if render_query_x is not None:
            if not joint_views or num_views < 2:
                raise ValueError(
                    "render query override requires merged multi-view attention"
                )
            expected = (By, Nx, C)
            if tuple(render_query_x.shape) != expected:
                raise ValueError(
                    "render query override must be "
                    f"{expected}, got {tuple(render_query_x.shape)}"
                )
            render_query = self._project_image_query(
                render_query_x
            ).reshape(
                By,
                Nx,
                self.num_heads,
                self.head_dim,
            )
            render_query = self.q_norm_x(render_query)
            if render_query_mask is None or tuple(
                render_query_mask.shape
            ) != (By, Nx):
                actual = (
                    None
                    if render_query_mask is None
                    else tuple(render_query_mask.shape)
                )
                raise ValueError(
                    "render query override mask must be "
                    f"{(By, Nx)}, got {actual}"
                )
            render_query_mask = render_query_mask.to(
                device=x.device,
                dtype=torch.bool,
            )
        elif render_query_mask is not None:
            raise ValueError(
                "render query override mask requires render_query_x"
            )
        if (
            render_query_x is not None
            and render_reference_query_x is not None
        ):
            raise ValueError(
                "full render-query replacement and reference-only render "
                "queries are mutually exclusive"
            )
        render_reference_query = None
        if render_reference_query_x is not None:
            if not joint_views or num_views < 2:
                raise ValueError(
                    "reference-only render queries require merged "
                    "multi-view attention"
                )
            expected = (By, Nx, C)
            if tuple(render_reference_query_x.shape) != expected:
                raise ValueError(
                    "reference-only render query input must be "
                    f"{expected}, got "
                    f"{tuple(render_reference_query_x.shape)}"
                )
            render_reference_query = self._project_image_query(
                render_reference_query_x
            ).reshape(
                By,
                Nx,
                self.num_heads,
                self.head_dim,
            )
            render_reference_query = self.q_norm_x(
                render_reference_query
            )

        # Note the batch: image tokens are at B (== B*V), text at By. Using B here would be a
        # shape error at V>1 and a silent no-op at V=1.
        if text_on:
            qkv_y = self.qkv_y(y).reshape(By, Ny, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
            qy, ky, vy = qkv_y[0], qkv_y[1], qkv_y[2]
            qy = self.q_norm_y(qy)
            ky = self.k_norm_y(ky)

        if self.worldrope is not None:
            if text_on or not joint_views or render_query_x is not None or render_reference_query_x is not None:
                raise ValueError("patch_pos_enc=worldrope supports image-only joint multi-view attention "
                                 "(no text stream, no render/reference query overrides)")
            if worldrope_w2cs is None or worldrope_Ks is None or worldrope_image_hw is None or grid_width is None:
                raise ValueError("patch_pos_enc=worldrope needs worldrope_w2cs, worldrope_Ks, image size and grid")
            # Gaussian supports from the pre-QKV tokens, one sequence per sample: [B, V*N, C]
            worldrope_supports = self.worldrope.predict_supports(x.reshape(By, num_views * Nx, C))
        else:
            qx, kx = apply_rotary_emb(qx, kx, freqs_cis=pos_img)
        if render_query_x is not None:
            render_query, _ = apply_rotary_emb(
                render_query,
                render_query,
                freqs_cis=pos_img,
            )
            qx_by_view = qx.reshape(
                By,
                num_views,
                Nx,
                self.num_heads,
                self.head_dim,
            )
            selected_render_query = torch.where(
                render_query_mask[:, :, None, None],
                render_query,
                qx_by_view[:, 0],
            )
            qx = torch.cat(
                [
                    selected_render_query.unsqueeze(1),
                    qx_by_view[:, 1:],
                ],
                dim=1,
            ).reshape_as(qx)
        if render_reference_query is not None:
            render_reference_query, _ = apply_rotary_emb(
                render_reference_query,
                render_reference_query,
                freqs_cis=pos_img,
            )
            render_reference_query = render_reference_query.transpose(1, 2)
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
        local_attention = (
            reference_attention_mode != "global"
            or wrapped_attention_mode != "global"
        )
        if (
            view_attention_policy != "legacy"
            or local_attention
            or render_reference_query is not None
        ):
            if text_on:
                raise ValueError(
                    "directional/local view attention policies are image-only"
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
                view_key_valid_mask=view_key_valid_mask,
                view_query_valid_mask=view_query_valid_mask,
                isolate_refs=isolate_refs,
                view_attention_matrix=view_attention_matrix,
                wrapped_reference_view=wrapped_reference_view,
                reference_attention_mode=reference_attention_mode,
                wrapped_attention_mode=wrapped_attention_mode,
                patch_correspondence_indices=(
                    patch_correspondence_indices
                ),
                patch_correspondence_valid=patch_correspondence_valid,
                grid_width=grid_width,
                local_neighbourhood=local_neighbourhood,
                local_attention_logit_bias=local_attention_logit_bias,
                render_reference_query=render_reference_query,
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
        elif self.worldrope is not None:
            if attn_mask is not None:
                raise ValueError("patch_pos_enc=worldrope does not support attention masks")
            out_joint = self.worldrope.attention(
                q_joint, k_joint, v_joint, worldrope_supports, worldrope_w2cs, worldrope_Ks,
                patches_x=grid_width, patches_y=Nx // grid_width,
                image_width=worldrope_image_hw[1], image_height=worldrope_image_hw[0],
            )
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

    def forward_sparse_views(
        self,
        x_views,
        pos_views,
        *,
        policy: str,
        view_attention_matrix=None,
        view_token_indices=None,
        wrapped_reference_view: bool = False,
        reference_attention_mode: str = "global",
        wrapped_attention_mode: str = "global",
        patch_correspondence_indices: torch.Tensor = None,
        patch_correspondence_valid: torch.Tensor = None,
        dense_tokens_per_view: int = None,
        grid_width: int = None,
        local_neighbourhood: int = 3,
        local_attention_logit_bias: float = 0.0,
        render_query_x: torch.Tensor = None,
        render_query_mask: torch.Tensor = None,
    ):
        """Image-only attention over per-view variable token counts.

        Each entry is ``[1,N_v,C]`` and may use a different ``N_v``. Invalid
        wrapped patches are absent rather than represented by masked dense
        tokens. The caller must gather ``pos_views`` from the original full
        2D grid before invoking this method.
        """
        num_views = len(x_views)
        if len(pos_views) != num_views:
            raise ValueError("x_views and pos_views must have equal length")
        if view_token_indices is None:
            view_token_indices = [
                torch.arange(
                    view.shape[1],
                    device=view.device,
                    dtype=torch.long,
                )
                for view in x_views
            ]
        if len(view_token_indices) != num_views:
            raise ValueError(
                "one dense-grid token-index vector is required per sparse view"
            )
        if dense_tokens_per_view is None:
            dense_tokens_per_view = max(
                (int(indices.max()) + 1 if indices.numel() else 0)
                for indices in view_token_indices
            )
        custom_matrix = (
            parse_view_attention_matrix(view_attention_matrix, num_views)
            if policy == "custom"
            else None
        )
        if render_query_x is not None:
            if num_views < 2:
                raise ValueError(
                    "sparse render query override requires multiple views"
                )
            expected = tuple(x_views[0].shape)
            if tuple(render_query_x.shape) != expected:
                raise ValueError(
                    "sparse render query override must match the render "
                    f"segment {expected}, got {tuple(render_query_x.shape)}"
                )
            if render_query_mask is None or tuple(
                render_query_mask.shape
            ) != expected[:2]:
                actual = (
                    None
                    if render_query_mask is None
                    else tuple(render_query_mask.shape)
                )
                raise ValueError(
                    "sparse render query mask must be "
                    f"{expected[:2]}, got {actual}"
                )
            render_query_mask = render_query_mask.to(
                device=render_query_x.device,
                dtype=torch.bool,
            )
        elif render_query_mask is not None:
            raise ValueError(
                "sparse render query mask requires render_query_x"
            )
        q_views = []
        k_views = []
        v_views = []
        for view, pos in zip(x_views, pos_views):
            if view.dim() != 3 or view.shape[0] != 1:
                raise ValueError(
                    "sparse view attention expects [1,N,C] tensors"
                )
            token_count = view.shape[1]
            if pos.shape[0] != token_count:
                raise ValueError(
                    f"position count {pos.shape[0]} != tokens {token_count}"
                )
            qkv = self.qkv_x(view).reshape(
                1,
                token_count,
                3,
                self.num_heads,
                self.head_dim,
            ).permute(2, 0, 1, 3, 4)
            query, key, value = qkv[0], qkv[1], qkv[2]
            query = self.q_norm_x(query)
            key = self.k_norm_x(key)
            if token_count:
                query, key = apply_rotary_emb(
                    query,
                    key,
                    freqs_cis=pos,
                )
            q_views.append(query.transpose(1, 2))
            k_views.append(key.transpose(1, 2))
            v_views.append(value.transpose(1, 2))
        if render_query_x is not None:
            render_query = self._project_image_query(
                render_query_x
            ).reshape(
                1,
                render_query_x.shape[1],
                self.num_heads,
                self.head_dim,
            )
            render_query = self.q_norm_x(render_query)
            if render_query_x.shape[1]:
                render_query, _ = apply_rotary_emb(
                    render_query,
                    render_query,
                    freqs_cis=pos_views[0],
                )
            render_query = render_query.transpose(1, 2)
            q_views[0] = torch.where(
                render_query_mask[:, None, :, None],
                render_query,
                q_views[0],
            )

        outputs = []
        for query_view in range(num_views):
            query = q_views[query_view]
            query_count = query.shape[2]
            if query_count == 0:
                outputs.append(x_views[query_view].new_zeros(
                    x_views[query_view].shape
                ))
                continue
            sources = view_attention_sources(
                policy,
                query_view,
                num_views,
                view_attention_matrix=custom_matrix,
            )
            sources = [
                source
                for source in sources
                if k_views[source].shape[2] > 0
            ]
            if not sources:
                attention_output = query.new_zeros(
                    1,
                    self.num_heads,
                    query_count,
                    self.head_dim,
                )
            else:
                mask_parts = []
                local_bias_parts = []
                query_dependent = False
                local_bias_applies = False
                for source in sources:
                    local_mask = _local_source_key_mask(
                        query_view=query_view,
                        source_view=source,
                        num_views=num_views,
                        wrapped_reference_view=wrapped_reference_view,
                        reference_attention_mode=reference_attention_mode,
                        wrapped_attention_mode=wrapped_attention_mode,
                        correspondence_indices=patch_correspondence_indices,
                        correspondence_valid=patch_correspondence_valid,
                        query_token_indices=view_token_indices[query_view],
                        key_token_indices=view_token_indices[source],
                        dense_tokens_per_view=dense_tokens_per_view,
                        grid_width=grid_width,
                        neighbourhood=local_neighbourhood,
                    )
                    if local_mask is None:
                        allowed = torch.ones(
                            1,
                            query_count,
                            k_views[source].shape[2],
                            dtype=torch.bool,
                            device=query.device,
                        )
                        mask_parts.append(allowed)
                        local_bias_parts.append(torch.zeros_like(allowed))
                    else:
                        query_dependent = True
                        local_bias_applies = True
                        mask_parts.append(local_mask)
                        local_bias_parts.append(local_mask)
                attention_mask = (
                    torch.cat(mask_parts, dim=2)[:, None]
                    if query_dependent
                    else None
                )
                if (
                    attention_mask is not None
                    and local_bias_applies
                    and local_attention_logit_bias != 0.0
                ):
                    local_bias_mask = torch.cat(
                        local_bias_parts,
                        dim=2,
                    )[:, None]
                    allowed_mask = attention_mask
                    attention_mask = torch.zeros(
                        allowed_mask.shape,
                        device=query.device,
                        dtype=query.dtype,
                    ).masked_fill(
                        ~allowed_mask,
                        -float("inf"),
                    )
                    attention_mask = attention_mask + (
                        local_bias_mask.to(query.dtype)
                        * float(local_attention_logit_bias)
                    )
                attention_output = F.scaled_dot_product_attention(
                    query,
                    torch.cat(
                        [k_views[source] for source in sources],
                        dim=2,
                    ),
                    torch.cat(
                        [v_views[source] for source in sources],
                        dim=2,
                    ),
                    dropout_p=0.0,
                    attn_mask=attention_mask,
                )
            attention_output = attention_output.transpose(1, 2).reshape(
                1,
                query_count,
                self.dim,
            )
            outputs.append(
                self.proj_drop_x(self.proj_x(attention_output))
            )
        return outputs

    def forward_sparse_packed(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        view_lengths,
        *,
        policy: str,
        view_attention_matrix=None,
        backend: str,
        view_token_indices=None,
        wrapped_reference_view: bool = False,
        reference_attention_mode: str = "global",
        wrapped_attention_mode: str = "global",
        patch_correspondence_indices: torch.Tensor = None,
        patch_correspondence_valid: torch.Tensor = None,
        dense_tokens_per_view: int = None,
        grid_width: int = None,
        local_neighbourhood: int = 3,
        local_attention_logit_bias: float = 0.0,
        render_query_x=None,
        render_query_mask=None,
    ) -> torch.Tensor:
        """Batch-aware ragged attention over packed sparse image views.

        Tokens are laid out sample-major and view-minor. ``view_lengths[b][v]``
        defines every segment, and attention calls are packed with cumulative
        sample lengths so no token can cross a sample boundary.
        """
        if x.dim() != 2:
            raise ValueError("packed sparse attention expects [tokens,C]")
        batch = len(view_lengths)
        if batch < 1:
            raise ValueError("packed sparse attention needs at least one sample")
        num_views = len(view_lengths[0])
        if num_views < 1 or any(
            len(sample_lengths) != num_views
            for sample_lengths in view_lengths
        ):
            raise ValueError("all sparse samples must have equal view count")
        lengths = tuple(
            tuple(int(length) for length in sample_lengths)
            for sample_lengths in view_lengths
        )
        if any(length < 0 for sample in lengths for length in sample):
            raise ValueError("sparse view lengths cannot be negative")
        total_tokens = sum(length for sample in lengths for length in sample)
        if total_tokens != x.shape[0] or pos.shape[0] != total_tokens:
            raise ValueError(
                "packed sparse token/position count does not match layout: "
                f"x={x.shape[0]}, pos={pos.shape[0]}, layout={total_tokens}"
            )
        if view_token_indices is None:
            view_token_indices = tuple(
                tuple(
                    torch.arange(
                        length,
                        device=x.device,
                        dtype=torch.long,
                    )
                    for length in sample_lengths
                )
                for sample_lengths in lengths
            )
        if len(view_token_indices) != batch or any(
            len(sample_indices) != num_views
            for sample_indices in view_token_indices
        ):
            raise ValueError(
                "packed sparse attention needs token indices for every "
                "sample/view segment"
            )
        if dense_tokens_per_view is None:
            dense_tokens_per_view = max(
                (
                    int(indices.max()) + 1
                    if indices.numel()
                    else 0
                )
                for sample_indices in view_token_indices
                for indices in sample_indices
            )
        local_attention = (
            reference_attention_mode != "global"
            or wrapped_attention_mode != "global"
        )
        if local_attention and backend != "sdpa":
            raise ValueError(
                "packed local patch attention requires the sdpa backend"
            )

        segment_slices = []
        cursor = 0
        for sample_lengths in lengths:
            sample_slices = []
            for length in sample_lengths:
                sample_slices.append(slice(cursor, cursor + length))
                cursor += length
            segment_slices.append(tuple(sample_slices))
        if render_query_x is not None:
            if len(render_query_x) != batch:
                raise ValueError(
                    "packed render query override needs one tensor per sample"
                )
            if render_query_mask is None or len(render_query_mask) != batch:
                raise ValueError(
                    "packed render query override needs one mask per sample"
                )
            for sample_index, query_input in enumerate(render_query_x):
                expected = (
                    lengths[sample_index][0],
                    self.dim,
                )
                if tuple(query_input.shape) != expected:
                    raise ValueError(
                        "packed render query override must be "
                        f"{expected}, got {tuple(query_input.shape)}"
                    )
                if tuple(render_query_mask[sample_index].shape) != (
                    expected[0],
                ):
                    raise ValueError(
                        "packed render query mask must be "
                        f"{(expected[0],)}, got "
                        f"{tuple(render_query_mask[sample_index].shape)}"
                    )
        elif render_query_mask is not None:
            raise ValueError(
                "packed render query mask requires render_query_x"
            )

        qkv = self.qkv_x(x).reshape(
            total_tokens,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(1, 0, 2, 3)
        query, key, value = qkv[0], qkv[1], qkv[2]
        query = self.q_norm_x(query)
        key = self.k_norm_x(key)
        if total_tokens:
            query, key = apply_rotary_emb(
                query.unsqueeze(0),
                key.unsqueeze(0),
                freqs_cis=pos,
            )
            query = query.squeeze(0)
            key = key.squeeze(0)
        if render_query_x is not None:
            query_segments = []
            for sample_index, sample_slices in enumerate(segment_slices):
                for view_index, segment_slice in enumerate(sample_slices):
                    if view_index != 0:
                        query_segments.append(query[segment_slice])
                        continue
                    query_input = render_query_x[sample_index]
                    render_query = self._project_image_query(
                        query_input
                    ).reshape(
                        query_input.shape[0],
                        self.num_heads,
                        self.head_dim,
                    )
                    render_query = self.q_norm_x(render_query)
                    if query_input.shape[0]:
                        render_pos = pos[segment_slice]
                        render_query, _ = apply_rotary_emb(
                            render_query.unsqueeze(0),
                            render_query.unsqueeze(0),
                            freqs_cis=render_pos,
                        )
                        render_query = render_query.squeeze(0)
                    query_mask = render_query_mask[sample_index].to(
                        device=x.device,
                        dtype=torch.bool,
                    )
                    query_segments.append(torch.where(
                        query_mask[:, None, None],
                        render_query,
                        query[segment_slice],
                    ))
            query = torch.cat(query_segments, dim=0)

        custom_matrix = (
            parse_view_attention_matrix(view_attention_matrix, num_views)
            if policy == "custom"
            else None
        )
        sources_by_view = [
            tuple(
                view_attention_sources(
                    policy,
                    query_view,
                    num_views,
                    view_attention_matrix=custom_matrix,
                )
            )
            for query_view in range(num_views)
        ]
        output_segments = [None] * (batch * num_views)

        if backend == "sdpa":
            for sample_index in range(batch):
                for query_view, sources in enumerate(sources_by_view):
                    segment_index = sample_index * num_views + query_view
                    query_part = query[
                        segment_slices[sample_index][query_view]
                    ]
                    if query_part.shape[0] == 0:
                        output_segments[segment_index] = query_part
                        continue
                    key_parts = [
                        key[segment_slices[sample_index][source]]
                        for source in sources
                        if lengths[sample_index][source] > 0
                    ]
                    value_parts = [
                        value[segment_slices[sample_index][source]]
                        for source in sources
                        if lengths[sample_index][source] > 0
                    ]
                    if not key_parts:
                        output_segments[segment_index] = torch.zeros_like(
                            query_part
                        )
                        continue
                    mask_parts = []
                    local_bias_parts = []
                    query_dependent = False
                    local_bias_applies = False
                    for source in sources:
                        if lengths[sample_index][source] <= 0:
                            continue
                        local_mask = _local_source_key_mask(
                            query_view=query_view,
                            source_view=source,
                            num_views=num_views,
                            wrapped_reference_view=wrapped_reference_view,
                            reference_attention_mode=reference_attention_mode,
                            wrapped_attention_mode=wrapped_attention_mode,
                            correspondence_indices=(
                                patch_correspondence_indices[
                                    sample_index:sample_index + 1
                                ]
                                if patch_correspondence_indices is not None
                                else None
                            ),
                            correspondence_valid=(
                                patch_correspondence_valid[
                                    sample_index:sample_index + 1
                                ]
                                if patch_correspondence_valid is not None
                                else None
                            ),
                            query_token_indices=(
                                view_token_indices[sample_index][query_view]
                            ),
                            key_token_indices=(
                                view_token_indices[sample_index][source]
                            ),
                            dense_tokens_per_view=dense_tokens_per_view,
                            grid_width=grid_width,
                            neighbourhood=local_neighbourhood,
                        )
                        if local_mask is None:
                            allowed = torch.ones(
                                1,
                                query_part.shape[0],
                                lengths[sample_index][source],
                                dtype=torch.bool,
                                device=x.device,
                            )
                            mask_parts.append(allowed)
                            local_bias_parts.append(
                                torch.zeros_like(allowed)
                            )
                        else:
                            query_dependent = True
                            local_bias_applies = True
                            mask_parts.append(local_mask)
                            local_bias_parts.append(local_mask)
                    attention_mask = (
                        torch.cat(mask_parts, dim=2)[:, None]
                        if query_dependent
                        else None
                    )
                    if (
                        attention_mask is not None
                        and local_bias_applies
                        and local_attention_logit_bias != 0.0
                    ):
                        local_bias_mask = torch.cat(
                            local_bias_parts,
                            dim=2,
                        )[:, None]
                        allowed_mask = attention_mask
                        attention_mask = torch.zeros(
                            allowed_mask.shape,
                            device=x.device,
                            dtype=query.dtype,
                        ).masked_fill(
                            ~allowed_mask,
                            -float("inf"),
                        )
                        attention_mask = attention_mask + (
                            local_bias_mask.to(query.dtype)
                            * float(local_attention_logit_bias)
                        )
                    attention = F.scaled_dot_product_attention(
                        query_part.transpose(0, 1).unsqueeze(0),
                        torch.cat(key_parts, dim=0).transpose(
                            0, 1
                        ).unsqueeze(0),
                        torch.cat(value_parts, dim=0).transpose(
                            0, 1
                        ).unsqueeze(0),
                        dropout_p=0.0,
                        attn_mask=attention_mask,
                    )
                    output_segments[segment_index] = (
                        attention.squeeze(0).transpose(0, 1)
                    )
        elif backend == "flash":
            # Query views with the same source set can share one packed varlen
            # call. In the common full-joint policy this becomes exactly one
            # block-diagonal self-attention call for the whole local batch.
            query_groups = {}
            for query_view, sources in enumerate(sources_by_view):
                query_groups.setdefault(sources, []).append(query_view)
            for sources, query_views in query_groups.items():
                if not sources:
                    for sample_index in range(batch):
                        for query_view in query_views:
                            segment_index = (
                                sample_index * num_views + query_view
                            )
                            source = query[
                                segment_slices[sample_index][query_view]
                            ]
                            output_segments[segment_index] = (
                                torch.zeros_like(source)
                            )
                    continue

                packed_queries = []
                packed_keys = []
                packed_values = []
                active_samples = []
                query_lengths = []
                key_lengths = []
                for sample_index in range(batch):
                    query_parts = [
                        query[segment_slices[sample_index][query_view]]
                        for query_view in query_views
                    ]
                    key_parts = [
                        key[segment_slices[sample_index][source]]
                        for source in sources
                        if lengths[sample_index][source] > 0
                    ]
                    value_parts = [
                        value[segment_slices[sample_index][source]]
                        for source in sources
                        if lengths[sample_index][source] > 0
                    ]
                    query_length = sum(
                        lengths[sample_index][query_view]
                        for query_view in query_views
                    )
                    key_length = sum(
                        lengths[sample_index][source]
                        for source in sources
                    )
                    if query_length == 0:
                        continue
                    if key_length == 0:
                        for query_view, query_part in zip(
                            query_views, query_parts
                        ):
                            output_segments[
                                sample_index * num_views + query_view
                            ] = torch.zeros_like(query_part)
                        continue
                    packed_queries.append(torch.cat(query_parts, dim=0))
                    packed_keys.append(torch.cat(key_parts, dim=0))
                    packed_values.append(torch.cat(value_parts, dim=0))
                    active_samples.append(sample_index)
                    query_lengths.append(query_length)
                    key_lengths.append(key_length)

                if not active_samples:
                    continue
                query_cumulative = [0]
                key_cumulative = [0]
                for query_length, key_length in zip(
                    query_lengths, key_lengths
                ):
                    query_cumulative.append(
                        query_cumulative[-1] + query_length
                    )
                    key_cumulative.append(
                        key_cumulative[-1] + key_length
                    )
                cu_query = torch.tensor(
                    query_cumulative,
                    dtype=torch.int32,
                    device=x.device,
                )
                cu_key = torch.tensor(
                    key_cumulative,
                    dtype=torch.int32,
                    device=x.device,
                )
                packed_output = packed_variable_length_attention(
                    torch.cat(packed_queries, dim=0),
                    torch.cat(packed_keys, dim=0),
                    torch.cat(packed_values, dim=0),
                    cu_query,
                    cu_key,
                    max(query_lengths),
                    max(key_lengths),
                    backend="flash",
                )
                output_cursor = 0
                for sample_index, query_length in zip(
                    active_samples, query_lengths
                ):
                    sample_output = packed_output[
                        output_cursor:output_cursor + query_length
                    ]
                    output_cursor += query_length
                    view_cursor = 0
                    for query_view in query_views:
                        view_length = lengths[sample_index][query_view]
                        output_segments[
                            sample_index * num_views + query_view
                        ] = sample_output[
                            view_cursor:view_cursor + view_length
                        ]
                        view_cursor += view_length
        else:
            raise ValueError(
                "sparse attention backend must be sdpa|flash, got "
                f"{backend!r}"
            )

        if any(output is None for output in output_segments):
            raise RuntimeError("sparse attention failed to produce every view")
        output = torch.cat(output_segments, dim=0).reshape(
            total_tokens,
            self.dim,
        )
        return self.proj_drop_x(self.proj_x(output))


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
        view_attention_matrix=None,
        view_key_valid_mask: torch.Tensor = None,
        view_query_valid_mask: torch.Tensor = None,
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
                view_key_valid_mask=view_key_valid_mask,
                view_query_valid_mask=view_query_valid_mask,
                isolate_refs=isolate_refs,
                view_attention_matrix=view_attention_matrix,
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
        render_query_detach_source=False,
        patch_pos_enc="rope2d",
        worldrope_kwargs=None,
        patch_size=16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.groups = groups
        if patch_pos_enc not in ("rope2d", "worldrope"):
            raise ValueError(f"patch_pos_enc must be rope2d|worldrope, got {patch_pos_enc!r}")
        self.patch_pos_enc = patch_pos_enc
        self.patch_size = int(patch_size)
        self.head_dim = hidden_size // groups
        self.render_query_detach_source = bool(
            render_query_detach_source
        )

        self.norm_x1 = RMSNorm(hidden_size, eps=1e-6)
        self.norm_y1 = RMSNorm(hidden_size, eps=1e-6)

        self.attn = MMDiTJointAttention(hidden_size, num_heads=groups, qkv_bias=False,
                                        worldrope=patch_pos_enc == "worldrope", worldrope_kwargs=worldrope_kwargs)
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

    def _dense_render_query_from_wrapped(
        self,
        x,
        x_norm,
        shift_msa_x,
        scale_msa_x,
        num_views,
        wrapped_valid_mask,
    ):
        if num_views != 3 or x.shape[0] % num_views:
            raise ValueError(
                "wrapped render queries require exactly three views"
            )
        batch = x.shape[0] // num_views
        expected = (batch, x.shape[1])
        if wrapped_valid_mask is None or tuple(
            wrapped_valid_mask.shape
        ) != expected:
            actual = (
                None
                if wrapped_valid_mask is None
                else tuple(wrapped_valid_mask.shape)
            )
            raise ValueError(
                "wrapped render-query validity must be "
                f"{expected}, got {actual}"
            )
        valid = wrapped_valid_mask.to(device=x.device, dtype=torch.bool)
        raw_views = x.reshape(
            batch,
            num_views,
            x.shape[1],
            x.shape[2],
        )
        normalized_views = x_norm.reshape_as(raw_views)
        render_shift = shift_msa_x.reshape(
            batch,
            num_views,
            1,
            x.shape[2],
        )[:, 0]
        render_scale = scale_msa_x.reshape(
            batch,
            num_views,
            1,
            x.shape[2],
        )[:, 0]
        # Invalid wrapped tokens must not enter normalization: torch.where can
        # otherwise propagate NaNs from the unselected branch during backward.
        wrapped_source = raw_views[:, -1]
        if self.render_query_detach_source:
            wrapped_source = wrapped_source.detach()
        wrapped_safe = torch.where(
            valid.unsqueeze(-1),
            wrapped_source,
            torch.zeros_like(wrapped_source),
        )
        wrapped_for_render = apply_adaln(
            self.norm_x1(wrapped_safe),
            render_shift,
            render_scale,
        )
        return torch.where(
            valid.unsqueeze(-1),
            wrapped_for_render,
            normalized_views[:, 0],
        )

    def _sparse_render_query_from_wrapped(
        self,
        x_views,
        normalized,
        modulations,
        view_token_indices,
    ):
        if len(x_views) != 3 or view_token_indices is None:
            raise ValueError(
                "sparse wrapped render queries require three indexed views"
            )
        wrapped_indices = view_token_indices[-1]
        if wrapped_indices.shape != (x_views[-1].shape[1],):
            raise ValueError(
                "wrapped sparse token indices do not match token count"
            )
        render_shift, render_scale = modulations[0][:2]
        wrapped_source = x_views[-1]
        if self.render_query_detach_source:
            wrapped_source = wrapped_source.detach()
        wrapped_for_render = apply_adaln(
            self.norm_x1(wrapped_source),
            render_shift,
            render_scale,
        )
        render_query_mask = torch.zeros(
            1,
            x_views[0].shape[1],
            dtype=torch.bool,
            device=x_views[0].device,
        ).index_fill(1, wrapped_indices, True)
        return (
            normalized[0].index_copy(
                1,
                wrapped_indices,
                wrapped_for_render,
            ),
            render_query_mask,
        )

    def _packed_render_queries_from_wrapped(
        self,
        x,
        normalized,
        modulation,
        view_lengths,
        view_token_indices,
    ):
        batch = len(view_lengths)
        if batch < 1 or any(len(lengths) != 3 for lengths in view_lengths):
            raise ValueError(
                "packed wrapped render queries require three views per sample"
            )
        if view_token_indices is None or len(view_token_indices) != batch:
            raise ValueError(
                "packed wrapped render queries require per-sample indices"
            )
        shift_msa, scale_msa = modulation[:2]
        outputs = []
        masks = []
        cursor = 0
        for sample_index, lengths in enumerate(view_lengths):
            render_length, reference_length, wrapped_length = (
                int(length) for length in lengths
            )
            render_slice = slice(cursor, cursor + render_length)
            cursor += render_length
            cursor += reference_length
            wrapped_slice = slice(cursor, cursor + wrapped_length)
            cursor += wrapped_length
            wrapped_indices = view_token_indices[sample_index][-1]
            if wrapped_indices.shape != (wrapped_length,):
                raise ValueError(
                    "packed wrapped token indices do not match token count"
                )
            render_shift = shift_msa[sample_index * 3]
            render_scale = scale_msa[sample_index * 3]
            wrapped_source = x[wrapped_slice]
            if self.render_query_detach_source:
                wrapped_source = wrapped_source.detach()
            wrapped_for_render = apply_adaln(
                self.norm_x1(wrapped_source),
                render_shift,
                render_scale,
            )
            outputs.append(
                normalized[render_slice].index_copy(
                    0,
                    wrapped_indices,
                    wrapped_for_render,
                )
            )
            masks.append(torch.zeros(
                render_length,
                dtype=torch.bool,
                device=x.device,
            ).index_fill(0, wrapped_indices, True))
        if cursor != x.shape[0]:
            raise ValueError(
                "packed wrapped query layout does not cover every token"
            )
        return tuple(outputs), tuple(masks)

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
        view_attention_matrix=None,
        view_key_valid_mask=None,
        view_query_valid_mask=None,
        wrapped_reference_view=False,
        reference_attention_mode="global",
        wrapped_attention_mode="global",
        patch_correspondence_indices=None,
        patch_correspondence_valid=None,
        local_neighbourhood=3,
        local_attention_logit_bias=0.0,
        render_query_from_wrapped=False,
        wrapped_render_query_valid_mask=None,
        render_reference_query_x=None,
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
        render_query_x = None
        render_query_mask = None
        if render_query_from_wrapped:
            render_query_x = self._dense_render_query_from_wrapped(
                x,
                x_norm,
                shift_msa_x,
                scale_msa_x,
                num_views,
                wrapped_render_query_valid_mask,
            )
            render_query_mask = wrapped_render_query_valid_mask
        normalized_render_reference_query = None
        if render_reference_query_x is not None:
            if num_views < 2 or x.shape[0] % num_views:
                raise ValueError(
                    "reference-only render queries require multiple "
                    "b-major view rows"
                )
            expected = (
                x.shape[0] // num_views,
                x.shape[1],
                x.shape[2],
            )
            if tuple(render_reference_query_x.shape) != expected:
                raise ValueError(
                    "reference-only render query tokens must be "
                    f"{expected}, got "
                    f"{tuple(render_reference_query_x.shape)}"
                )
            render_shift = shift_msa_x[::num_views]
            render_scale = scale_msa_x[::num_views]
            normalized_render_reference_query = apply_adaln(
                self.norm_x1(render_reference_query_x),
                render_shift,
                render_scale,
            )
        worldrope_inputs = {}
        if self.attn.worldrope is not None:
            if prope_w2cs is None or prope_intrinsics is None or grid_height is None or grid_width is None:
                raise ValueError("patch_pos_enc=worldrope requires calibrated cameras (prope_w2cs/intrinsics) and grid")
            # PRoPE-normalized intrinsics (fx/W, fy/H, cx/W-0.5, cy/H-0.5) -> pixels of the patch-grid image
            img_w, img_h = grid_width * self.patch_size, grid_height * self.patch_size
            K = prope_intrinsics.float().clone()
            K[..., 0, 0] *= img_w
            K[..., 1, 1] *= img_h
            K[..., 0, 2] = (K[..., 0, 2] + 0.5) * img_w
            K[..., 1, 2] = (K[..., 1, 2] + 0.5) * img_h
            worldrope_inputs = dict(worldrope_w2cs=prope_w2cs, worldrope_Ks=K, worldrope_image_hw=(img_h, img_w))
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
            view_attention_matrix,
            view_key_valid_mask,
            view_query_valid_mask,
            wrapped_reference_view,
            reference_attention_mode,
            wrapped_attention_mode,
            patch_correspondence_indices,
            patch_correspondence_valid,
            grid_width,
            local_neighbourhood,
            local_attention_logit_bias,
            render_query_x,
            render_query_mask,
            normalized_render_reference_query,
            **worldrope_inputs,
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
                view_attention_matrix=view_attention_matrix,
                view_key_valid_mask=view_key_valid_mask,
                view_query_valid_mask=view_query_valid_mask,
            )
        x = x + gate_mlp_x * self.mlp_x(apply_adaln(self.norm_x2(x), shift_mlp_x, scale_mlp_x))
        if not text_on:
            return x, None

        y = y + gate_msa_y * attn_y
        y = y + gate_mlp_y * self.mlp_y(apply_adaln(self.norm_y2(y), shift_mlp_y, scale_mlp_y))
        return x, y

    def forward_sparse_views(
        self,
        x_views,
        conditions,
        pos_views,
        *,
        view_attention_policy,
        view_attention_matrix=None,
        view_token_indices=None,
        wrapped_reference_view=False,
        reference_attention_mode="global",
        wrapped_attention_mode="global",
        patch_correspondence_indices=None,
        patch_correspondence_valid=None,
        dense_tokens_per_view=None,
        grid_width=None,
        local_neighbourhood=3,
        local_attention_logit_bias=0.0,
        render_query_from_wrapped=False,
    ):
        """Patch block for image-only, per-rank batch-one ragged views."""
        if len(x_views) != conditions.shape[0]:
            raise ValueError(
                "one conditioning row is required per sparse image view"
            )
        normalized = []
        modulations = []
        for index, view in enumerate(x_views):
            modulation = self.adaLN_modulation_img(
                conditions[index:index + 1]
            ).chunk(6, dim=-1)
            modulations.append(modulation)
            shift_msa, scale_msa = modulation[:2]
            normalized.append(
                apply_adaln(self.norm_x1(view), shift_msa, scale_msa)
            )
        render_query_x = None
        render_query_mask = None
        if render_query_from_wrapped:
            (
                render_query_x,
                render_query_mask,
            ) = self._sparse_render_query_from_wrapped(
                x_views,
                normalized,
                modulations,
                view_token_indices,
            )
        attention = self.attn.forward_sparse_views(
            normalized,
            pos_views,
            policy=view_attention_policy,
            view_attention_matrix=view_attention_matrix,
            view_token_indices=view_token_indices,
            wrapped_reference_view=wrapped_reference_view,
            reference_attention_mode=reference_attention_mode,
            wrapped_attention_mode=wrapped_attention_mode,
            patch_correspondence_indices=patch_correspondence_indices,
            patch_correspondence_valid=patch_correspondence_valid,
            dense_tokens_per_view=dense_tokens_per_view,
            grid_width=grid_width,
            local_neighbourhood=local_neighbourhood,
            local_attention_logit_bias=local_attention_logit_bias,
            render_query_x=render_query_x,
            render_query_mask=render_query_mask,
        )
        outputs = []
        for view, attention_output, modulation in zip(
            x_views,
            attention,
            modulations,
        ):
            (
                _,
                _,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = modulation
            view = view + gate_msa * attention_output
            view = view + gate_mlp * self.mlp_x(
                apply_adaln(
                    self.norm_x2(view),
                    shift_mlp,
                    scale_mlp,
                )
            )
            outputs.append(view)
        return outputs

    def forward_sparse_packed(
        self,
        x: torch.Tensor,
        conditions: torch.Tensor,
        pos: torch.Tensor,
        view_lengths,
        token_condition_indices: torch.Tensor,
        *,
        view_attention_policy: str,
        view_attention_matrix=None,
        attention_backend: str,
        view_token_indices=None,
        wrapped_reference_view=False,
        reference_attention_mode="global",
        wrapped_attention_mode="global",
        patch_correspondence_indices=None,
        patch_correspondence_valid=None,
        dense_tokens_per_view=None,
        grid_width=None,
        local_neighbourhood=3,
        local_attention_logit_bias=0.0,
        render_query_from_wrapped=False,
    ) -> torch.Tensor:
        """Patch block for batch-aware packed ragged image views."""
        if x.dim() != 2:
            raise ValueError("packed sparse block input must be [tokens,C]")
        if token_condition_indices.shape != (x.shape[0],):
            raise ValueError(
                "one conditioning-row index is required per packed token"
            )
        modulation = self.adaLN_modulation_img(conditions).chunk(6, dim=-1)
        packed_modulation = [
            part.squeeze(1).index_select(0, token_condition_indices)
            for part in modulation
        ]
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = packed_modulation
        normalized = apply_adaln(
            self.norm_x1(x),
            shift_msa,
            scale_msa,
        )
        render_query_x = None
        render_query_mask = None
        if render_query_from_wrapped:
            (
                render_query_x,
                render_query_mask,
            ) = self._packed_render_queries_from_wrapped(
                x,
                normalized,
                modulation,
                view_lengths,
                view_token_indices,
            )
        attention = self.attn.forward_sparse_packed(
            normalized,
            pos,
            view_lengths,
            policy=view_attention_policy,
            view_attention_matrix=view_attention_matrix,
            backend=attention_backend,
            view_token_indices=view_token_indices,
            wrapped_reference_view=wrapped_reference_view,
            reference_attention_mode=reference_attention_mode,
            wrapped_attention_mode=wrapped_attention_mode,
            patch_correspondence_indices=patch_correspondence_indices,
            patch_correspondence_valid=patch_correspondence_valid,
            dense_tokens_per_view=dense_tokens_per_view,
            grid_width=grid_width,
            local_neighbourhood=local_neighbourhood,
            local_attention_logit_bias=local_attention_logit_bias,
            render_query_x=render_query_x,
            render_query_mask=render_query_mask,
        )
        x = x + gate_msa * attention
        x = x + gate_mlp * self.mlp_x(
            apply_adaln(self.norm_x2(x), shift_mlp, scale_mlp)
        )
        return x



class _DTMMLPBlock(nn.Module):
    """AdaLN-modulated residual MLP block (DiT-style; zero-init modulation = identity at start)."""

    def __init__(self, width, ratio):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)
        self.mlp = nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(approximate="tanh"), nn.Linear(ratio * width, width))

    def forward(self, x, c):
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class DTMMLPHead(nn.Module):
    """Transition Matching (Shaul et al. 2025) head: a small per-token MLP flow model. Each 16x16 patch token
    of the noisy difference Y_s is processed INDEPENDENTLY, conditioned on its backbone token h_t (linear
    projection) and on the inner/outer times through AdaLN. Output = that patch's inner velocity (zero at init)."""

    def __init__(self, tok_dim, cond_dim, width=1024, depth=6, ratio=3):
        super().__init__()
        self.in_y = nn.Linear(tok_dim, width)
        self.in_h = nn.Linear(cond_dim, width)
        self.t_proj = nn.Linear(cond_dim, width)
        self.blocks = nn.ModuleList([_DTMMLPBlock(width, ratio) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, tok_dim)
        for m in (self.ada_out, self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, y_tok, h_tok, t_emb):
        x = self.in_y(y_tok) + self.in_h(h_tok)
        c = self.t_proj(nn.functional.silu(t_emb))
        c_act = nn.functional.silu(c)
        for blk in self.blocks:
            x = blk(x, c_act)
        shift, scale = self.ada_out(c_act).chunk(2, dim=-1)
        return self.out(self.norm_out(x) * (1 + scale) + shift)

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
        patch_reference_attention_mode: str = "global",
        patch_wrapped_attention_mode: str = "global",
        patch_local_attention_neighbourhood: int = 3,
        patch_local_attention_logit_bias: float = 0.0,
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
        patch_pos_enc: str = "rope2d",
        worldrope_kwargs: dict = None,
        wrapped_reference_view_enabled: bool = False,
        wrapped_reference_patch_valid_fraction: float = 0.5,
        patch_render_query_source: str = "render",
        patch_render_query_detach_source: bool = False,
        wrapped_reference_query_mask: str = "valid_only",
        wrapped_reference_key_mask: str = "valid_only",
        wrapped_reference_sparse_tokens: bool = False,
        wrapped_reference_sparse_attention_backend: str = "sdpa",
        wrapped_reference_flow_apply_mask: str = "none",
        wrapped_reference_transplant_enabled: bool = False,
        wrapped_reference_transplant_block: int = 14,
        wrapped_reference_transplant_valid_fraction: float = 0.5,
        wrapped_reference_transplant_confidence: float = 0.75,
        patch_skip_enabled: bool = False,
        patch_skip_connections: str = "1:14,2:13,3:12,4:11,5:10",
        patch_skip_default_gate: str = "scalar",
        patch_skip_token_hidden_dim: int = 128,
        patch_skip_norm: bool = True,
        view_attention_policy: str = "legacy",
        view_attention_matrix: str = "",
        render_pit_enabled: bool = True,
        pit_attention_mode: str = "full",
        reference_pit_enabled: bool = True,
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
        self.patch_reference_attention_mode = str(
            patch_reference_attention_mode
        ).lower()
        self.patch_wrapped_attention_mode = str(
            patch_wrapped_attention_mode
        ).lower()
        self.patch_local_attention_neighbourhood = int(
            patch_local_attention_neighbourhood
        )
        self.patch_local_attention_logit_bias = float(
            patch_local_attention_logit_bias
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
        # patch_pos_enc=worldrope replaces the patch blocks' per-view 2D image RoPE with WorldRoPE; it uses the
        # same calibrated cameras as the PRoPE sidecar (prope_w2cs / prope_intrinsics).
        self.patch_pos_enc = str(patch_pos_enc)
        self.worldrope_kwargs = dict(worldrope_kwargs or {})
        self.wrapped_reference_view_enabled = bool(
            wrapped_reference_view_enabled
        )
        self.wrapped_reference_patch_valid_fraction = float(
            wrapped_reference_patch_valid_fraction
        )
        self.patch_render_query_source = str(
            patch_render_query_source
        ).lower()
        self.patch_render_query_detach_source = bool(
            patch_render_query_detach_source
        )
        self.wrapped_reference_query_mask = str(
            wrapped_reference_query_mask
        )
        self.wrapped_reference_key_mask = str(
            wrapped_reference_key_mask
        )
        self.wrapped_reference_sparse_tokens = bool(
            wrapped_reference_sparse_tokens
        )
        self.wrapped_reference_sparse_attention_backend = str(
            wrapped_reference_sparse_attention_backend
        ).lower()
        self.wrapped_reference_flow_apply_mask = str(
            wrapped_reference_flow_apply_mask
        )
        self.wrapped_reference_transplant_enabled = bool(
            wrapped_reference_transplant_enabled
        )
        self.wrapped_reference_transplant_block = int(
            wrapped_reference_transplant_block
        )
        self.wrapped_reference_transplant_valid_fraction = float(
            wrapped_reference_transplant_valid_fraction
        )
        self.wrapped_reference_transplant_confidence = float(
            wrapped_reference_transplant_confidence
        )
        self.patch_skip_enabled = bool(patch_skip_enabled)
        self.view_attention_policy = str(view_attention_policy)
        self.view_attention_matrix_spec = str(view_attention_matrix)
        self.view_attention_matrix = None
        self.render_pit_enabled = bool(render_pit_enabled)
        self.pit_attention_mode = str(pit_attention_mode).lower()
        if self.pit_attention_mode not in ("full", "mlp_only"):
            raise ValueError(
                "pit_attention_mode must be full|mlp_only, got "
                f"{pit_attention_mode!r}"
            )
        self.reference_pit_enabled = bool(reference_pit_enabled)
        # Reference-output auxiliary mode: reference tokens are isolated from render/text tokens
        # (see MMDiTJointAttention), and reference pixel features can be aligned onto the render
        # grid and decoded by the shared final_layer. No parameters are added.
        self.ref_output_enabled = bool(ref_output_enabled)
        if self.ref_output_enabled and not self.reference_pit_enabled:
            raise ValueError(
                "reference-output mode requires reference PiT"
            )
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
        if (
            self.patch_reference_attention_mode
            not in PATCH_REFERENCE_ATTENTION_MODES
        ):
            raise ValueError(
                "patch reference attention mode must be "
                "global|correspondence"
            )
        if (
            self.patch_wrapped_attention_mode
            not in PATCH_WRAPPED_ATTENTION_MODES
        ):
            raise ValueError(
                "patch wrapped attention mode must be global|aligned"
            )
        if (
            self.patch_local_attention_neighbourhood < 1
            or self.patch_local_attention_neighbourhood % 2 == 0
        ):
            raise ValueError(
                "patch local attention neighbourhood must be a positive "
                "odd integer"
            )
        if (
            not math.isfinite(self.patch_local_attention_logit_bias)
            or self.patch_local_attention_logit_bias < 0.0
        ):
            raise ValueError(
                "patch local attention logit bias must be finite and >= 0"
            )
        if (
            self.patch_local_attention_logit_bias > 0.0
            and self.patch_reference_attention_mode == "global"
            and self.patch_wrapped_attention_mode == "global"
        ):
            raise ValueError(
                "patch local attention logit bias requires correspondence "
                "reference attention and/or aligned wrapped attention"
            )
        if (
            self.patch_wrapped_attention_mode == "aligned"
            and not self.wrapped_reference_view_enabled
        ):
            raise ValueError(
                "aligned wrapped attention requires wrapped-reference view"
            )
        if (
            self.patch_reference_attention_mode == "correspondence"
            and self.patch_correspondence_enabled
        ):
            raise ValueError(
                "correspondence-local attention is incompatible with "
                "embedding-level patch correspondence pooling"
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
            "directed_reference",
            "custom",
        ):
            raise ValueError(
                f"unknown view attention policy {self.view_attention_policy!r}"
            )
        if self.view_attention_policy == "custom":
            self.view_attention_matrix = parse_view_attention_matrix(
                self.view_attention_matrix_spec,
                3,
            )
        elif self.view_attention_matrix_spec.strip():
            raise ValueError(
                "view_attention_matrix is only valid when "
                "view_attention_policy='custom'"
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
        if self.patch_render_query_source not in (
            "render",
            "wrapped_valid",
            "wrapped_fixed_valid",
            "combined_fixed_reference",
        ):
            raise ValueError(
                "patch render query source must be "
                "render|wrapped_valid|wrapped_fixed_valid|"
                "combined_fixed_reference, got "
                f"{self.patch_render_query_source!r}"
            )
        if (
            self.patch_render_query_source in (
                "wrapped_valid",
                "wrapped_fixed_valid",
            )
            and not self.wrapped_reference_view_enabled
        ):
            raise ValueError(
                "wrapped render queries require wrapped-reference view"
            )
        if (
            self.patch_render_query_detach_source
            and self.patch_render_query_source
            not in ("wrapped_valid", "wrapped_fixed_valid")
        ):
            raise ValueError(
                "patch render query source detachment requires "
                "wrapped_valid or wrapped_fixed_valid"
            )
        for name, value in (
            (
                "wrapped_reference_query_mask",
                self.wrapped_reference_query_mask,
            ),
            (
                "wrapped_reference_key_mask",
                self.wrapped_reference_key_mask,
            ),
        ):
            if value not in ("valid_only", "all"):
                raise ValueError(
                    f"{name} must be valid_only|all, got {value!r}"
                )
        if self.wrapped_reference_flow_apply_mask not in (
            "none",
            "valid_pixels",
            "valid_patches",
        ):
            raise ValueError(
                "wrapped_reference_flow_apply_mask must be "
                "none|valid_pixels|valid_patches, got "
                f"{self.wrapped_reference_flow_apply_mask!r}"
            )
        if self.wrapped_reference_sparse_tokens:
            if not self.wrapped_reference_view_enabled:
                raise ValueError(
                    "sparse wrapped tokens require wrapped-reference view"
                )
            if self.wrapped_reference_query_mask != "valid_only":
                raise ValueError(
                    "sparse wrapped tokens require valid_only wrapped queries"
                )
            if self.wrapped_reference_key_mask != "valid_only":
                raise ValueError(
                    "sparse wrapped tokens require valid_only wrapped keys"
                )
            if self.wrapped_reference_flow_apply_mask != "valid_patches":
                raise ValueError(
                    "sparse wrapped tokens require valid_patches flow mask"
                )
            if self.wrapped_reference_sparse_attention_backend not in (
                "sdpa",
                "flash",
            ):
                raise ValueError(
                    "wrapped-reference sparse attention backend must be "
                    "sdpa|flash, got "
                    f"{self.wrapped_reference_sparse_attention_backend!r}"
                )
            if (
                (
                    self.patch_reference_attention_mode != "global"
                    or self.patch_wrapped_attention_mode != "global"
                )
                and self.wrapped_reference_sparse_attention_backend != "sdpa"
            ):
                raise ValueError(
                    "local patch attention with sparse wrapped tokens "
                    "requires the sdpa backend"
                )
            sparse_incompatible = {
                "patch_geometry": self.patch_geometry_enabled,
                "patch_correspondence": self.patch_correspondence_enabled,
                "patch_grid_fusion": self.patch_grid_fusion_enabled,
                "patch_prope_attention": self.patch_prope_attention_enabled,
                "patch_skips": self.patch_skip_enabled,
                "wrapped_transplant": (
                    self.wrapped_reference_transplant_enabled
                ),
                "reference_output": self.ref_output_enabled,
                "depth_channel": bool(depth_channel_enabled),
            }
            enabled = [
                name
                for name, active in sparse_incompatible.items()
                if active
            ]
            if enabled:
                raise ValueError(
                    "sparse wrapped tokens are incompatible with "
                    + ", ".join(enabled)
                )
            if (
                self.view_attention_policy == "custom"
                and any(row[-1] == "all" for row in self.view_attention_matrix)
            ):
                raise ValueError(
                    "sparse wrapped tokens require the wrapped key column "
                    "of the custom attention matrix to use none|valid_only"
                )
        elif self.wrapped_reference_sparse_attention_backend != "sdpa":
            raise ValueError(
                "wrapped_reference_sparse_attention_backend is only active "
                "when wrapped_reference_sparse_tokens=True"
            )
        if (
            not self.render_pit_enabled
            and not self.wrapped_reference_view_enabled
        ):
            raise ValueError(
                "disabling render PiT currently requires the wrapped-reference "
                "view so at least one primary output row remains"
            )
        if self.wrapped_reference_transplant_enabled:
            if not self.wrapped_reference_view_enabled:
                raise ValueError(
                    "wrapped-reference transplant requires the "
                    "wrapped-reference view"
                )
            if not (
                1
                <= self.wrapped_reference_transplant_block
                <= self.patch_depth
            ):
                raise ValueError(
                    "wrapped_reference_transplant_block must be in "
                    f"[1,{self.patch_depth}], got "
                    f"{self.wrapped_reference_transplant_block}"
                )
            if not (
                0.0
                < self.wrapped_reference_transplant_valid_fraction
                <= 1.0
            ):
                raise ValueError(
                    "wrapped-reference transplant valid fraction must be "
                    "in (0,1]"
                )
            if not (
                0.0
                <= self.wrapped_reference_transplant_confidence
                <= 1.0
            ):
                raise ValueError(
                    "wrapped-reference transplant confidence must be in "
                    "[0,1]"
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
        self.last_wrapped_reference_transplant = None
        self.last_patch_skips = None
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
                render_query_detach_source=(
                    self.patch_render_query_detach_source
                ),
                patch_pos_enc=self.patch_pos_enc,
                worldrope_kwargs=self.worldrope_kwargs,
                patch_size=patch_size,
            )
            for _ in range(self.patch_depth)
        ])
        self.patch_skip_router = None
        if self.patch_skip_enabled:
            self.patch_skip_router = PatchSkipRouter(
                self.hidden_size,
                self.patch_depth,
                patch_skip_connections,
                default_gate=patch_skip_default_gate,
                token_hidden_dim=patch_skip_token_hidden_dim,
                normalize=patch_skip_norm,
            )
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
                    attention_mode=self.pit_attention_mode,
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

    def _prepare_local_attention_correspondence(
        self,
        indices: torch.Tensor,
        valid: torch.Tensor,
        model_rows: int,
        num_views: int,
        token_count: int,
        device,
    ):
        """Normalize dataset correspondence to the model/CFG sample batch."""
        if self.patch_reference_attention_mode != "correspondence":
            return None, None
        if indices is None or valid is None:
            raise ValueError(
                "correspondence-local reference attention requires "
                "patch_correspondence_indices and patch_correspondence_valid"
            )
        samples = model_rows // num_views
        num_refs = num_views - 1 - int(
            self.wrapped_reference_view_enabled
        )
        indices = PatchCorrespondenceFusion._prepare(
            indices,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_indices",
        ).to(device=device, dtype=torch.long)
        valid = PatchCorrespondenceFusion._prepare(
            valid,
            samples=samples,
            num_refs=num_refs,
            token_count=token_count,
            name="patch_correspondence_valid",
        ).to(device=device, dtype=torch.bool)
        return indices, valid

    def _prepare_view_attention_masks(
        self,
        wrapped_validity: torch.Tensor,
        model_rows: int,
        num_views: int,
        height: int,
        width: int,
        device,
    ):
        """Apply independent query/key policies to geometric patch validity."""
        geometric_valid_mask = self._prepare_view_valid_mask(
            wrapped_validity,
            model_rows,
            num_views,
            height,
            width,
            device,
        )
        if self.view_attention_policy == "custom":
            # A custom matrix chooses all vs valid_only independently for each
            # query->key edge, so preserve the raw geometric mask here.
            key_valid_mask = geometric_valid_mask
        else:
            key_valid_mask = (
                geometric_valid_mask
                if self.wrapped_reference_key_mask == "valid_only"
                else torch.ones_like(geometric_valid_mask)
            )
        query_valid_mask = (
            geometric_valid_mask
            if self.wrapped_reference_query_mask == "valid_only"
            else torch.ones_like(geometric_valid_mask)
        )
        return key_valid_mask, query_valid_mask, geometric_valid_mask

    def _prepare_wrapped_flow_pixel_mask(
        self,
        wrapped_validity: torch.Tensor,
        model_rows: int,
        num_views: int,
        height: int,
        width: int,
        device,
    ):
        """Build the independent pixel mask applied to wrapped velocity."""
        mode = self.wrapped_reference_flow_apply_mask
        if mode == "none":
            return None
        if wrapped_validity.dim() == 3:
            wrapped_validity = wrapped_validity.unsqueeze(1)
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
        wrapped_validity = wrapped_validity.to(device=device)
        if mode == "valid_pixels":
            return wrapped_validity > 0
        patch_valid = self._prepare_view_valid_mask(
            wrapped_validity,
            model_rows,
            num_views,
            height,
            width,
            device,
        )[:, -1]
        patch_valid = patch_valid.view(
            model_batch,
            1,
            height // self.patch_size,
            width // self.patch_size,
        )
        return F.interpolate(
            patch_valid.float(),
            size=(height, width),
            mode="nearest",
        ).bool()

    def _prepare_wrapped_reference_transplant_mask(
        self,
        wrapped_validity: torch.Tensor,
        wrapped_confidence: torch.Tensor,
        model_rows: int,
        num_views: int,
        height: int,
        width: int,
        device,
    ) -> torch.Tensor:
        if wrapped_confidence is None:
            raise ValueError(
                "wrapped-reference transplant requires "
                "wrapped_reference_confidence"
            )
        if wrapped_confidence.dim() == 3:
            wrapped_confidence = wrapped_confidence.unsqueeze(1)
        if wrapped_confidence.dim() != 4 or wrapped_confidence.shape[1] != 1:
            raise ValueError(
                "wrapped_reference_confidence must be [B,1,H,W], got "
                f"{tuple(wrapped_confidence.shape)}"
            )
        if tuple(wrapped_confidence.shape[-2:]) != (height, width):
            raise ValueError(
                "wrapped-reference confidence spatial shape "
                f"{tuple(wrapped_confidence.shape[-2:])} != {(height, width)}"
            )
        if wrapped_validity.dim() == 3:
            wrapped_validity = wrapped_validity.unsqueeze(1)
        model_batch = model_rows // num_views
        confidence_batch = wrapped_confidence.shape[0]
        validity_batch = wrapped_validity.shape[0]
        if model_batch % confidence_batch or model_batch % validity_batch:
            raise ValueError(
                "wrapped confidence/validity batch does not divide model batch"
            )
        if confidence_batch != model_batch:
            wrapped_confidence = wrapped_confidence.repeat(
                model_batch // confidence_batch, 1, 1, 1
            )
        if validity_batch != model_batch:
            wrapped_validity = wrapped_validity.repeat(
                model_batch // validity_batch, 1, 1, 1
            )
        validity = wrapped_validity.to(device=device, dtype=torch.float32)
        confidence = wrapped_confidence.to(
            device=device, dtype=torch.float32
        ).clamp(0.0, 1.0)
        valid_fraction = F.avg_pool2d(
            validity,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).flatten(1)
        confidence_sum = F.avg_pool2d(
            confidence * validity,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).flatten(1)
        mean_valid_confidence = confidence_sum / valid_fraction.clamp_min(
            1.0 / float(self.patch_size * self.patch_size)
        )
        supported = (
            valid_fraction
            >= self.wrapped_reference_transplant_valid_fraction
        )
        selected = supported & (
            mean_valid_confidence
            >= self.wrapped_reference_transplant_confidence
        )
        self.last_wrapped_reference_transplant = {
            "selected": selected.detach(),
            "supported": supported.detach(),
            "mean_valid_confidence": mean_valid_confidence.detach(),
            "valid_fraction": valid_fraction.detach(),
        }
        return selected

    def _transplant_wrapped_reference_tokens(
        self,
        states: torch.Tensor,
        selected: torch.Tensor,
        model_rows: int,
        num_views: int,
        tokens_per_view: int,
    ) -> torch.Tensor:
        """Hard-copy selected wrapped tokens into the render row.

        The wrapped source is intentionally not detached: during training the
        render loss supervises the selected wrapped-token pathway.
        """
        model_batch = model_rows // num_views
        view_states = states.reshape(
            model_batch,
            num_views,
            tokens_per_view,
            self.hidden_size,
        )
        transplanted_render = torch.where(
            selected.unsqueeze(-1),
            view_states[:, -1],
            view_states[:, 0],
        )
        return torch.cat(
            [
                transplanted_render.unsqueeze(1),
                view_states[:, 1:],
            ],
            dim=1,
        ).reshape(model_rows, tokens_per_view, self.hidden_size)

    @staticmethod
    def _densify_sparse_patch_views(
        view_states,
        wrapped_indices: torch.Tensor,
        tokens_per_dense_view: int,
    ) -> torch.Tensor:
        """Return the conventional ``[V,L,C]`` diagnostic representation."""
        if len(view_states) != 3:
            raise ValueError("sparse wrapped mode requires exactly three views")
        dense_wrapped = view_states[-1].new_zeros(
            1,
            tokens_per_dense_view,
            view_states[-1].shape[-1],
        ).index_copy(1, wrapped_indices, view_states[-1])
        return torch.cat(
            [view_states[0], view_states[1], dense_wrapped],
            dim=0,
        )

    def _decode_selected_pixel_patches(
        self,
        pixel_features: torch.Tensor,
        patch_indices: torch.Tensor,
        tokens_per_dense_view: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Decode selected patches and scatter them into a dense zero field."""
        predictions = self.final_layer(pixel_features)
        dense = predictions.new_zeros(
            tokens_per_dense_view,
            self.patch_size * self.patch_size,
            self.out_channels,
        ).index_copy(0, patch_indices, predictions)
        return self._fold_pixel_predictions(
            dense,
            1,
            tokens_per_dense_view,
            height,
            width,
        )

    def _forward_sparse_wrapped_single(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        condition: torch.Tensor,
        x_patches: torch.Tensor,
        pos: torch.Tensor,
        view_key_valid_mask: torch.Tensor,
        view_query_valid_mask: torch.Tensor,
        patch_correspondence_indices: torch.Tensor,
        patch_correspondence_valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Original single-sample SDPA path, retained as a reference oracle."""
        model_rows = x.shape[0]
        num_views = 3
        if model_rows != num_views:
            raise ValueError(
                "sparse wrapped tokens currently require local batch size "
                f"one: expected 3 model rows, got {model_rows}"
            )
        if view_key_valid_mask.shape[0] != 1:
            raise ValueError(
                "sparse wrapped tokens currently require one local sample"
            )
        wrapped_key_valid = view_key_valid_mask[0, -1]
        wrapped_query_valid = view_query_valid_mask[0, -1]
        if not torch.equal(wrapped_key_valid, wrapped_query_valid):
            raise ValueError(
                "sparse wrapped tokens require identical valid-only wrapped "
                "query and key selections"
            )
        wrapped_indices = torch.nonzero(
            wrapped_key_valid,
            as_tuple=False,
        ).flatten()
        dense_length = x_patches.shape[1]
        self.last_sparse_wrapped_patch_count = int(
            wrapped_indices.numel()
        )

        view_patch_inputs = [
            x_patches[0:1],
            x_patches[1:2],
            x_patches[2:3].index_select(1, wrapped_indices),
        ]
        view_states = [
            self.s_embedder(view_input)
            for view_input in view_patch_inputs
        ]
        pos_views = [
            pos,
            pos,
            pos.index_select(0, wrapped_indices),
        ]
        view_token_indices = [
            torch.arange(dense_length, device=x.device),
            torch.arange(dense_length, device=x.device),
            wrapped_indices,
        ]
        self.last_repa_tokens = None
        for block_number, block in enumerate(self.patch_blocks, start=1):
            view_states = block.forward_sparse_views(
                view_states,
                condition,
                pos_views,
                view_attention_policy=self.view_attention_policy,
                view_attention_matrix=self.view_attention_matrix,
                view_token_indices=view_token_indices,
                wrapped_reference_view=True,
                reference_attention_mode=(
                    self.patch_reference_attention_mode
                ),
                wrapped_attention_mode=self.patch_wrapped_attention_mode,
                patch_correspondence_indices=(
                    patch_correspondence_indices
                ),
                patch_correspondence_valid=patch_correspondence_valid,
                dense_tokens_per_view=dense_length,
                grid_width=width // self.patch_size,
                local_neighbourhood=(
                    self.patch_local_attention_neighbourhood
                ),
                local_attention_logit_bias=(
                    self.patch_local_attention_logit_bias
                ),
                render_query_from_wrapped=(
                    self.patch_render_query_source
                    in ("wrapped_valid", "wrapped_fixed_valid")
                ),
            )
            if self.repa_encoder_index == block_number:
                self.last_repa_tokens = (
                    self._densify_sparse_patch_views(
                        view_states,
                        wrapped_indices,
                        dense_length,
                    )
                )
        view_states = [
            F.silu(t_emb[index:index + 1] + state)
            for index, state in enumerate(view_states)
        ]
        if not (0 < self.repa_encoder_index <= self.patch_depth):
            self.last_repa_tokens = self._densify_sparse_patch_views(
                view_states,
                wrapped_indices,
                dense_length,
            )

        view_outputs = [
            x.new_zeros(1, self.out_channels, height, width)
            for _ in range(num_views)
        ]
        dense_pit_views = []
        if self.render_pit_enabled:
            dense_pit_views.append(0)
        if self.reference_pit_enabled:
            dense_pit_views.append(1)
        if dense_pit_views:
            dense_view_index = torch.tensor(
                dense_pit_views,
                device=x.device,
                dtype=torch.long,
            )
            dense_pixels = self.pixel_embedder(
                x.index_select(0, dense_view_index),
                img_height=height,
                img_width=width,
                patch_size=self.patch_size,
            )
            dense_condition = torch.cat(
                [view_states[index] for index in dense_pit_views],
                dim=0,
            ).reshape(
                len(dense_pit_views) * dense_length,
                self.hidden_size,
            )
            for block in self.pixel_blocks:
                dense_pixels = block(
                    dense_pixels,
                    dense_condition,
                    height,
                    width,
                    self.patch_size,
                    None,
                )
            decoded_dense = self._decode_pixels(
                dense_pixels,
                len(dense_pit_views),
                dense_length,
                height,
                width,
            )
            for output_index, view_index in enumerate(dense_pit_views):
                view_outputs[view_index] = decoded_dense[
                    output_index:output_index + 1
                ]

        wrapped_pixels = self.pixel_embedder.forward_selected_patches(
            x[-1:],
            wrapped_indices,
            img_height=height,
            img_width=width,
            patch_size=self.patch_size,
        )
        wrapped_condition = view_states[-1].reshape(
            wrapped_indices.numel(),
            self.hidden_size,
        )
        for block in self.pixel_blocks:
            wrapped_pixels = block(
                wrapped_pixels,
                wrapped_condition,
                height,
                width,
                self.patch_size,
                None,
                patch_indices=wrapped_indices,
            )
        view_outputs[-1] = self._decode_selected_pixel_patches(
            wrapped_pixels,
            wrapped_indices,
            dense_length,
            height,
            width,
        )
        return torch.cat(view_outputs, dim=0)

    @staticmethod
    def _sparse_view_slices(view_lengths):
        slices = []
        cursor = 0
        for sample_lengths in view_lengths:
            sample_slices = []
            for length in sample_lengths:
                sample_slices.append(slice(cursor, cursor + int(length)))
                cursor += int(length)
            slices.append(tuple(sample_slices))
        return tuple(slices)

    def _densify_sparse_patch_batch(
        self,
        packed_states: torch.Tensor,
        view_lengths,
        wrapped_indices,
        tokens_per_dense_view: int,
    ) -> torch.Tensor:
        """Convert packed ``B x [render,ref,wrapped]`` states to ``[B*3,L,C]``."""
        slices = self._sparse_view_slices(view_lengths)
        dense_rows = []
        for sample_index, sample_slices in enumerate(slices):
            dense_rows.append(
                packed_states[sample_slices[0]].unsqueeze(0)
            )
            dense_rows.append(
                packed_states[sample_slices[1]].unsqueeze(0)
            )
            wrapped = packed_states.new_zeros(
                1,
                tokens_per_dense_view,
                packed_states.shape[-1],
            ).index_copy(
                1,
                wrapped_indices[sample_index],
                packed_states[sample_slices[2]].unsqueeze(0),
            )
            dense_rows.append(wrapped)
        return torch.cat(dense_rows, dim=0)

    def _decode_selected_pixel_patch_batch(
        self,
        pixel_features: torch.Tensor,
        wrapped_indices,
        tokens_per_dense_view: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Decode packed selected patches into one dense image per sample."""
        predictions = self.final_layer(pixel_features)
        outputs = []
        cursor = 0
        for indices in wrapped_indices:
            count = indices.numel()
            sample_predictions = predictions[cursor:cursor + count]
            cursor += count
            dense = predictions.new_zeros(
                tokens_per_dense_view,
                self.patch_size * self.patch_size,
                self.out_channels,
            ).index_copy(0, indices, sample_predictions)
            outputs.append(
                self._fold_pixel_predictions(
                    dense,
                    1,
                    tokens_per_dense_view,
                    height,
                    width,
                )
            )
        return torch.cat(outputs, dim=0)

    def _forward_sparse_wrapped_packed(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        condition: torch.Tensor,
        x_patches: torch.Tensor,
        pos: torch.Tensor,
        view_key_valid_mask: torch.Tensor,
        view_query_valid_mask: torch.Tensor,
        patch_correspondence_indices: torch.Tensor,
        patch_correspondence_valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Batch-aware packed path omitting invalid wrapped patches."""
        model_rows = x.shape[0]
        num_views = 3
        if model_rows % num_views:
            raise ValueError(
                f"sparse wrapped model rows {model_rows} are not divisible "
                f"by {num_views} views"
            )
        model_batch = model_rows // num_views
        expected_mask = (
            model_batch,
            num_views,
            x_patches.shape[1],
        )
        if tuple(view_key_valid_mask.shape) != expected_mask:
            raise ValueError(
                "sparse wrapped key-validity shape must be "
                f"{expected_mask}, got {tuple(view_key_valid_mask.shape)}"
            )
        if tuple(view_query_valid_mask.shape) != expected_mask:
            raise ValueError(
                "sparse wrapped query-validity shape must be "
                f"{expected_mask}, got {tuple(view_query_valid_mask.shape)}"
            )
        if not torch.equal(
            view_key_valid_mask[:, -1],
            view_query_valid_mask[:, -1],
        ):
            raise ValueError(
                "sparse wrapped tokens require identical valid-only wrapped "
                "query and key selections"
            )

        dense_length = x_patches.shape[1]
        patches_by_view = x_patches.reshape(
            model_batch,
            num_views,
            dense_length,
            x_patches.shape[-1],
        )
        wrapped_indices = [
            torch.nonzero(
                view_key_valid_mask[sample_index, -1],
                as_tuple=False,
            ).flatten()
            for sample_index in range(model_batch)
        ]
        wrapped_counts = tuple(
            int(indices.numel()) for indices in wrapped_indices
        )
        self.last_sparse_wrapped_patch_counts = wrapped_counts
        self.last_sparse_wrapped_patch_count = sum(wrapped_counts)
        view_lengths = tuple(
            (dense_length, dense_length, count)
            for count in wrapped_counts
        )
        dense_token_indices = torch.arange(
            dense_length,
            device=x.device,
            dtype=torch.long,
        )
        view_token_indices = tuple(
            (dense_token_indices, dense_token_indices, indices)
            for indices in wrapped_indices
        )

        patch_segments = []
        position_segments = []
        condition_indices = []
        for sample_index, indices in enumerate(wrapped_indices):
            patch_segments.extend(
                [
                    patches_by_view[sample_index, 0],
                    patches_by_view[sample_index, 1],
                    patches_by_view[sample_index, 2].index_select(0, indices),
                ]
            )
            position_segments.extend(
                [pos, pos, pos.index_select(0, indices)]
            )
            condition_indices.extend(
                [
                    torch.full(
                        (dense_length,),
                        sample_index * num_views,
                        dtype=torch.long,
                        device=x.device,
                    ),
                    torch.full(
                        (dense_length,),
                        sample_index * num_views + 1,
                        dtype=torch.long,
                        device=x.device,
                    ),
                    torch.full(
                        (indices.numel(),),
                        sample_index * num_views + 2,
                        dtype=torch.long,
                        device=x.device,
                    ),
                ]
            )
        packed_states = self.s_embedder(
            torch.cat(patch_segments, dim=0)
        )
        packed_pos = torch.cat(position_segments, dim=0)
        token_condition_indices = torch.cat(condition_indices, dim=0)

        self.last_repa_tokens = None
        for block_number, block in enumerate(self.patch_blocks, start=1):
            packed_states = block.forward_sparse_packed(
                packed_states,
                condition,
                packed_pos,
                view_lengths,
                token_condition_indices,
                view_attention_policy=self.view_attention_policy,
                view_attention_matrix=self.view_attention_matrix,
                attention_backend=(
                    self.wrapped_reference_sparse_attention_backend
                ),
                view_token_indices=view_token_indices,
                wrapped_reference_view=True,
                reference_attention_mode=(
                    self.patch_reference_attention_mode
                ),
                wrapped_attention_mode=self.patch_wrapped_attention_mode,
                patch_correspondence_indices=(
                    patch_correspondence_indices
                ),
                patch_correspondence_valid=patch_correspondence_valid,
                dense_tokens_per_view=dense_length,
                grid_width=width // self.patch_size,
                local_neighbourhood=(
                    self.patch_local_attention_neighbourhood
                ),
                local_attention_logit_bias=(
                    self.patch_local_attention_logit_bias
                ),
                render_query_from_wrapped=(
                    self.patch_render_query_source
                    in ("wrapped_valid", "wrapped_fixed_valid")
                ),
            )
            if self.repa_encoder_index == block_number:
                self.last_repa_tokens = self._densify_sparse_patch_batch(
                    packed_states,
                    view_lengths,
                    wrapped_indices,
                    dense_length,
                )

        timestep_by_token = t_emb.squeeze(1).index_select(
            0, token_condition_indices
        )
        packed_states = F.silu(timestep_by_token + packed_states)
        if not (0 < self.repa_encoder_index <= self.patch_depth):
            self.last_repa_tokens = self._densify_sparse_patch_batch(
                packed_states,
                view_lengths,
                wrapped_indices,
                dense_length,
            )
        state_slices = self._sparse_view_slices(view_lengths)

        outputs_by_row = [
            x.new_zeros(1, self.out_channels, height, width)
            for _ in range(model_rows)
        ]
        dense_pit_views = []
        if self.render_pit_enabled:
            dense_pit_views.append(0)
        if self.reference_pit_enabled:
            dense_pit_views.append(1)
        if dense_pit_views:
            dense_rows = [
                sample_index * num_views + view_index
                for sample_index in range(model_batch)
                for view_index in dense_pit_views
            ]
            dense_row_index = torch.tensor(
                dense_rows,
                device=x.device,
                dtype=torch.long,
            )
            dense_pixels = self.pixel_embedder(
                x.index_select(0, dense_row_index),
                img_height=height,
                img_width=width,
                patch_size=self.patch_size,
            )
            dense_condition = torch.cat(
                [
                    packed_states[state_slices[sample_index][view_index]]
                    for sample_index in range(model_batch)
                    for view_index in dense_pit_views
                ],
                dim=0,
            )
            for block in self.pixel_blocks:
                dense_pixels = block(
                    dense_pixels,
                    dense_condition,
                    height,
                    width,
                    self.patch_size,
                    None,
                )
            decoded_dense = self._decode_pixels(
                dense_pixels,
                len(dense_rows),
                dense_length,
                height,
                width,
            )
            for output_index, model_row in enumerate(dense_rows):
                outputs_by_row[model_row] = decoded_dense[
                    output_index:output_index + 1
                ]

        wrapped_pixels = torch.cat(
            [
                self.pixel_embedder.forward_selected_patches(
                    x[
                        sample_index * num_views
                        + num_views
                        - 1:sample_index * num_views
                        + num_views
                    ],
                    indices,
                    img_height=height,
                    img_width=width,
                    patch_size=self.patch_size,
                )
                for sample_index, indices in enumerate(wrapped_indices)
            ],
            dim=0,
        )
        wrapped_condition = torch.cat(
            [
                packed_states[state_slices[sample_index][-1]]
                for sample_index in range(model_batch)
            ],
            dim=0,
        )
        packed_patch_indices = torch.cat(wrapped_indices, dim=0)
        cumulative = [0]
        for count in wrapped_counts:
            cumulative.append(cumulative[-1] + count)
        wrapped_cu_seqlens = torch.tensor(
            cumulative,
            device=x.device,
            dtype=torch.int32,
        )
        for block in self.pixel_blocks:
            wrapped_pixels = block.forward_packed(
                wrapped_pixels,
                wrapped_condition,
                height,
                width,
                self.patch_size,
                packed_patch_indices,
                wrapped_cu_seqlens,
                max(wrapped_counts),
                attention_backend=(
                    self.wrapped_reference_sparse_attention_backend
                ),
            )
        decoded_wrapped = self._decode_selected_pixel_patch_batch(
            wrapped_pixels,
            wrapped_indices,
            dense_length,
            height,
            width,
        )
        for sample_index in range(model_batch):
            outputs_by_row[
                sample_index * num_views + num_views - 1
            ] = decoded_wrapped[sample_index:sample_index + 1]
        return torch.cat(outputs_by_row, dim=0)

    def _forward_sparse_wrapped(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        condition: torch.Tensor,
        x_patches: torch.Tensor,
        pos: torch.Tensor,
        view_key_valid_mask: torch.Tensor,
        view_query_valid_mask: torch.Tensor,
        patch_correspondence_indices: torch.Tensor,
        patch_correspondence_valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Dispatch to the exact legacy oracle or the batch-aware packed path."""
        if (
            x.shape[0] == 3
            and self.wrapped_reference_sparse_attention_backend == "sdpa"
        ):
            self.last_sparse_wrapped_patch_counts = None
            return self._forward_sparse_wrapped_single(
                x,
                t_emb,
                condition,
                x_patches,
                pos,
                view_key_valid_mask,
                view_query_valid_mask,
                patch_correspondence_indices,
                patch_correspondence_valid,
                height,
                width,
            )
        return self._forward_sparse_wrapped_packed(
            x,
            t_emb,
            condition,
            x_patches,
            pos,
            view_key_valid_mask,
            view_query_valid_mask,
            patch_correspondence_indices,
            patch_correspondence_valid,
            height,
            width,
        )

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
        wrapped_reference_confidence=None,
        render_reference_query_image=None,
        depth=None,
        ref_output_target=False,
        dtm_backbone_x=None,
        dtm_level_t=None,
        dtm_cond_x=None,
        dtm_outer_t=None,
        dtm_cache=None,
    ):
        """``num_views`` > 1 means ``x`` holds V views per sample, stacked **b-major** on the
        batch axis (row ``b*V + v``); see ``merge_views``. The views meet only inside the patch
        blocks' joint attention. Everything else -- the pixel blocks, ``final_layer``, the
        returned shape -- treats them as independent rows, so the output stays ``[B*V,3,H,W]``
        and the caller reshapes if it wants a view axis. ``num_views=1`` is a bit-exact no-op.

        ``t`` is per row (length ``B*V``); ``y`` and ``mask`` are per SAMPLE (length ``B``),
        because the text stream is shared across a sample's views.
        """
        # Difference Transition Matching (restore.dtm): the patch backbone reads the CURRENT chain state
        # (render rows <- dtm_backbone_x, reference rows unchanged) at the chain-level time dtm_level_t, while
        # the pixel head reads the head flow state x (= Y_sigma) at the head time t. Only render rows decode.
        dtm_head_x = None
        dtm_t_head = None
        if os.environ.get("DTM_DEBUG") and getattr(self, "_dtm_dbg", 0) < 4:
            self._dtm_dbg = getattr(self, "_dtm_dbg", 0) + 1
            print(f"[dtm-debug] training={self.training} x={tuple(x.shape)} |x|={float(x.float().abs().mean()):.3f} "
                  f"t={[round(float(v), 1) for v in torch.as_tensor(t).reshape(-1)[:4]]} num_views={num_views} "
                  f"backbone_x={'None' if dtm_backbone_x is None else (tuple(dtm_backbone_x.shape), round(float(dtm_backbone_x.float().abs().mean()), 3))} "
                  f"level={None if dtm_level_t is None else [round(float(v), 1) for v in dtm_level_t.reshape(-1)[:4]]}", flush=True)
        if dtm_backbone_x is not None:
            if dtm_level_t is None:
                raise ValueError("dtm_backbone_x requires dtm_level_t")
            dtm_head_x = x
            xb = x.clone()
            xb.view(x.shape[0] // num_views, num_views, *x.shape[1:])[:, 0] = dtm_backbone_x.to(x.dtype)
            x = xb
            dtm_t_head = t
            t = dtm_level_t.to(device=x.device, dtype=t.dtype if torch.is_tensor(t) else torch.float32
                               ).reshape(-1).repeat_interleave(num_views)

        B, _, H, W = x.shape          # B here is B*V: one row per (sample, view)
        self.last_ref_output = None
        self.last_patch_grid_fusion = None
        self.last_wrapped_reference_transplant = None
        self.last_sparse_wrapped_patch_count = None
        self.last_sparse_wrapped_patch_counts = None
        self.last_patch_skips = (
            {} if self.patch_skip_router is not None else None
        )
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
        if not self.reference_pit_enabled and num_views <= 1:
            raise ValueError(
                "disabling reference PiT requires at least one reference view"
            )
        if not self.reference_pit_enabled and ref_output_target:
            raise ValueError(
                "reference-output decoding requires reference PiT"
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
        (
            local_patch_correspondence_indices,
            local_patch_correspondence_valid,
        ) = self._prepare_local_attention_correspondence(
            patch_correspondence_indices,
            patch_correspondence_valid,
            B,
            num_views,
            L,
            x.device,
        )
        view_key_valid_mask = None
        view_query_valid_mask = None
        geometric_view_valid_mask = None
        wrapped_flow_pixel_mask = None
        wrapped_reference_transplant_mask = None
        if self.wrapped_reference_view_enabled:
            (
                view_key_valid_mask,
                view_query_valid_mask,
                geometric_view_valid_mask,
            ) = self._prepare_view_attention_masks(
                wrapped_reference_validity,
                B,
                num_views,
                H,
                W,
                x.device,
            )
            wrapped_flow_pixel_mask = self._prepare_wrapped_flow_pixel_mask(
                wrapped_reference_validity,
                B,
                num_views,
                H,
                W,
                x.device,
            )
        if self.wrapped_reference_transplant_enabled:
            wrapped_reference_transplant_mask = (
                self._prepare_wrapped_reference_transplant_mask(
                    wrapped_reference_validity,
                    wrapped_reference_confidence,
                    B,
                    num_views,
                    H,
                    W,
                    x.device,
                )
            )
        if self.patch_prope_attention_enabled or self.patch_pos_enc == "worldrope":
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
        render_reference_query_tokens = None
        if self.patch_render_query_source == "combined_fixed_reference":
            base_batch = B // num_views
            expected = (
                base_batch,
                self.in_channels,
                H,
                W,
            )
            if (
                render_reference_query_image is None
                or tuple(render_reference_query_image.shape) != expected
            ):
                actual = (
                    None
                    if render_reference_query_image is None
                    else tuple(render_reference_query_image.shape)
                )
                raise ValueError(
                    "combined-fixed reference queries require a pre-noise "
                    "render image shaped "
                    f"{expected}, got {actual}"
                )
            fixed_query_patches = F.unfold(
                render_reference_query_image.to(
                    device=x.device,
                    dtype=x.dtype,
                ),
                kernel_size=self.patch_size,
                stride=self.patch_size,
            ).transpose(1, 2)
            render_reference_query_tokens = self.s_embedder(
                fixed_query_patches
            )
        elif render_reference_query_image is not None:
            raise ValueError(
                "render_reference_query_image is only valid with "
                "patch_render_query_source=combined_fixed_reference"
            )

        t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)
        dtm_head_emb = None
        if dtm_head_x is not None:
            head_embedder = getattr(self, "dtm_head_t_embedder", None)
            if head_embedder is None:
                raise RuntimeError("restore.dtm needs core.dtm_head_t_embedder (built by PixDiTTrainer)")
            flag = getattr(self, "dtm_head_init_done", None)
            if flag is not None and int(flag) == 0:
                with torch.no_grad():                       # in place: optimizer/DDP keep the same tensors
                    for dst, src in zip(head_embedder.parameters(), self.t_embedder.parameters()):
                        dst.copy_(src)
                    cond = getattr(self, "dtm_cond_pixel_embedder", None)
                    if cond is not None and os.environ.get("DTM_COND_INIT", "pretrained") == "pretrained":
                        # S_k enters the head at the pretrained pixel-token scale (like x_t does normally),
                        # instead of from a zero projection that a fine-tuning LR can barely grow.
                        cond.proj.weight.copy_(self.pixel_embedder.proj.weight)
                        cond.proj.bias.copy_(self.pixel_embedder.proj.bias)
                    flag.fill_(1)
            dtm_head_emb = head_embedder(dtm_t_head.reshape(-1)).view(B, -1, self.hidden_size)
            outer_emb = getattr(self, "dtm_head_outer_embedder", None)
            if dtm_outer_t is not None and outer_emb is not None:
                ot = dtm_outer_t.to(device=x.device, dtype=torch.float32).reshape(-1).repeat_interleave(num_views)
                dtm_head_emb = dtm_head_emb + outer_emb(ot).view(B, -1, self.hidden_size)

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

        if self.wrapped_reference_sparse_tokens:
            if render_reference_query_tokens is not None:
                raise ValueError(
                    "combined-fixed reference queries are not supported "
                    "with sparse wrapped tokens"
                )
            if s is not None:
                raise ValueError(
                    "sparse wrapped tokens require internally computed "
                    "patch tokens (s=None)"
                )
            if text_on:
                raise ValueError(
                    "sparse wrapped tokens currently require image-only "
                    "attention"
                )
            if depth is not None or patch_geometry is not None:
                raise ValueError(
                    "sparse wrapped tokens do not yet support depth or patch "
                    "geometry inputs"
                )
            if ref_output_target:
                raise ValueError(
                    "sparse wrapped tokens do not support reference-output "
                    "decoding"
                )
            return self._forward_sparse_wrapped(
                x,
                t_emb,
                condition,
                x_patches,
                pos,
                view_key_valid_mask,
                view_query_valid_mask,
                local_patch_correspondence_indices,
                local_patch_correspondence_valid,
                H,
                W,
            )

        dtm_cond_rows = None
        if dtm_cond_x is not None:
            # restore.dtm kernel=cond: lazy init of the S_k embedders from the pretrained ones (bias stays zero).
            flag = getattr(self, "dtm_cond_init_done", None)
            if flag is not None and int(flag) == 0:
                with torch.no_grad():
                    if os.environ.get("DTM_COND_INIT", "pretrained") == "pretrained":
                        for dst, src in ((self.dtm_cond_patch_embedder, self.s_embedder),
                                         (self.dtm_cond_pix_embedder, self.pixel_embedder)):
                            for (n_d, p_d), (n_s, p_s) in zip(dst.named_parameters(), src.named_parameters()):
                                if p_d.shape == p_s.shape and not n_d.endswith("bias"):
                                    p_d.copy_(p_s)
                    flag.fill_(1)
            dtm_cond_rows = torch.zeros_like(x)
            dtm_cond_rows.view(B // num_views, num_views, *x.shape[1:])[:, 0] = dtm_cond_x.to(x.dtype)
        # DTM sampling: the backbone reads only (S_k, outer t, refs), never Y_s or the inner time, so its tokens
        # are identical for every inner step of one outer step. The sampler passes one dict per outer step;
        # the first call stores the normalised tokens s_n, later calls skip the 26 patch blocks (paper: the
        # backbone runs once per transition, the head N times).
        dtm_cached = (dtm_cache is not None and dtm_head_x is not None and "s_n" in dtm_cache
                      and dtm_cache["s_n"].shape[0] == B)
        if dtm_cached:
            s_n = dtm_cache["s_n"]
            s = torch.nn.functional.silu(dtm_head_emb.to(s_n.dtype) + s_n)
            mlp_head = getattr(self, "dtm_mlp_head", None)
            if mlp_head is not None:
                row0 = torch.arange(B, device=x.device) % num_views == 0
                P = self.patch_size
                y_tok = torch.nn.functional.unfold(dtm_head_x[row0], kernel_size=P, stride=P).transpose(1, 2)
                v_tok = mlp_head(y_tok.to(s_n.dtype), s_n[row0], dtm_head_emb[row0].to(s_n.dtype))
                v = torch.nn.functional.fold(v_tok.transpose(1, 2).float(), (H, W), kernel_size=P, stride=P)
                output = v.new_zeros((B, self.out_channels, H, W))
                output[row0] = v
                return output.to(x.dtype)
        if s is None and not dtm_cached:
            s0 = self.s_embedder(x_patches)
            if dtm_cond_rows is not None:
                cond_tok = self.dtm_cond_patch_embedder(torch.nn.functional.unfold(
                    dtm_cond_rows, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2))
                row0 = (torch.arange(B, device=x.device) % num_views == 0).to(cond_tok.dtype).view(B, 1, 1)
                s0 = s0 + cond_tok * row0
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
            saved_patch_skips = {}
            for i in range(self.patch_depth):
                block_number = i + 1
                if (
                    self.patch_skip_router is not None
                    and self.patch_skip_router.has_destination(block_number)
                ):
                    s, skip_result = self.patch_skip_router.fuse_before(
                        block_number,
                        s,
                        saved_patch_skips,
                    )
                    if skip_result is not None:
                        skip_key, skip_diagnostics = skip_result
                        self.last_patch_skips[skip_key] = skip_diagnostics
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
                    view_attention_matrix=self.view_attention_matrix,
                    view_key_valid_mask=view_key_valid_mask,
                    view_query_valid_mask=view_query_valid_mask,
                    wrapped_reference_view=(
                        self.wrapped_reference_view_enabled
                    ),
                    reference_attention_mode=(
                        self.patch_reference_attention_mode
                    ),
                    wrapped_attention_mode=(
                        self.patch_wrapped_attention_mode
                    ),
                    patch_correspondence_indices=(
                        local_patch_correspondence_indices
                    ),
                    patch_correspondence_valid=(
                        local_patch_correspondence_valid
                    ),
                    local_neighbourhood=(
                        self.patch_local_attention_neighbourhood
                    ),
                    local_attention_logit_bias=(
                        self.patch_local_attention_logit_bias
                    ),
                    render_query_from_wrapped=(
                        self.patch_render_query_source
                        in ("wrapped_valid", "wrapped_fixed_valid")
                    ),
                    wrapped_render_query_valid_mask=(
                        geometric_view_valid_mask[:, -1]
                        if geometric_view_valid_mask is not None
                        else None
                    ),
                    render_reference_query_x=(
                        render_reference_query_tokens
                    ),
                    prope_w2cs=prope_w2cs,
                    prope_intrinsics=prope_intrinsics,
                    grid_height=Hs,
                    grid_width=Ws,
                )
                if 0 < self.repa_encoder_index == block_number:
                    self.last_repa_tokens = s
                if (
                    self.patch_grid_fusion is not None
                    and self.patch_grid_fusion_block == block_number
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
                if (
                    wrapped_reference_transplant_mask is not None
                    and self.wrapped_reference_transplant_block == block_number
                ):
                    s = self._transplant_wrapped_reference_tokens(
                        s,
                        wrapped_reference_transplant_mask,
                        B,
                        num_views,
                        L,
                    )
                if self.patch_skip_router is not None:
                    self.patch_skip_router.save_after(
                        block_number,
                        s,
                        saved_patch_skips,
                    )
            if dtm_head_emb is None:
                s = torch.nn.functional.silu(t_emb + s)
            else:
                # DTM: the backbone never sees the head's input Y_sigma, and nothing bounded |s|, so training
                # inflated s by ~1e4 and drowned Y_sigma in the head (it stopped depending on its own input).
                # Normalise s to unit RMS per token and rescale with a learnable gain initialised to the
                # pretrained RMS of s (measured at the first DTM forward), so s can change direction but not
                # blow up in magnitude.
                rms = s.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                gain = getattr(self, "dtm_s_gain", None)
                if gain is not None and int(self.dtm_s_gain_init) == 0:
                    with torch.no_grad():
                        gain.fill_(float(rms.mean()))
                        self.dtm_s_gain_init.fill_(1)
                s_n = (s.float() / rms).to(s.dtype) * (gain if gain is not None else 1.0)
                if dtm_cache is not None:
                    dtm_cache["s_n"] = s_n.detach()
                s = torch.nn.functional.silu(dtm_head_emb + s_n)
                mlp_head = getattr(self, "dtm_mlp_head", None)
                if mlp_head is not None:
                    # Paper head: per-token MLP on the render row only; ref rows get zero output (no loss on them).
                    row0 = torch.arange(B, device=x.device) % num_views == 0
                    P = self.patch_size
                    y_tok = torch.nn.functional.unfold(dtm_head_x[row0], kernel_size=P, stride=P).transpose(1, 2)
                    v_tok = mlp_head(y_tok.to(s_n.dtype), s_n[row0], dtm_head_emb[row0].to(s_n.dtype))
                    v = torch.nn.functional.fold(v_tok.transpose(1, 2).float(), (H, W), kernel_size=P, stride=P)
                    output = v.new_zeros((B, self.out_channels, H, W))
                    output[row0] = v
                    return output.to(x.dtype)
        elif (
            self.patch_grid_fusion is not None
            or self.patch_skip_router is not None
        ):
            raise ValueError(
                "patch-grid fusion and patch skips require internally "
                "computed patch tokens (s=None)"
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

        pixel_row_mask = torch.ones(B, dtype=torch.bool, device=x.device)
        view_indices = torch.arange(B, device=x.device) % num_views
        if not self.render_pit_enabled:
            pixel_row_mask &= view_indices != 0
        if not self.reference_pit_enabled:
            keep_non_reference = view_indices == 0
            if self.wrapped_reference_view_enabled:
                keep_non_reference |= view_indices == num_views - 1
            pixel_row_mask &= keep_non_reference
        if dtm_head_x is not None:
            pixel_row_mask &= view_indices == 0            # the head decodes the difference row only
        pixel_rows = int(pixel_row_mask.sum().item())
        pixel_x = (x if dtm_head_x is None else dtm_head_x)[pixel_row_mask]
        s_cond = s.view(B, L, self.hidden_size)[pixel_row_mask].reshape(
            pixel_rows * L,
            self.hidden_size,
        )
        x_pixels = self.pixel_embedder(
            pixel_x,
            img_height=H,
            img_width=W,
            patch_size=self.patch_size,
        )
        if dtm_head_x is not None and getattr(self, "dtm_cond_pixel_embedder", None) is not None:
            # DTM head conditioning on the current state's own pixels (render rows of the swapped x = S_k).
            x_pixels = x_pixels + self.dtm_cond_pixel_embedder(
                x[pixel_row_mask], img_height=H, img_width=W, patch_size=self.patch_size,
            )
        if dtm_cond_rows is not None:
            cond_pix = self.dtm_cond_pix_embedder(
                dtm_cond_rows[pixel_row_mask], img_height=H, img_width=W, patch_size=self.patch_size,
            )
            row0 = (view_indices[pixel_row_mask] == 0).to(cond_pix.dtype)
            row0 = row0.repeat_interleave(cond_pix.shape[0] // max(1, pixel_rows))
            x_pixels = x_pixels + cond_pix * row0.view(-1, *([1] * (cond_pix.dim() - 1)))
        if depth is not None:
            x_pixels = x_pixels + self._embed_pixel_depth(
                depth[pixel_row_mask],
                H,
                W,
            )
        # The text padding mask only concerns the patch blocks' text keys; pixel attention is
        # image-only. The legacy path forwards it anyway (unchanged); the isolation path, which
        # builds a correct text-key mask, must not hand a [B,1,1,Ltxt+V*L] key mask to it.
        pixel_mask = (
            None
            if isolate_refs or not self.reference_pit_enabled
            else mask
        )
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
        decoded = self._decode_pixels(
            pixel_features,
            pixel_rows,
            L,
            H,
            W,
        )
        if pixel_rows == B:
            output = decoded
        else:
            output = decoded.new_zeros((B, self.out_channels, H, W))
            output[pixel_row_mask] = decoded
        if wrapped_flow_pixel_mask is not None:
            flow_scale = output.new_ones(
                B // num_views,
                num_views,
                1,
                H,
                W,
            )
            flow_scale[:, -1] = wrapped_flow_pixel_mask.to(output.dtype)
            output = (
                output.view(
                    B // num_views,
                    num_views,
                    self.out_channels,
                    H,
                    W,
                )
                * flow_scale
            ).reshape_as(output)
        return output

    def _decode_pixels(self, x_pixels, rows, L, H, W):
        """Shared image head: ``[rows*L, P2, D]`` pixel features -> ``[rows, C, H, W]``."""
        x_pixels = self.final_layer(x_pixels)
        return self._fold_pixel_predictions(x_pixels, rows, L, H, W)

    def _fold_pixel_predictions(self, x_pixels, rows, L, H, W):
        """Fold already-projected per-patch pixels into image rows."""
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
