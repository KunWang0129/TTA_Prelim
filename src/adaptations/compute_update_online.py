from __future__ import annotations

from copy import deepcopy
from itertools import zip_longest
from typing import Iterable, List, Mapping, Optional, Sequence, Sized, Tuple

import torch
from tqdm import tqdm

from code.learning.TTA_Prelim.src.modules.thought_matrix_lstsq import ThoughtMatrix


def compute_update_online(
    model,
    data_ix: Iterable[Mapping[str, torch.Tensor]],
    data_x: Iterable[Mapping[str, torch.Tensor]],
    update_layers: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
    num_examples: Optional[int] = None,
    batch_size: int = 1,
    c1: float = 0.1,
    c2: float = 0.1,
) -> object:
    """
    Apply DeltaI updates in an online fashion: for each `(Ix, x)` pair, update
    each targeted layer before proceeding to the next.

    Args:
        model: Base transformer model whose FFN weights will be updated.
        data_ix: Iterable of tokenized samples containing inserted-prefix sequences (I, x_1, ..., x_n).
        data_x: Iterable of tokenized samples containing base sequences (x_1, ..., x_n).
        update_layers: Optional sequence of layer indices to update (defaults to all layers).
        device: Optional device override used for all ThoughtMatrix computations.
        num_examples: Optional cap on the number of paired samples to process.
        batch_size: Number of paired samples to aggregate before applying an update.
        c1: Coefficient for delta_W computation (default: 0.1).
        c2: Coefficient for delta_b computation (default: 0.1).

    Returns:
        Updated copy of the model with aggregated DeltaI applied.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    updated_model = deepcopy(model)
    device = device or next(updated_model.parameters()).device
    thought_matrix = ThoughtMatrix(updated_model, device=device, c1=c1, c2=c2)

    layers = (
        updated_model.model.layers
        if hasattr(updated_model, "model")
        else updated_model.layers
    )
    num_layers = len(layers)

    if update_layers is None:
        target_layers = list(range(num_layers))
    else:
        target_layers = list(update_layers)
        invalid = [idx for idx in target_layers if idx < 0 or idx >= num_layers]
        if invalid:
            raise IndexError(f"Layer indices out of range: {invalid}.")
        if not target_layers:
            raise ValueError("update_layers must include at least one layer index.")
        unique_layers = []
        seen = set()
        for idx in sorted(target_layers):
            if idx not in seen:
                seen.add(idx)
                unique_layers.append(idx)
        target_layers = unique_layers

    if not target_layers:
        raise ValueError("No transformer layers available for DeltaI updates.")

    examples_remaining = num_examples
    batch_pairs: List[Tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]]] = []

    progress_total: Optional[int]
    if num_examples is not None:
        progress_total = num_examples
    else:
        progress_total = None
        if isinstance(data_ix, Sized) and isinstance(data_x, Sized):
            try:
                progress_total = min(len(data_ix), len(data_x))
            except TypeError:
                progress_total = None

    progress_bar = tqdm(
        total=progress_total,
        desc="Computing DeltaI (online)",
        unit="sample",
    )

    try:
        for sample_ix, sample_x in zip_longest(data_ix, data_x):
            if examples_remaining is not None and examples_remaining <= 0:
                break

            if sample_ix is None or sample_x is None:
                break

            batch_pairs.append((sample_ix, sample_x))
            progress_bar.update(1)
            progress_bar.refresh()

            if examples_remaining is not None:
                examples_remaining -= 1

            if len(batch_pairs) >= batch_size:
                _process_batch(
                    thought_matrix=thought_matrix,
                    layers=layers,
                    batch_pairs=batch_pairs,
                    target_layers=target_layers,
                )
                batch_pairs.clear()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if batch_pairs:
            _process_batch(
                thought_matrix=thought_matrix,
                layers=layers,
                batch_pairs=batch_pairs,
                target_layers=target_layers,
            )
            batch_pairs.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        progress_bar.close()
        thought_matrix.remove_hooks()

    return updated_model


def _process_batch(
    thought_matrix: ThoughtMatrix,
    layers,
    batch_pairs: Sequence[Tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]]],
    target_layers: Sequence[int],
) -> None:
    """Aggregate per-layer deltas across the batch, then apply the update."""
    batch_size = len(batch_pairs)
    if batch_size == 0:
        return

    for sample_ix, sample_x in batch_pairs:
        thought_matrix.accumulate_sample(
            sample_ix=sample_ix,
            sample_x=sample_x,
            target_layers=target_layers,
        )

    delta_w, delta_b = thought_matrix.solve_deltaI(target_layers)
    delta_w = delta_w.to(dtype=torch.float64)
    delta_b = delta_b.to(dtype=torch.float64)

    layer_positions = {layer_idx: position for position, layer_idx in enumerate(target_layers)}
    for layer_idx in target_layers:
        position = layer_positions[layer_idx]
        _apply_layer_delta(
            layer=layers[layer_idx],
            delta_w=delta_w[position],
            delta_b=delta_b[position],
        )


def _apply_layer_delta(
    layer,
    delta_w: torch.Tensor,
    delta_b: torch.Tensor,
) -> None:
    """
    Apply the provided DeltaI adjustments to the layer in place.
    """
    mlp = layer.mlp

    up_proj = getattr(mlp, "up_proj", None)
    if up_proj is None:
        raise AttributeError("Expected layer to expose 'mlp.up_proj'.")

    weight = up_proj.weight
    delta_w_cast = delta_w.to(dtype=weight.dtype, device=weight.device)
    with torch.no_grad():
        delta_weight = torch.matmul(weight, delta_w_cast)
        weight.add_(delta_weight)

    down_proj = mlp.down_proj
    bias = getattr(down_proj, "bias", None)
    if bias is None:
        raise ValueError(
            "Expected 'mlp.down_proj.bias' to be initialized. "
            "Load models via 'src.utils.model_utils.load_model' before applying DeltaI."
        )

    delta_bias = delta_b.reshape(-1)
    delta_bias_cast = delta_bias.to(dtype=bias.dtype, device=bias.device)
    with torch.no_grad():
        bias.add_(delta_bias_cast)
