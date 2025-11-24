from __future__ import annotations

from copy import deepcopy
from itertools import zip_longest
from typing import Iterable, Mapping, Optional, Sequence, Sized

import torch
from tqdm import tqdm

from src.modules.thought_matrix_baseline import ThoughtMatrixBaseline


def compute_update(
    model,
    data_ix: Iterable[Mapping[str, torch.Tensor]],
    data_x: Iterable[Mapping[str, torch.Tensor]],
    update_layers: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
    num_examples: Optional[int] = None,
    c1: float = 0.015,
    c2: float = 0.0,
) -> object:
    """
    Compute DeltaI matrices from paired datasets and apply them to the model copy.

    Args:
        model: Base transformer model whose FFN weights will be updated.
        data_ix: Iterable of tokenized samples containing inserted-prefix sequences (I, x_1, ..., x_n).
        data_x: Iterable of tokenized samples containing base sequences (x_1, ..., x_n).
        update_layers: Optional sequence of layer indices to update (defaults to all layers).
        device: Optional device override used for all ThoughtMatrix computations.
        num_examples: Optional cap on the number of paired samples to process.
        c1: Weight scaling factor passed to ThoughtMatrixBaseline.
        c2: Bias scaling factor passed to ThoughtMatrixBaseline.

    Returns:
        Updated copy of the model with aggregated DeltaI applied.
    """
    device = device or next(model.parameters()).device
    thought_matrix = ThoughtMatrixBaseline(model, device=device, c_1=c1, c_2=c2)

    updated_model = deepcopy(model)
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
        seen = set()
        unique_layers = []
        for idx in target_layers:
            if idx not in seen:
                seen.add(idx)
                unique_layers.append(idx)
        target_layers = unique_layers

    if not target_layers:
        raise ValueError("No transformer layers available for DeltaI updates.")

    layer_positions = {layer_idx: position for position, layer_idx in enumerate(target_layers)}

    def apply_delta_to_layers(delta_w_tensor: torch.Tensor, delta_b_tensor: torch.Tensor) -> None:
        for layer_idx in target_layers:
            position = layer_positions[layer_idx]
            delta_layer = delta_w_tensor[position]
            mlp = layers[layer_idx].mlp
            for proj_name in ("up_proj", "gate_proj"):
                proj = getattr(mlp, proj_name)
                weight = proj.weight
                delta_layer_cast = delta_layer.to(dtype=weight.dtype, device=weight.device)
                with torch.no_grad():
                    delta_weight = torch.matmul(weight, delta_layer_cast)
                    weight.add_(delta_weight)

            down_proj = mlp.down_proj
            bias = getattr(down_proj, "bias", None)
            if bias is None:
                continue
            delta_bias = delta_b_tensor[position].reshape(-1)
            delta_bias_cast = delta_bias.to(dtype=bias.dtype, device=bias.device)
            with torch.no_grad():
                bias.add_(delta_bias_cast)

    examples_remaining = num_examples
    accumulated_delta_w: Optional[torch.Tensor] = None
    accumulated_delta_b: Optional[torch.Tensor] = None
    processed_examples = 0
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
        desc="Computing DeltaI",
        unit="sample",
    )

    try:
        for sample_ix, sample_x in zip_longest(data_ix, data_x):
            if examples_remaining is not None and examples_remaining <= 0:
                break

            if sample_ix is None or sample_x is None:
                break

            delta_w, delta_b = thought_matrix.compute_delta_I(
                sample_ix,
                sample_x,
                target_layers=target_layers,
            )
            delta_w = delta_w.to(dtype=torch.float64)
            delta_b = delta_b.to(dtype=torch.float64)

            if accumulated_delta_w is None:
                accumulated_delta_w = torch.zeros_like(delta_w)
            if accumulated_delta_b is None:
                accumulated_delta_b = torch.zeros_like(delta_b)

            accumulated_delta_w += delta_w
            accumulated_delta_b += delta_b
            processed_examples += 1
            progress_bar.update(1)
            if examples_remaining is not None:
                examples_remaining -= 1
    finally:
        progress_bar.close()
        thought_matrix.remove_hooks()

    if accumulated_delta_w is None or accumulated_delta_b is None or processed_examples == 0:
        return updated_model

    # denom = processed_examples
    denom = 300 # Original paper uses a fixed denom of 300
    mean_delta_w = accumulated_delta_w / denom
    mean_delta_b = accumulated_delta_b / denom
    apply_delta_to_layers(mean_delta_w, mean_delta_b)

    return updated_model
