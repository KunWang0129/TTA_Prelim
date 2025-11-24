from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .explicit_forward import ExplicitForwardPass


class ThoughtMatrixBaseline:
    """
    Aggregate FFN activations from a single sample into layer-wise thought matrices.
    """

    def __init__(self, model,
                  device: Optional[torch.device] = None,
                  c_1: float = 0.015,
                  c_2: float = 0.0) -> None:
        """
        Args:
            model: Transformer causal LM with accessible ``layers`` modules.
            device: Optional device override used for forward passes.
        """
        self.device = device or next(model.parameters()).device
        self.forward_pass = ExplicitForwardPass(model, device=self.device)
        self.num_layers = self.forward_pass.get_num_layers()
        self.c_1 = c_1
        self.c_2 = c_2


    def compute_s(
        self,
        sample_ix: Mapping[str, torch.Tensor],
        sample_x: Mapping[str, torch.Tensor],
        target_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute sum_j delta_j a_j^T and the corresponding delta bias terms.

        Args:
            sample_ix: Tokenized tensors containing prefix with an inserted sentinel token (I, x_1, ..., x_n).
            sample_x: Tokenized tensors containing the base sequence (x_1, ..., x_n).

        Returns:
            Tuple ``(s, delta_b)`` where ``s`` has shape
            ``(L, hidden_dim, hidden_dim)`` and ``delta_b`` has shape
            ``(L, hidden_dim, 1)`` for ``L`` selected layers.
        """
        selected_layers = self._resolve_layer_indices(target_layers)
        inputs_x = self._prepare_inputs(sample_x)
        inputs_ix = self._prepare_inputs(sample_ix)

        input_ids_x = inputs_x["input_ids"] # (1, seq_len)
        input_ids_ix = inputs_ix["input_ids"] # (1, seq_len_ix)

        seq_len = input_ids_x.size(1)
        i_length = input_ids_ix.size(1) - seq_len
        accumulated_S: Optional[List[torch.Tensor]] = None
        accumulated_Deltab: Optional[List[torch.Tensor]] = None

        for prefix_len in range(1, seq_len + 1):
            # Run base sequence prefix to capture a_j.
            prefix_inputs_x = {key: self._slice_prefix(value, prefix_len) for key, value in inputs_x.items()}
            with torch.no_grad():
                self.forward_pass.forward(**prefix_inputs_x)

            base_reference = self.forward_pass.get_layer_ffn_input(selected_layers[0])
            if base_reference is None:
                raise RuntimeError(f"Missing FFN inputs for layer {selected_layers[0]}.")
            hidden_dim = base_reference.shape[-1]

            if accumulated_S is None:
                accumulated_S = [
                    torch.zeros(
                        (hidden_dim, hidden_dim),
                        dtype=torch.float64,
                        device=self.device,
                    )
                    for _ in selected_layers
                ]
            if accumulated_Deltab is None:
                accumulated_Deltab = [
                    torch.zeros(
                        (hidden_dim, 1),
                        dtype=torch.float64,
                        device=self.device,
                    )
                    for _ in selected_layers
                ]

            x_vectors: List[torch.Tensor] = []
            for layer_idx in selected_layers:
                activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                if activation is None:
                    raise RuntimeError(f"Missing FFN inputs for layer {layer_idx}.")
                vector = (
                    activation[:, -1, :]
                    .detach()
                    .to(dtype=torch.float64)
                    .squeeze(0)
                )
                x_vectors.append(vector)

            # Run augmented sequence prefix to capture delta_j.
            prefix_inputs_ix = {
                key: self._slice_prefix(value, prefix_len + i_length) for key, value in inputs_ix.items()
            }
            with torch.no_grad():
                self.forward_pass.forward(**prefix_inputs_ix)

            for list_idx, layer_idx in enumerate(selected_layers):
                activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                if activation is None:
                    raise RuntimeError(f"Missing FFN inputs for layer {layer_idx}.")

                ix_vector = (
                    activation[:, -1, :]
                    .detach()
                    .to(dtype=torch.float64)
                    .squeeze(0)
                )
                delta = ix_vector - x_vectors[list_idx]
                accumulated_S[list_idx] += torch.outer(delta, x_vectors[list_idx])
                accumulated_Deltab[list_idx] += delta.unsqueeze(-1)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if accumulated_S is None:
            raise RuntimeError("No activations were aggregated; ensure sequences are non-empty.")

        if accumulated_Deltab is None:
            raise RuntimeError("No delta bias terms were aggregated; ensure sequences are non-empty.")

        return torch.stack(accumulated_S, dim=0), torch.stack(accumulated_Deltab, dim=0)

    def compute_delta(
        self,
        sample_ix: Mapping[str, torch.Tensor],
        sample_x: Mapping[str, torch.Tensor],
        target_layers: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """
        Compute summed FFN input deltas between augmented and base prefixes.

        Args:
            sample_ix: Tokenized tensors containing prefix with an inserted sentinel token (I, x_1, ..., x_n).
            sample_x: Tokenized tensors containing the base sequence (x_1, ..., x_n).

        Returns:
            Tensor ``(L, hidden_dim, 1)`` aggregating delta vectors for ``L`` layers.
        """
        selected_layers = self._resolve_layer_indices(target_layers)
        inputs_x = self._prepare_inputs(sample_x)
        inputs_ix = self._prepare_inputs(sample_ix)

        input_ids_x = inputs_x["input_ids"]
        input_ids_ix = inputs_ix["input_ids"]

        seq_len = input_ids_x.size(1)
        i_length = input_ids_ix.size(1) - seq_len
        accumulated_Deltab: Optional[List[torch.Tensor]] = None

        for prefix_len in range(1, seq_len + 1):
            prefix_inputs_x = {key: self._slice_prefix(value, prefix_len) for key, value in inputs_x.items()}
            with torch.no_grad():
                self.forward_pass.forward(**prefix_inputs_x)

            base_reference = self.forward_pass.get_layer_ffn_input(selected_layers[0])
            if base_reference is None:
                raise RuntimeError(f"Missing FFN inputs for layer {selected_layers[0]}.")
            hidden_dim = base_reference.shape[-1]

            base_vectors: List[torch.Tensor] = []
            for layer_idx in selected_layers:
                activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                if activation is None:
                    raise RuntimeError(f"Missing FFN inputs for layer {layer_idx}.")
                vector = (
                    activation[:, -1, :]
                    .detach()
                    .to(dtype=torch.float64)
                    .squeeze(0)
                )
                base_vectors.append(vector)

            prefix_inputs_ix = {
                key: self._slice_prefix(value, prefix_len + i_length) for key, value in inputs_ix.items()
            }
            with torch.no_grad():
                self.forward_pass.forward(**prefix_inputs_ix)

            if accumulated_Deltab is None:
                accumulated_Deltab = [
                    torch.zeros(
                        (hidden_dim, 1),
                        dtype=torch.float64,
                        device=self.device,
                    )
                    for _ in selected_layers
                ]

            for list_idx, layer_idx in enumerate(selected_layers):
                activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                augmented_vector = (
                    activation[:, -1, :]
                    .detach()
                    .to(dtype=torch.float64)
                    .squeeze(0)
                )
                delta = augmented_vector - base_vectors[list_idx]
                accumulated_Deltab[list_idx] += delta.unsqueeze(-1)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if accumulated_Deltab is None:
            raise RuntimeError("No activations were aggregated; ensure sequences are non-empty.")

        return torch.stack(accumulated_Deltab, dim=0)

    def compute_delta_I(
        self,
        sample_ix: Mapping[str, torch.Tensor],
        sample_x: Mapping[str, torch.Tensor],
        target_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute DeltaI matrices using summed s and base thought matrix.

        Args:
            sample_ix: Tokenized tensors containing the inserted-prefix sequence (I, x_1, ..., x_n).
            sample_x: Tokenized tensors containing the base sequence (x_1, ..., x_n).
            bias_only: When ``True``, skip matrix computation and only return bias deltas.
            weights_only: When ``True``, zero out bias deltas in the returned tuple.

        Returns:
            Tuple ``(delta_W, delta_b)`` where ``delta_W`` has shape
            ``(L, hidden_dim, hidden_dim)`` and ``delta_b`` has shape
            ``(L, hidden_dim, 1)`` for ``L`` selected layers.
        """
        selected_layers = self._resolve_layer_indices(target_layers)
        inputs_x = self._prepare_inputs(sample_x)
        input_ids_x = inputs_x["input_ids"]
        seq_len = input_ids_x.size(1)
        normalization_factor = 1.0 / (seq_len)

        s, delta_b = self.compute_s(
            sample_ix,
            sample_x,
            target_layers=selected_layers,
        ) # (len(selected_layers), hidden_dim, hidden_dim)

        delta_W = s.to(dtype=torch.float64) * normalization_factor * self.c_1
        delta_b = delta_b.to(dtype=torch.float64) * normalization_factor * self.c_2
        return delta_W, delta_b

    def remove_hooks(self) -> None:
        """Remove registered hooks to avoid leaks."""
        self.forward_pass.remove_hooks()

    def _prepare_inputs(self, sample: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Move tensor inputs onto the target device and validate essentials."""
        inputs: Dict[str, torch.Tensor] = {}
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                inputs[key] = value.to(self.device)
        return inputs

    def _slice_prefix(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        """Return a view containing the first ``length`` positions along the final dimension."""
        return tensor[..., :length]

    def _resolve_layer_indices(
        self,
        target_layers: Optional[Sequence[int]],
    ) -> List[int]:
        """Normalize layer index selections and validate bounds."""
        if target_layers is None:
            return list(range(self.num_layers))

        resolved: List[int] = []
        for layer_idx in target_layers:
            if layer_idx not in resolved:
                resolved.append(layer_idx)
        return resolved

    def __del__(self) -> None:
        """Ensure hooks are released when the instance is destroyed."""
        self.remove_hooks()
