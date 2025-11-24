from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .explicit_forward import ExplicitForwardPass


class ThoughtMatrix:
    """
    Aggregate FFN activations from a single sample into layer-wise thought matrices.
    """

    def __init__(self, model, device: Optional[torch.device] = None, c1: float = 0.1, c2: float = 0.1) -> None:
        """
        Args:
            model: Transformer causal LM with accessible ``layers`` modules.
            device: Optional device override used for forward passes.
            c1: Coefficient for delta_W computation (default: 0.1).
            c2: Coefficient for delta_b computation (default: 0.1).
        """
        self.device = device or next(model.parameters()).device
        self.forward_pass = ExplicitForwardPass(model, device=self.device)
        self.num_layers = self.forward_pass.get_num_layers()
        self.c1 = c1
        self.c2 = c2
        self.reset()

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
        _, _, delta_bias = self._collect_prefix_activations(
            sample_x,
            selected_layers,
            sample_ix=sample_ix,
        )

        if delta_bias is None:
            raise RuntimeError("Failed to collect delta bias terms; ensure sample_ix is provided.")

        return delta_bias.unsqueeze(-1)

    def remove_hooks(self) -> None:
        """Remove registered hooks to avoid leaks."""
        self.forward_pass.remove_hooks()

    def reset(self, layers: Optional[Sequence[int]] = None) -> None:
        """
        Clear cached activations for the specified layers (or all layers when ``None``).
        """
        if layers is None:
            self._accumulated_a: Dict[int, List[torch.Tensor]] = {}
            self._accumulated_delta: Dict[int, List[torch.Tensor]] = {}
            self._accumulated_bias: Dict[int, torch.Tensor] = {}
            self._accumulated_counts: Dict[int, int] = {}
            return

        for layer_idx in layers:
            self._accumulated_a.pop(layer_idx, None)
            self._accumulated_delta.pop(layer_idx, None)
            self._accumulated_bias.pop(layer_idx, None)
            self._accumulated_counts.pop(layer_idx, None)

    def accumulate_sample(
        self,
        sample_ix: Mapping[str, torch.Tensor],
        sample_x: Mapping[str, torch.Tensor],
        target_layers: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Collect FFN activations and deltas for the provided sample and store them for later solving.
        """
        selected_layers = self._resolve_layer_indices(target_layers)
        base_tensor, delta_tensor, delta_bias = self._collect_prefix_activations(
            sample_x,
            selected_layers,
            sample_ix=sample_ix,
        )

        if delta_tensor is None or delta_bias is None:
            raise RuntimeError("Failed to collect augmented activations; ensure sample_ix is provided.")

        for list_idx, layer_idx in enumerate(selected_layers):
            layer_a = base_tensor[list_idx]
            layer_delta = delta_tensor[list_idx]
            count = layer_a.size(0)

            self._accumulated_a.setdefault(layer_idx, []).append(layer_a)
            self._accumulated_delta.setdefault(layer_idx, []).append(layer_delta)

            bias_accumulator = self._accumulated_bias.get(layer_idx)
            if bias_accumulator is None:
                bias_accumulator = torch.zeros_like(delta_bias[list_idx])
            bias_accumulator += delta_bias[list_idx]
            self._accumulated_bias[layer_idx] = bias_accumulator

            prev_count = self._accumulated_counts.get(layer_idx, 0)
            self._accumulated_counts[layer_idx] = prev_count + count

    def solve_delta_I(
        self,
        target_layers: Optional[Sequence[int]] = None,
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Solve the least-squares system for all accumulated activations and deltas.
        """
        selected_layers = self._resolve_layer_indices(target_layers)
        delta_matrices: List[torch.Tensor] = []
        bias_vectors: List[torch.Tensor] = []

        for layer_idx in selected_layers:
            activations = self._accumulated_a.get(layer_idx)
            deltas = self._accumulated_delta.get(layer_idx)
            bias = self._accumulated_bias.get(layer_idx)
            count = self._accumulated_counts.get(layer_idx, 0)

            if not activations or not deltas or bias is None or count <= 0:
                raise RuntimeError(
                    f"No accumulated activations for layer {layer_idx}; "
                    "ensure accumulate_sample is called before solve_deltaI."
                )

            a_matrix = torch.cat(activations, dim=0)
            delta_matrix = torch.cat(deltas, dim=0)

            # Compute moment matrices for pseudo-inverse solve
            normalization = 1.0 / float(count)
            z_matrix = a_matrix.T @ a_matrix
            s_matrix = delta_matrix.T @ a_matrix
            z_normalized = z_matrix
            s_normalized = s_matrix
            z_pinv = torch.linalg.pinv(z_normalized)
            delta_temp = s_normalized @ z_pinv

            # a_pinv = torch.linalg.pinv(a_matrix)
            # delta_temp = delta_matrix.T @ a_pinv.T

            delta_matrices.append(delta_temp * self.c1)
            # delta_matrices.append(s_normalized * self.c1 * normalization)  # Google's baseline
            bias_vectors.append(bias.unsqueeze(-1) * self.c2 * normalization)

        delta_W = torch.stack(delta_matrices, dim=0)
        delta_b = torch.stack(bias_vectors, dim=0)

        if reset:
            self.reset(selected_layers)

        return delta_W, delta_b

    def _collect_prefix_activations(
        self,
        sample_x: Mapping[str, torch.Tensor],
        selected_layers: Sequence[int],
        sample_ix: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Collect base activations and optional deltas across all prefixes.

        Returns:
            Tuple of ``(base_tensor, delta_tensor, delta_bias)``, where base_tensor has
            shape ``(L, seq_len, hidden_dim)``. ``delta_tensor`` and ``delta_bias``
            are populated when ``sample_ix`` is provided, representing per-prefix
            deltas and their sums respectively.
        """
        inputs_x = self._prepare_inputs(sample_x)
        input_ids_x = inputs_x["input_ids"]
        if input_ids_x.dim() != 2 or input_ids_x.size(0) != 1:
            raise ValueError("Expected sample_x tensors to include a batch dimension of size 1.")

        seq_len = input_ids_x.size(1)

        inputs_ix = None
        i_length = 0
        if sample_ix is not None:
            inputs_ix = self._prepare_inputs(sample_ix)
            input_ids_ix = inputs_ix["input_ids"]
            if input_ids_ix.dim() != 2 or input_ids_ix.size(0) != 1:
                raise ValueError("Expected sample_ix tensors to include a batch dimension of size 1.")
            i_length = input_ids_ix.size(1) - seq_len
            if i_length <= 0:
                raise ValueError("Augmented sequence must be longer than the base sequence.")

        base_vectors: Optional[List[List[torch.Tensor]]] = None
        delta_vectors: Optional[List[List[torch.Tensor]]] = None
        delta_bias: Optional[List[torch.Tensor]] = None

        for prefix_len in range(1, seq_len + 1):
            prefix_inputs_x = {key: self._slice_prefix(value, prefix_len) for key, value in inputs_x.items()}
            with torch.no_grad():
                self.forward_pass.forward(**prefix_inputs_x)

            reference = self.forward_pass.get_layer_ffn_input(selected_layers[0])
            if reference is None:
                raise RuntimeError(f"Missing FFN inputs for layer {selected_layers[0]}.")
            hidden_dim = reference.shape[-1]

            if base_vectors is None:
                base_vectors = [[] for _ in selected_layers]
                if inputs_ix is not None:
                    delta_vectors = [[] for _ in selected_layers]
                    delta_bias = [
                        torch.zeros(hidden_dim, dtype=torch.float64, device=self.device)
                        for _ in selected_layers
                    ]

            for list_idx, layer_idx in enumerate(selected_layers):
                activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                if activation is None:
                    raise RuntimeError(f"Missing FFN inputs for layer {layer_idx}.")
                base_vector = (
                    activation[:, -1, :]
                    .detach()
                    .to(dtype=torch.float64)
                    .squeeze(0)
                )
                base_vectors[list_idx].append(base_vector)

            if inputs_ix is not None:
                prefix_inputs_ix = {
                    key: self._slice_prefix(value, prefix_len + i_length) for key, value in inputs_ix.items()
                }
                with torch.no_grad():
                    self.forward_pass.forward(**prefix_inputs_ix)

                assert delta_vectors is not None and delta_bias is not None
                for list_idx, layer_idx in enumerate(selected_layers):
                    activation = self.forward_pass.get_layer_ffn_input(layer_idx)
                    if activation is None:
                        raise RuntimeError(f"Missing FFN inputs for layer {layer_idx}.")
                    augmented_vector = (
                        activation[:, -1, :]
                        .detach()
                        .to(dtype=torch.float64)
                        .squeeze(0)
                    )
                    delta = augmented_vector - base_vectors[list_idx][-1]
                    delta_vectors[list_idx].append(delta)
                    delta_bias[list_idx] += delta

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if base_vectors is None:
            raise RuntimeError("No activations were aggregated; ensure the sample is non-empty.")

        base_tensor = torch.stack(
            [torch.stack(layer_vectors, dim=0) for layer_vectors in base_vectors],
            dim=0,
        )

        if delta_vectors is None or delta_bias is None:
            return base_tensor, None, None

        delta_tensor = torch.stack(
            [torch.stack(layer_vectors, dim=0) for layer_vectors in delta_vectors],
            dim=0,
        )
        delta_bias_tensor = torch.stack(delta_bias, dim=0)
        return base_tensor, delta_tensor, delta_bias_tensor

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
    
    def scalar_multiple_score_torch(self, M, N):
        fnorm = lambda A: torch.linalg.norm(A, ord='fro')
        nN = fnorm(N)
        if nN == 0:
            return torch.tensor(0., dtype=M.dtype), fnorm(M)/max(fnorm(M), torch.tensor(1e-12)), torch.tensor(0.)
        alpha = torch.vdot(N.flatten().conj(), M.flatten()) / torch.vdot(N.flatten().conj(), N.flatten())
        rho = torch.abs(torch.vdot(M.flatten().conj(), N.flatten())) / (fnorm(M)*nN + 1e-12)
        eps = torch.sqrt(torch.clamp(1 - rho**2, min=0))
        return alpha, eps, rho


"""
Read thought_matrix_pinv.py and create a detailed plan for revision.
Here is the plan to revise thought_matrix_pinv:
- at solve_delta_I, we first compute Z = \Sum_i a_i a_i^T for all a_i in accumulated_a, and S = \Sum_i \delta_i a_i^T for all delta_i in accumulated_delta and a_i in accumulated_a.
- Then, after normalizing by count, we compute the pseudo-inverse of Z, Z^+.
- Finally, we compute delta_W = S Z^-1 * c1, delta_b remains the same.
"""
