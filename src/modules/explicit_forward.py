from typing import Dict, Iterable, Optional

import torch

from src.utils.hook_utils import (
    create_ffn_input_hook,
    extract_gated_mlp_biases,
    extract_gated_mlp_weights,
)


class ExplicitForwardPass:
    """
    Run an instrumentation-heavy forward pass that captures FFN weights, biases, and inputs.

    This mirrors the previous ``ExplicitForwardPass`` wrapper but now lives in its own module.
    """

    def __init__(self, model, device=None) -> None:
        """
        Args:
            model: Transformer causal LM with a ``model.layers`` attribute.
            device: Optional device override for running the forward pass.
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        self.ffn_inputs: Dict[str, torch.Tensor] = {}

        # Cache FFN weights/biases up front so downstream callers can reuse them.
        self.ffn_weights = extract_gated_mlp_weights(model, verbose=False)
        self.ffn_biases = extract_gated_mlp_biases(model, verbose=False)

        self.hooks = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Install forward hooks on every transformer block MLP."""
        layers: Iterable = (
            self.model.model.layers if hasattr(self.model, "model") else self.model.layers
        )
        for idx, layer in enumerate(layers):
            hook = layer.mlp.register_forward_hook(
                create_ffn_input_hook(idx, self.ffn_inputs)
            )
            self.hooks.append(hook)

    def forward(self, input_ids, attention_mask=None, **kwargs) -> Dict[str, object]:
        """
        Execute a no-grad forward pass and collect FFN instrumentation.

        Returns a dictionary containing the original model output, captured activations,
        weights, biases, and next-token predictions.
        """
        self.ffn_inputs.clear()
        with torch.no_grad():
            model_output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )

        next_token_logits = model_output.logits[:, -1, :]
        next_token_ids = torch.argmax(next_token_logits, dim=-1)

        return {
            "model_output": model_output,
            "ffn_inputs": self.ffn_inputs,
            "ffn_weights": self.ffn_weights,
            "ffn_biases": self.ffn_biases,
            "next_token_logits": next_token_logits,
            "next_token_ids": next_token_ids,
        }

    def get_layer_ffn_input(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Return the stored FFN input for ``layer_idx`` if available."""
        return self.ffn_inputs.get(f"layer_{layer_idx}")

    def get_layer_ffn_weights(self, layer_idx: int) -> Optional[Dict[str, torch.Tensor]]:
        """Expose cached FFN weights for ``layer_idx``."""
        if 0 <= layer_idx < len(self.ffn_weights):
            return self.ffn_weights[layer_idx]
        return None

    def get_layer_ffn_biases(
        self, layer_idx: int
    ) -> Optional[Dict[str, Optional[torch.Tensor]]]:
        """Expose cached FFN biases for ``layer_idx``."""
        if 0 <= layer_idx < len(self.ffn_biases):
            return self.ffn_biases[layer_idx]
        return None

    def get_num_layers(self) -> int:
        """Return the number of transformer layers discovered on initialization."""
        return len(self.ffn_weights)

    def remove_hooks(self) -> None:
        """Remove all active forward hooks to avoid leaks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __del__(self) -> None:
        """Ensure hooks are removed when the wrapper is destroyed."""
        self.remove_hooks()

