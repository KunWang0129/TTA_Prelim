import torch


def extract_gated_mlp_weights(model, verbose=False):
    """
    Extract GatedMLP (FFN) weights from FLA TransformerForCausalLM model.

    Args:
        model: A TransformerForCausalLM model with model.layers structure
        verbose: If True, print debug information about weight shapes

    Returns:
        List of dictionaries containing 'gate_proj', 'up_proj', and 'down_proj'
        weights for each layer
    """
    ffn_weights = []

    # Access the model's layers (model.model.layers for TransformerForCausalLM)
    layers = model.model.layers if hasattr(model, 'model') else model.layers

    for idx, layer in enumerate(layers):
        # Extract GatedMLP weights
        gate_proj_weight = layer.mlp.gate_proj.weight
        up_proj_weight = layer.mlp.up_proj.weight
        down_proj_weight = layer.mlp.down_proj.weight

        ffn_weights.append({
            'gate_proj': gate_proj_weight,
            'up_proj': up_proj_weight,
            'down_proj': down_proj_weight
        })

        if verbose:
            print(f"Layer {idx}:")
            print(f"  gate_proj weight shape: {gate_proj_weight.shape}")  # [intermediate_size, hidden_size]
            print(f"  up_proj weight shape: {up_proj_weight.shape}")      # [intermediate_size, hidden_size]
            print(f"  down_proj weight shape: {down_proj_weight.shape}")  # [hidden_size, intermediate_size]

    return ffn_weights


def extract_gated_mlp_biases(model, verbose=False):
    """
    Extract GatedMLP (FFN) biases from FLA TransformerForCausalLM model.

    Args:
        model: A TransformerForCausalLM model with model.layers structure
        verbose: If True, print debug information

    Returns:
        List of dictionaries containing 'gate_proj', 'up_proj', and 'down_proj'
        biases for each layer (None if bias=False)
    """
    ffn_biases = []

    # Access the model's layers
    layers = model.model.layers if hasattr(model, 'model') else model.layers

    for idx, layer in enumerate(layers):
        # Extract GatedMLP biases (or None if not present)
        gate_proj_bias = layer.mlp.gate_proj.bias if hasattr(layer.mlp.gate_proj, 'bias') and layer.mlp.gate_proj.bias is not None else None
        up_proj_bias = layer.mlp.up_proj.bias if hasattr(layer.mlp.up_proj, 'bias') and layer.mlp.up_proj.bias is not None else None
        down_proj_bias = layer.mlp.down_proj.bias if hasattr(layer.mlp.down_proj, 'bias') and layer.mlp.down_proj.bias is not None else None

        ffn_biases.append({
            'gate_proj': gate_proj_bias,
            'up_proj': up_proj_bias,
            'down_proj': down_proj_bias
        })

        if verbose:
            print(f"Layer {idx}:")
            print(f"  gate_proj bias: {gate_proj_bias}")
            print(f"  up_proj bias: {up_proj_bias}")
            print(f"  down_proj bias: {down_proj_bias}")

    return ffn_biases


def create_ffn_input_hook(layer_idx, storage_dict):
    """
    Create a forward hook to capture the input to the FFN layer.

    The hook captures the input to the MLP after the mlp_norm layer.

    Args:
        layer_idx: Index of the layer
        storage_dict: Dictionary to store captured activations

    Returns:
        Hook function
    """
    def hook_fn(module, input, output):
        # Store the input to the MLP (which is the output of mlp_norm)
        storage_dict[f'layer_{layer_idx}'] = input[0].detach().clone()

    return hook_fn


def compute_delta_w(W, ACQ, AQ):
    """
    Compute DeltaW = (W(ACQ - AQ) ⊙ AQ^T) / ||AQ||^2

    Args:
        W: Weight matrix of shape (m, d)
        ACQ: Vector of shape (d,)
        AQ: Vector of shape (d,)

    Returns:
        DeltaW: Matrix of shape (m, d)
    """
    # Compute W @ (ACQ - AQ) -> shape (m,)
    w_diff = W @ (ACQ - AQ)

    # Compute ||AQ||^2
    aq_norm_sq = torch.sum(AQ ** 2)

    # Compute outer product: (m,) ⊗ (d,) -> (m, d)
    delta_w = torch.outer(w_diff, AQ) / aq_norm_sq

    return delta_w
