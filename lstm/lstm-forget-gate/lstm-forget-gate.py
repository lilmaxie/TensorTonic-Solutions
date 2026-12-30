import torch

def forget_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
                W_f: torch.Tensor, b_f: torch.Tensor) -> torch.Tensor:
    """
    Returns the forget-gate values with the shape and dtype of h_prev.
    """
    target_dtype = h_prev.dtype
    target_shape = h_prev.shape

    # convert to 2D format (B, H) and (B, D) to ensure uniform processing for both individual samples and batches
    h_2d = h_prev.reshape(-1, h_prev.shape[-1]).to(dtype=target_dtype)
    x_2d = x_t.reshape(-1, x_t.shape[-1]).to(dtype=target_dtype)
    w_f = W_f.to(dtype=target_dtype, device=h_prev.device)
    b_f_cast = b_f.to(dtype=target_dtype, device=h_prev.device)

    # concatenate [h_prev, x_t] along the last dimension, then project using W_f.T + b_f
    joined = torch.cat([h_2d, x_2d], dim=-1)
    logits = joined @ w_f.T + b_f_cast
    out = torch.sigmoid(logits)

    return out.reshape(target_shape).to(dtype=target_dtype)