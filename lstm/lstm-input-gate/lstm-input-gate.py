import torch

def input_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
               W_i: torch.Tensor, b_i: torch.Tensor,
               W_c: torch.Tensor, b_c: torch.Tensor) -> dict:
    """
    Returns a dictionary with input_gate and candidate_state, each with the shape and dtype of h_prev.
    """
    target_dtype = h_prev.dtype
    target_shape = h_prev.shape
    target_device = h_prev.device

    # normalize to 2D to ensure consistent processing for both individual samples and batches.
    h_2d = h_prev.reshape(-1, h_prev.shape[-1]).to(dtype=target_dtype, device=target_device)
    x_2d = x_t.reshape(-1, x_t.shape[-1]).to(dtype=target_dtype, device=target_device)

    w_i = W_i.to(dtype=target_dtype, device=target_device)
    b_i_cast = b_i.to(dtype=target_dtype, device=target_device)
    w_c = W_c.to(dtype=target_dtype, device=target_device)
    b_c_cast = b_c.to(dtype=target_dtype, device=target_device)

    # use the concatenated tensor [h_prev, x_t] for both branches
    joined = torch.cat([h_2d, x_2d], dim=-1)

    i_t = torch.sigmoid(joined @ w_i.T + b_i_cast)
    c_tilde_t = torch.tanh(joined @ w_c.T + b_c_cast)

    return {
        "input_gate": i_t.reshape(target_shape).to(dtype=target_dtype),
        "candidate_state": c_tilde_t.reshape(target_shape).to(dtype=target_dtype),
    }