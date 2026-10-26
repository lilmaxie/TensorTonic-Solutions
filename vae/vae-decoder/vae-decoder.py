import numpy as np

def vae_decoder(z: np.ndarray, W_dec: np.ndarray, b_dec: np.ndarray) -> np.ndarray:
    """
    Returns the float64 reconstruction with shape (B, D).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    w = np.asarray(W_dec, dtype=np.float64)
    b = np.asarray(b_dec, dtype=np.float64)

    # linear projection: (B, L) @ (L, D) + (D,) -> (B, D)
    linear_proj = z_arr @ w + b

    # element-wise Sigmoid activation: 1 / (1 + exp(-a))
    reconstruction = 1.0 / (1.0 + np.exp(-linear_proj))

    return reconstruction