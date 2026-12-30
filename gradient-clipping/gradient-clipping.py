import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g = np.asarray(g, dtype=np.float64)
    m = float(max_norm)

    global_norm = float(np.linalg.norm(g))

    if global_norm > m and global_norm > 0.0:
        scale = m / global_norm
        return g*scale

    return g.copy()