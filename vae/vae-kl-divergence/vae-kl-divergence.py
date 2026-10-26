import numpy as np

def kl_divergence(mu: np.ndarray, log_var: np.ndarray) -> float:
    """
    Returns the batch-mean KL divergence as a Python float.
    """
    m = np.asarray(mu, dtype=np.float64)
    lv = np.asarray(log_var, dtype=np.float64)

    var = np.exp(lv)
    kl_elementwise = 1.0 + lv - (m**2) - var
    kl_per_sample = -0.5 * np.sum(kl_elementwise, axis=-1)
    batch_mean_kl = np.mean(kl_per_sample)

    return float(batch_mean_kl)