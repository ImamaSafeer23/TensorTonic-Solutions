import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) ->tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """

    # Step 0: Convert Python lists into NumPy arrays.
    param = np.array(param, dtype=float)
    grad = np.array(grad, dtype=float)
    m = np.array(m, dtype=float)
    v = np.array(v, dtype=float)
    
    # Step 1: Calculate the first moment (momentum).
    m = beta1*m + (1-beta1)*grad

    # Step 2: Calculate the second moment.
    v = beta2*v + (1-beta2)*grad**2

    # Step 3: Calculate bias-corrected first moment.
    m_hat = m/(1-beta1**t)

    # Step 4: Calculate bias-corrected second moment.
    v_hat = v/(1-beta2**t)

    # Step 5: Update model parameters.
    param = param - lr * (m_hat/(v_hat**0.5 + eps))

    # Return updated parameters and uncorrected moments.
    return param, m, v
