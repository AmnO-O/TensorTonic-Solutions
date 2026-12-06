import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here

    n_samples, n_features = X.shape
    W = np.zeros(n_features, dtype = float)
    b = 0.0

    for _ in range(steps):
        z = X @ W + b
        y_pred = _sigmoid(z)

        dz = y_pred - y
        dW = (X.T @ dz) / n_samples
        db = float(np.mean(dz))

        W = W - lr * dW
        b = b - lr * db
        
    return W, b

        