"""Pure functions for the map h_{t+1} = tanh(W h_t + b) in two dimensions."""
import numpy as np

B = np.zeros(2)


def F(h: np.ndarray, W: np.ndarray, b: np.ndarray = B) -> np.ndarray:
    """One step of the map, tanh taken componentwise."""
    return np.tanh(W @ h + b)


def jacobian(h: np.ndarray, W: np.ndarray, b: np.ndarray = B) -> np.ndarray:
    """J(h) = diag(1 - F_i(h)^2) W."""
    return (1.0 - F(h, W, b) ** 2)[:, None] * W


def iterate(h0: np.ndarray, W: np.ndarray, T: int, b: np.ndarray = B) -> np.ndarray:
    """States h_0 ... h_T as an array of shape (T + 1, 2)."""
    states = np.empty((T + 1, 2))
    states[0] = h0
    for t in range(T):
        states[t + 1] = F(states[t], W, b)
    return states


def jacobian_products(states: np.ndarray, W: np.ndarray, n: int, b: np.ndarray = B) -> list:
    """P_t = J(h_{t-1}) ... J(h_0) for t = 1 ... n."""
    P = np.eye(2)
    out = []
    for t in range(n):
        P = jacobian(states[t], W, b) @ P
        out.append(P.copy())
    return out
