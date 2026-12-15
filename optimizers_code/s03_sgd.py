import numpy as np

# synthetic linear regression: y = 3x + 2 + noise
rng = np.random.default_rng(0)
N = 2000
X = rng.uniform(-1, 1, N)
y = 3.0 * X + 2.0 + 0.3 * rng.standard_normal(N)

def grad_mse(w, b, xb, yb):
    err = (w * xb + b) - yb
    return 2 * np.mean(err * xb), 2 * np.mean(err)      # dL/dw, dL/db

def train(batch_size, lr, epochs, seed=0):
    rng = np.random.default_rng(seed)
    w = b = 0.0
    history, updates = [], 0
    for _ in range(epochs):
        idx = rng.permutation(N)                        # shuffle every epoch
        for s in range(0, N, batch_size):
            j = idx[s:s + batch_size]
            gw, gb = grad_mse(w, b, X[j], y[j])
            w -= lr * gw
            b -= lr * gb
            updates += 1
        history.append(np.mean((w * X + b - y) ** 2))
    return w, b, history, updates

if __name__ == "__main__":
    configs = [("Batch GD (B=N)", N, 0.1),
               ("Mini-batch (B=32)", 32, 0.05),
               ("SGD (B=1)", 1, 0.01)]
    for name, B, lr in configs:
        w, b, h, u = train(B, lr, epochs=5)
        print(f"{name:<18} w={w:.3f} b={b:.3f} loss={h[-1]:.4f} updates={u}")
