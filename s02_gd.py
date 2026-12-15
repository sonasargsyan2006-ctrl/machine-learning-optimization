import numpy as np

def loss(w):
    # narrow valley: curvature 1 along w[0], 25 along w[1]
    return 0.5 * (w[0] ** 2 + 25.0 * w[1] ** 2)

def grad(w):
    return np.array([w[0], 25.0 * w[1]])

def gradient_descent(w0, lr, steps):
    w = np.array(w0, dtype=float)
    path = [w.copy()]
    for _ in range(steps):
        w = w - lr * grad(w)          # w = w - alpha * grad L(w)
        path.append(w.copy())
    return np.array(path)

if __name__ == "__main__":
    for lr in (0.005, 0.03, 0.079, 0.081):
        p = gradient_descent([-4.0, 1.2], lr, 100)
        print(f"alpha={lr:<6} loss after 100 steps = {loss(p[-1]):.3e}")
