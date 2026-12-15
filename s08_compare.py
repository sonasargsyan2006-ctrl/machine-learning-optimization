import numpy as np
from s02_gd import loss, grad
from s05_momentum import Momentum
from s06_rmsprop import RMSProp
from s07_adam import Adam

class GD:
    def __init__(self, lr): self.lr = lr
    def step(self, w, g): return w - self.lr * g

def run(opt, steps=100, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    w = np.array([-4.0, 1.2]); losses = []
    for _ in range(steps):
        g = grad(w) + noise * rng.standard_normal(2)   # noise imitates SGD
        w = opt.step(w, g)
        losses.append(loss(w))
    return np.array(losses)

def make():
    return {"GD": GD(0.03), "Momentum": Momentum(0.3, 0.9),
            "RMSProp": RMSProp(0.05, 0.9), "Adam": Adam(0.3)}

if __name__ == "__main__":
    for noise in (0.0, 2.0):
        print(f"--- gradient noise std = {noise} ---")
        for name, opt in make().items():
            L = run(opt, 100, noise)
            print(f"{name:<9} loss@25={L[24]:.3e}  loss@100={L[-1]:.3e}  mean(last 20)={L[-20:].mean():.3e}")
