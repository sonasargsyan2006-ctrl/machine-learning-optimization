import numpy as np

class Momentum:
    """Lecture form: v = beta*v + (1-beta)*g ; w = w - alpha*v."""
    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, None

    def step(self, w, g):
        if self.v is None:
            self.v = np.zeros_like(w)              # v_0 = 0
        self.v = self.beta * self.v + (1 - self.beta) * g
        return w - self.lr * self.v

if __name__ == "__main__":
    from s02_gd import loss, grad
    w = np.array([-4.0, 1.2]); opt = Momentum(lr=0.3, beta=0.9)
    for t in range(1, 101):
        w = opt.step(w, grad(w))
        if t in (1, 10, 50, 100):
            print(f"step {t:>3}: loss = {loss(w):.3e}")
