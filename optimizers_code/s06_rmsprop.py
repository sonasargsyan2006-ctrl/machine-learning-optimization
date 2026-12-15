import numpy as np

class RMSProp:
    """s = beta*s + (1-beta)*g^2 ; w = w - alpha*g/(sqrt(s)+eps)."""
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr, self.beta, self.eps, self.s = lr, beta, eps, None

    def step(self, w, g):
        if self.s is None:
            self.s = np.zeros_like(w)
        self.s = self.beta * self.s + (1 - self.beta) * g ** 2
        return w - self.lr * g / (np.sqrt(self.s) + self.eps)

if __name__ == "__main__":
    from s02_gd import loss, grad
    w = np.array([-4.0, 1.2]); opt = RMSProp(lr=0.05, beta=0.9)
    for t in range(1, 101):
        w = opt.step(w, grad(w))
        if t in (1, 10, 50, 100):
            print(f"step {t:>3}: loss = {loss(w):.3e}")
    # effective step size per coordinate, first step: both ~ lr / sqrt(1-beta)
    g = grad(np.array([-4.0, 1.2])); s = 0.1 * g ** 2
    print("first-step |update|:", np.round(0.05 * np.abs(g) / (np.sqrt(s) + 1e-8), 4))
