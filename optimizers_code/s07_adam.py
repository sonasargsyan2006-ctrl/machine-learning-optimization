import numpy as np

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, w, g):
        if self.m is None:
            self.m, self.v = np.zeros_like(w), np.zeros_like(w)   # m_0 = v_0 = 0
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g              # first moment
        self.v = self.b2 * self.v + (1 - self.b2) * g ** 2         # second moment
        m_hat = self.m / (1 - self.b1 ** self.t)                   # bias correction
        v_hat = self.v / (1 - self.b2 ** self.t)
        return w - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

if __name__ == "__main__":
    from s02_gd import loss, grad
    w = np.array([-4.0, 1.2]); opt = Adam(lr=0.3)
    for t in range(1, 101):
        w = opt.step(w, grad(w))
        if t in (1, 10, 50, 100):
            print(f"step {t:>3}: loss = {loss(w):.3e}")
    # first step of Adam: m_hat = g, v_hat = g^2  ->  update ~ lr * sign(g)
    g = grad(np.array([-4.0, 1.2])); o = Adam(lr=0.3)
    w1 = o.step(np.array([-4.0, 1.2]), g)
    print("first Adam step moved w by:", np.round(w1 - np.array([-4.0, 1.2]), 4))
