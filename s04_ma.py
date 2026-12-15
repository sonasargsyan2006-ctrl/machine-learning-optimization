import numpy as np

def sma(x, k):
    """Simple moving average over the last k values (needs a window)."""
    return np.array([np.mean(x[max(0, t - k + 1):t + 1]) for t in range(len(x))])

def cma(x):
    """Cumulative moving average, recursive form S_t = S_{t-1} + (x_t - S_{t-1})/t."""
    s, out = 0.0, []
    for t, xt in enumerate(x, start=1):
        s = s + (xt - s) / t
        out.append(s)
    return np.array(out)

def ema(x, beta, bias_correction=False):
    """Exponential moving average S_t = beta*S_{t-1} + (1-beta)*x_t, S_0 = 0."""
    s, out = 0.0, []
    for t, xt in enumerate(x, start=1):
        s = beta * s + (1 - beta) * xt
        out.append(s / (1 - beta ** t) if bias_correction else s)
    return np.array(out)

if __name__ == "__main__":
    x = np.full(10, 5.0)                       # constant signal: the true mean is 5
    print("EMA  beta=0.9 :", np.round(ema(x, 0.9)[:5], 3))
    print("EMA  corrected:", np.round(ema(x, 0.9, True)[:5], 3))
    print("EMA  beta=0.99:", np.round(ema(x, 0.99)[:5], 3))
    print("EMA  corrected:", np.round(ema(x, 0.99, True)[:5], 3))
    # check: the expanded formula gives the same result as the recursion
    rng = np.random.default_rng(1); z = rng.standard_normal(20); beta = 0.9; t = len(z)
    direct = (1 - beta) * sum(beta ** k * z[t - 1 - k] for k in range(t))
    print("recursive == expanded:", np.isclose(ema(z, beta)[-1], direct))
