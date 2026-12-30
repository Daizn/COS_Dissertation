import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, poisson

S0, r, sigma, m, delta = 100, 0.05, 0.2, -0.1, 0.15
K, T, L = 100, 0.1, 10


def drift(lam):
    return r - sigma**2 / 2 - lam * (np.exp(m + delta**2 / 2) - 1)


# exact price: Merton's series
def merton_put(lam):
    n = np.arange(50)
    mu, s = drift(lam) * T + n * m, np.sqrt(sigma**2 * T + n * delta**2)
    z = (np.log(K / S0) - mu) / s
    put = K * norm.cdf(z) - S0 * np.exp(mu + s**2 / 2) * norm.cdf(z - s)
    return np.exp(-r * T) * np.sum(poisson.pmf(n, lam * T) * put)


def cos_put(N, lam):
    c1 = (drift(lam) + lam * m) * T
    c2 = (sigma**2 + lam * (m**2 + delta**2)) * T
    c4 = lam * T * (m**4 + 6 * m**2 * delta**2 + 3 * delta**4)
    w = L * np.sqrt(c2 + np.sqrt(c4))
    a, b = c1 - w, c1 + w
    u = np.arange(N) * np.pi / (b - a)
    jump = np.exp(1j * u * m - delta**2 * u**2 / 2) - 1
    phi = np.exp((1j * u * drift(lam) - sigma**2 * u**2 / 2 + lam * jump) * T)
    d = np.clip(np.log(K / S0), a, b)
    psi = (d - a) * np.sinc(u * (d - a) / np.pi)
    chi = (np.exp(d) * (np.cos(u * (d - a)) + u * np.sin(u * (d - a))) - np.exp(a)) / (1 + u**2)
    V = 2 / (b - a) * (K * psi - S0 * chi)
    terms = np.real(phi * np.exp(-1j * u * a)) * V
    terms[0] /= 2
    return np.exp(-r * T) * terms.sum()


N = range(4, 161, 2)
plt.figure(figsize=(2.9, 0.85))
for lam, style, name in ((0.1, "r-", r"$\lambda=0.1$"), (1, "b--", r"$\lambda=1$"), (0, "g:", "no jumps")):
    error = [abs(cos_put(n, lam) - merton_put(lam)) for n in N]
    plt.semilogy(N, error, style)
    print(f"{name}: error at N=160 is {error[-1]:.1e}")
plt.axhline(1e-12, color="gray", linewidth=0.8)
plt.ylim(1e-16, 1e3)
plt.yticks([1e-15, 1e-10, 1e-5, 1])
plt.xticks([0, 50, 100, 150])
plt.xlabel("number of terms $N$", fontsize=10)
plt.ylabel("price error\n($|v_N-v|$)", fontsize=10, y=0.4)
plt.tick_params(labelsize=10)
plt.savefig(__file__.replace(".py", ".pdf"), bbox_inches="tight")
