"""Makes bessel_table.hpp: Chebyshev fits of J0 and J1 (mpmath, 40 digits), used by bessel.hpp."""
import os, numpy as np, mpmath as mp
mp.mp.dps = 40
def cheb(f, n):
    """Coefficients in powers of t of the Chebyshev interpolant of f on -1 <= t <= 1, summed as a Chebyshev series."""
    x = [mp.cos(mp.pi * (j + mp.mpf(1) / 2) / n) for j in range(n)]; y = [f(v) for v in x]
    return [(mp.mpf(1 if k == 0 else 2) / n) * mp.fsum(y[j] * mp.cos(mp.pi * k * (j + mp.mpf(1) / 2) / n) for j in range(n)) for k in range(n)]
X = mp.mpf(8)
near = lambda m: cheb(lambda t: mp.besselj(m, mp.sqrt((t + 1) / 2) * X) / (1 if m == 0 else (mp.sqrt((t + 1) / 2) * X)), 18)   # J0(x), J1(x)/x as functions of x^2, 0 <= x <= 8
def far(m, part):  # J = sqrt(2/(pi x)) (P cos q - Q sin q), q = x - (2 m + 1) pi / 4
    def f(t):
        s = (t + 1) / 2; s = max(s, mp.mpf(10)**-12); x = X / mp.sqrt(s); q = x - (2 * m + 1) * mp.pi / 4; j, y = mp.besselj(m, x), mp.bessely(m, x); a = mp.sqrt(mp.pi * x / 2)
        return a * (j * mp.cos(q) + y * mp.sin(q)) if part == 0 else a * (y * mp.cos(q) - j * mp.sin(q)) * x   # P, x Q as functions of (8/x)^2
    return cheb(f, 15)
out = ["// Made by make_bessel.py. Chebyshev series of J0 and J1.", "#pragma once", "namespace fwaves::bessel_table {"]
for name, c in (("kNear0", near(0)), ("kNear1", near(1)), ("kP0", far(0, 0)), ("kQ0", far(0, 1)), ("kP1", far(1, 0)), ("kQ1", far(1, 1))):
    out.append(f"#define FW_{name.upper()} " + ", ".join(mp.nstr(v, 20) for v in c)); out.append(f"inline constexpr int {name}Size = {len(c)};")
out.append("}  // namespace fwaves::bessel_table")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bessel_table.hpp"), "w").write("\n".join(out) + "\n")
