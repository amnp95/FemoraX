"""A slow, plain version of the method in numpy: the waves of one point source in flat layers.

Used to derive and to check the equations of the program (docs/method.md). SI units, z down, time factor exp(+i w t).
"""
import numpy as np
from scipy.special import jv


def bulk(vp, vs, rho, qp, qs, w, wref=2 * np.pi):
    """Complex wave speeds of a material whose Q does not depend on frequency (Kjartansson/Futterman form)."""
    att = np.log(1j * w / wref) / np.pi
    return vp * (1 + att / qp), vs * (1 + att / qs)


def inv2(m):
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    return np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / (a * d - b * c)[..., None, None]


class Layer:
    """Up- and down-going P, SV and SH waves of one material for every wavenumber k."""

    def __init__(self, mat, w, k):
        vp, vs, rho, qp, qs = mat
        a, b = bulk(vp, vs, rho, qp, qs, w)
        self.k, self.mu, self.lam2mu = k, rho * b**2, rho * a**2
        self.lam = self.lam2mu - 2 * self.mu
        self.g, self.n, self.kb2 = np.sqrt(k**2 - (w / a)**2 + 0j), np.sqrt(k**2 - (w / b)**2 + 0j), (w / b)**2
        self.chi = k**2 + self.n**2
        k, g, n, chi, mu, o = k + 0j, self.g, self.n, self.chi, self.mu, np.ones_like(k) + 0j
        M = lambda *r: np.stack([np.stack(q, -1) for q in r], -2)
        self.uD, self.uU = M([1j * k, n], [-g, 1j * k]), M([1j * k, n], [g, -1j * k])               # displacement (radial, down)
        self.tD, self.tU = mu * M([-2j * k * g, -chi], [chi, -2j * k * n]), mu * M([2j * k * g, chi], [chi, -2j * k * n])  # traction

    def split(self, u, t):
        """Down- and up-going amplitudes of a displacement and a traction (matrices 2 x n)."""
        k, g, n, chi, mu, kb2 = self.k, self.g, self.n, self.chi, self.mu, self.kb2
        e = lambda x: x[..., None]
        uk, uz, tk, tz = u[..., 0, :], u[..., 1, :], t[..., 0, :] / mu, t[..., 1, :] / mu
        s = np.stack([-(2j * e(k) * uk + tz) / kb2, (1j * e(k) * tz - e(chi) * uk) / (e(n) * kb2)], -2)
        d = np.stack([-(e(chi) * uz + 1j * e(k) * tk) / (e(g) * kb2), -(tk - 2j * e(k) * uz) / kb2], -2)
        return (s - d) / 2, (s + d) / 2


def kernels(layers, w, k, zs, zr):
    """Displacement at depth zr per unit of the five source terms at depth zs, for every k:
    A (radial), B (down): columns Mkk, Mzz, Mkz; C (across): Mtz, Mkt. The free surface is z = 0."""
    top = np.concatenate([[0.0], np.cumsum([h[0] for h in layers[:-1]])])
    depth = sorted(set(top) | {zs, zr}); nb = len(depth)
    mats = [Layer(layers[max(i for i, t in enumerate(top) if t <= z)][1:], w, k) for z in depth]     # material below boundary b
    real = [z in set(top) for z in depth]; I = np.broadcast_to(np.eye(2) + 0j, k.shape + (2, 2)); Z = I * 0
    lam = [np.stack([np.stack([np.exp(-m.g * h), 0 * k], -1), np.stack([0 * k, np.exp(-m.n * h)], -1)], -2) for m, h in zip(mats, np.diff(depth))]
    lsh = [np.exp(-m.n * h) for m, h in zip(mats, np.diff(depth))]
    Ru, Tu, ru, tu = [None] * nb, [I] * nb, [None] * nb, [1 + 0 * k] * nb
    Ru[0], ru[0] = -inv2(mats[0].tD) @ mats[0].tU, 1 + 0j * k
    for b in range(1, nb):
        R, r = lam[b - 1] @ Ru[b - 1] @ lam[b - 1], lsh[b - 1]**2 * ru[b - 1]
        if real[b]:
            a, m = mats[b - 1], mats[b]
            D, U = m.split(a.uD @ R + a.uU, a.tD @ R + a.tU); Tu[b] = inv2(U); R = D @ Tu[b]
            q = a.mu * a.n / (m.mu * m.n); u, t = 1 + r, q * (1 - r); tu[b] = 2 / (u + t); r = (u - t) / (u + t)
        Ru[b], ru[b] = R, r
    Rd, Td, rd, td = [None] * nb, [I] * nb, [None] * nb, [1 + 0 * k] * nb
    Rd[-1], rd[-1] = Z, 0j * k
    for b in range(nb - 1, 0, -1):
        R, r = Rd[b], rd[b]
        if real[b]:
            a, m = mats[b - 1], mats[b]
            D, U = a.split(m.uD + m.uU @ R, m.tD + m.tU @ R); Td[b] = inv2(D); R = U @ Td[b]
            q = m.mu * m.n / (a.mu * a.n); u, t = 1 + r, q * (1 - r); td[b] = 2 / (u + t); r = (u - t) / (u + t)
        Rd[b - 1], rd[b - 1] = lam[b - 1] @ R @ lam[b - 1], lsh[b - 1]**2 * r
    bs, br = depth.index(zs), depth.index(zr); m = mats[bs]; o, z = 1 + 0j * k, 0j * k
    M = lambda *r: np.stack([np.stack(q, -1) for q in r], -2)
    sd, su = m.split(M([z, z, o / m.mu], [z, o / m.lam2mu, z]), M([1j * k, -1j * k * m.lam / m.lam2mu, z], [z, z, z]))
    hu, ht = np.stack([o / m.mu, z], -1), np.stack([z, 1j * k], -1) / (m.mu * m.n)[..., None]
    hd, hu = (hu - ht) / 2, (hu + ht) / 2
    if zr <= zs:
        U = inv2(I - Rd[bs] @ Ru[bs]) @ (Rd[bs] @ sd - su); v = (rd[bs][..., None] * hd - hu) / (1 - rd[bs] * ru[bs])[..., None]
        for b in range(bs, br, -1): U, v = lam[b - 1] @ Tu[b] @ U, (lsh[b - 1] * tu[b])[..., None] * v
        m = mats[br]; u = (m.uD @ Ru[br] + m.uU) @ U; c = (1 + ru[br])[..., None] * v
    else:
        D = inv2(I - Ru[bs] @ Rd[bs]) @ (sd - Ru[bs] @ su); v = (hd - ru[bs][..., None] * hu) / (1 - rd[bs] * ru[bs])[..., None]
        for b in range(bs + 1, br + 1): D, v = Td[b] @ lam[b - 1] @ D, (lsh[b - 1] * td[b])[..., None] * v
        m = mats[br]; u = (m.uD + m.uU @ Rd[br]) @ D; c = (1 + rd[br])[..., None] * v
    return u[..., 0, :], u[..., 1, :], c


def distance_functions(A, B, C, k, dk, r):
    """The ten functions of distance: z0a z0b z1 z2 (down), r0a r0b r1 r2 (away), t1 t2 (across), summed over k."""
    J = [jv(m, k * r) * k * dk / (2 * np.pi) for m in range(4)]
    S = lambda x: x.sum()
    return np.array([S(B[:, 0] * J[0]), S(B[:, 1] * J[0]), S(1j * B[:, 2] * J[1]), -S(B[:, 0] * J[2]),
                     S(1j * A[:, 0] * J[1]), S(1j * A[:, 1] * J[1]), .5 * S(A[:, 2] * (J[0] - J[2]) + C[:, 0] * (J[0] + J[2])), .5j * S(A[:, 0] * (J[1] - J[3]) + C[:, 1] * (J[1] + J[3])),
                     .5 * S(A[:, 2] * (J[0] + J[2]) + C[:, 0] * (J[0] - J[2])), .5j * S(A[:, 0] * (J[1] + J[3]) + C[:, 1] * (J[1] - J[3]))])


def combine(g, M, theta):
    """Displacement north, east, down from the ten functions, the moment tensor (north, east, down) and the direction to the receiver."""
    c, s, c2, s2 = np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta)
    S0, D = (M[0, 0] + M[1, 1]) / 2, (M[0, 0] - M[1, 1]) / 2; S1, T1 = M[0, 2] * c + M[1, 2] * s, -M[0, 2] * s + M[1, 2] * c; S2, T2 = D * c2 + M[0, 1] * s2, -D * s2 + M[0, 1] * c2
    uz = S0 * g[0] + M[2, 2] * g[1] + S1 * g[2] + S2 * g[3]; ur = S0 * g[4] + M[2, 2] * g[5] + S1 * g[6] + S2 * g[7]; ut = T1 * g[8] + T2 * g[9]
    return np.array([ur * c - ut * s, ur * s + ut * c, uz])


def moment_tensor(strike, dip, rake):
    """Unit double couple, axes north, east, down (Aki and Richards 2002, box 4.4), angles in degrees."""
    s, d, r = np.radians([strike, dip, rake])
    xx = -(np.sin(d) * np.cos(r) * np.sin(2 * s) + np.sin(2 * d) * np.sin(r) * np.sin(s)**2)
    xy = np.sin(d) * np.cos(r) * np.cos(2 * s) + .5 * np.sin(2 * d) * np.sin(r) * np.sin(2 * s)
    xz = -(np.cos(d) * np.cos(r) * np.cos(s) + np.cos(2 * d) * np.sin(r) * np.sin(s))
    yy = np.sin(d) * np.cos(r) * np.sin(2 * s) - np.sin(2 * d) * np.sin(r) * np.cos(s)**2
    yz = -(np.cos(d) * np.cos(r) * np.sin(s) - np.cos(2 * d) * np.sin(r) * np.cos(s))
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, np.sin(2 * d) * np.sin(r)]])


def full_space(M, x, vp, vs, rho, w):
    """Exact displacement of a point moment tensor in an endless material, one frequency (from the Green function's second derivatives)."""
    x = np.asarray(x, float); r = np.linalg.norm(x); n = x / r; d = np.eye(3); ka, kb = w / vp, w / vs
    # G_ij = 1/(4 pi rho w^2) [ d_ij kb^2 h(kb) + d_i d_j (h(kb) - h(ka)) ], h(q) = exp(-i q r)/r; u_i = -M_jk ... = M_jk dG_ij/d(source k) = -M_jk G_ij,k
    def f(q):  # radial derivatives h', h'', h'''
        e = np.exp(-1j * q * r); a = 1j * q
        return -e * (a / r + 1 / r**2), e * (a**2 / r + 2 * a / r**2 + 2 / r**3), -e * (a**3 / r + 3 * a**2 / r**2 + 6 * a / r**3 + 6 / r**4)
    b1, b2, b3 = f(kb); a1, a2, a3 = f(ka); h1, h2, h3 = b1 - a1, b2 - a2, b3 - a3
    P = h2 / r - h1 / r**2; Q = h3 - 3 * P
    G = np.einsum("ij,k->ijk", d, n) * (kb**2 * b1 + P) + (np.einsum("ik,j->ijk", d, n) + np.einsum("jk,i->ijk", d, n)) * P + np.einsum("i,j,k->ijk", n, n, n) * Q
    return -np.einsum("ijk,jk->i", G, M) / (4 * np.pi * rho * w**2)
