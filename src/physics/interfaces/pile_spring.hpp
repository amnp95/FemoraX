#pragma once

// The spring of the pile-soil interface (docs/design.md, "Embedded piles", steps 0 and 7): between the
// 6 DOFs of each pile node and its shadow (the soil's mean motion there) the pile's stiffness table
// K_b = L L^T (the Cholesky factor of the missing soil's stiffness, cut to a band of `band` nodes along
// the pile: chosen per pile by the setup, about one soil brick long, kPileBand to kPileMaxBand), in series with a slider at each node and lateral direction (slider_chain.hpp).
//   forces on the pile nodes:  lambda = K_b (gap - E g),      gap = pile node - shadow (6 values a node),
//   g: the sliders' stretches (2 a node, along the pile's two lateral axes e1, e2; E puts them on the
//   nodes' translations), each the chain's stretch under its own force lambda_lat = E^T lambda.
// The unknowns are the stretches alone: Newton on F(g) = g - chain(E^T K_b gap - S g) with
// S = E^T K_b E (banded), (I + C S) dg = -F, C the moving parts' compliances. No slider: lambda = K_b gap.
//
// Not a port: FemoraX's own (OpenSees has no counterpart). Sizes are compile-time buckets, as the fiber
// sections': NN pile nodes at most, n of them used.
//
// State (NSTATE doubles per buffer; zeros are the unloaded pile): per slider its chain's parts, then one
// flag (0, or -1 when the Newton iteration did not converge: checked like the force beam's).

#include "physics/common/strided.hpp"
#include "physics/interfaces/slider_chain.hpp"
#include "physics/macros.hpp"

namespace femorax {

inline constexpr int kPileBand = 2;     // the fewest nodes on each side a node's spring is linked to
inline constexpr int kPileMaxBand = 8;  // the most (the run-time band is a pile's own, up to this)

inline constexpr int kPileSliderSoils = 4;  // soils a pile's sliders can follow

template <int NN>
struct PileSpring {
  using Chain = SliderChain<kPileSliderParts>;
  static constexpr int MAX_NODES = NN;
  static constexpr int NDOF = 6 * NN;
  static constexpr int LW = 6 * (kPileMaxBand + 1);  // entries of a row of L (storage)
  static constexpr int NS = 2 * NN;                // sliders
  static constexpr int NSOILS = kPileSliderSoils;  // soils the sliders can follow
  static constexpr int SB = 2 * kPileMaxBand + 1;  // half band of S in sliders (storage)
  static constexpr int AB = SB + 1;                // half band of I + C S (C couples a node's two sliders; storage)
  static constexpr int NSTATE = NS * Chain::NSTATE + 1;
  static constexpr int FLAG = NS * Chain::NSTATE;

  struct Params {
    int n;                    // pile nodes used
    int band;                 // nodes on each side a node is linked to (kPileBand to kPileMaxBand)
    int sliders;              // 0: the elastic spring only
    // The soils whose material stage switches the sliders on (the model's material indices, -1 unused):
    // the sliders act while any of them is in its plastic stage (1), as the soil around the pile does.
    int slider_material[kPileSliderSoils];
    int slider_stage[kPileSliderSoils];
    double e[3][3];           // the pile's frame: e[0] its axis, e[1], e[2] the lateral axes
    double L[NDOF * LW];      // row i: columns first_column(i) .. i
    double S[NS * (2 * SB + 1)];  // row q: columns q - SB .. q + SB (setup() fills it)
    // slider 2 a + d: node a, lateral axis e[d + 1]. The node's two sliders are one chain in the lateral
    // plane (SliderChain::update_plane) with the parameters of chain[2 a]; chain[2 a + 1] is kept equal.
    Chain::Params chain[NS];
  };

  // The pile nodes used, within the size class (a bound the compilers can see).
  FEMORAX_HD static int used(const Params& p) { return p.n < 0 ? 0 : p.n > NN ? NN : p.n; }

  // The pile's band within the storage's (a bound the compilers can see), and the bands in sliders.
  FEMORAX_HD static int band(const Params& p) { return p.band < 0 ? 0 : p.band > kPileMaxBand ? kPileMaxBand : p.band; }
  FEMORAX_HD static int sb(const Params& p) { return 2 * band(p) + 1; }
  FEMORAX_HD static int ab(const Params& p) { return sb(p) + 1; }
  FEMORAX_HD static int first_column(const Params& p, int i) {
    const int a = i / 6 - band(p);
    return a > 0 ? 6 * a : 0;
  }
  // w = L^T v, then y = L w: y = K_b v (v, w, y of 6 n values; w is work memory).
  FEMORAX_HD static void apply_table(const Params& p, const double* v, double* w, double* y) {
    const int nd = 6 * used(p);
    for (int j = 0; j < nd; ++j) w[j] = 0.0;
    for (int i = 0; i < nd; ++i) {
      const int j0 = first_column(p, i);
      for (int j = j0; j <= i; ++j) w[j] += p.L[i * LW + (j - j0)] * v[i];
    }
    for (int i = 0; i < nd; ++i) {
      const int j0 = first_column(p, i);
      double s = 0.0;
      for (int j = j0; j <= i; ++j) s += p.L[i * LW + (j - j0)] * w[j];
      y[i] = s;
    }
  }
  // S = E^T K_b E from L and the frame (once, on the host, after L and e are set).
  FEMORAX_HD static void setup(Params& p) {
    const int nd = 6 * used(p), ns = 2 * used(p), sbp = sb(p);
    for (int k = 0; k < NS * (2 * SB + 1); ++k) p.S[k] = 0.0;
    double v[NDOF], w[NDOF], y[NDOF];
    for (int q = 0; q < ns; ++q) {
      for (int i = 0; i < nd; ++i) v[i] = 0.0;
      for (int k = 0; k < 3; ++k) v[6 * (q / 2) + k] = p.e[q % 2 + 1][k];
      apply_table(p, v, w, y);
      for (int r = (q - sbp > 0 ? q - sbp : 0); r <= q + sbp && r < ns; ++r) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) s += p.e[r % 2 + 1][k] * y[6 * (r / 2) + k];
        p.S[r * (2 * SB + 1) + (q - r + SB)] = s;
      }
    }
  }

  // The forces on the pile nodes (6 n values; the shadows take the opposite) from the gap.
  FEMORAX_HD static void compute(const Params& p, Strided<const double> committed, Strided<double> trial, const double* gap,
                                 double* lambda) {
    const int nd = 6 * used(p), ns = 2 * used(p), W = 2 * SB + 1, sbp = sb(p);
    double base[NDOF], w[NDOF];
    apply_table(p, gap, w, base);
    for (int k = 0; k < NSTATE; ++k) trial[k] = committed[k];
    trial[FLAG] = 0.0;
    if (!p.sliders) {
      for (int i = 0; i < nd; ++i) lambda[i] = base[i];
      return;
    }
    double g[NS], lat0[NS], f[NS], comp[NS][2], A[NS * (2 * AB + 1)];
    double scale = 0.0;
    for (int i = 0; i < nd; ++i) scale = gap[i] > scale ? gap[i] : (-gap[i] > scale ? -gap[i] : scale);
    for (int q = 0; q < ns; ++q) {
      lat0[q] = 0.0;
      f[q] = 0.0;
      for (int k = 0; k < 3; ++k) lat0[q] += p.e[q % 2 + 1][k] * base[6 * (q / 2) + k];
      g[q] = 0.0;
      for (int j = 0; j < Chain::NSTATE; ++j) g[q] += committed[q * Chain::NSTATE + j];  // start from the committed stretches
    }
    for (int q = 0; q < ns; ++q) scale = g[q] > scale ? g[q] : (-g[q] > scale ? -g[q] : scale);
    bool converged = false;
    for (int it = 0; it < 40; ++it) {
      double worst = 0.0;
      double force[NS];
      for (int q = 0; q < ns; ++q) {
        force[q] = lat0[q];
        for (int r = (q - sbp > 0 ? q - sbp : 0); r <= q + sbp && r < ns; ++r) force[q] -= p.S[q * W + (r - q + SB)] * g[r];
      }
      for (int a = 0; a < ns / 2; ++a) {
        const int qx = 2 * a, qy = 2 * a + 1;
        const double fa[2] = {force[qx], force[qy]};
        double stretch[2], cc[2][2];
        Chain::update_plane(p.chain[qx], Strided<const double>{&committed[qx * Chain::NSTATE], committed.stride},
                            Strided<const double>{&committed[qy * Chain::NSTATE], committed.stride}, Strided<double>{&trial[qx * Chain::NSTATE], trial.stride},
                            Strided<double>{&trial[qy * Chain::NSTATE], trial.stride}, fa, stretch, cc);
        comp[qx][0] = cc[0][0];  // the row of qx: (C_xx, C_xy)
        comp[qx][1] = cc[0][1];
        comp[qy][0] = cc[1][0];  // the row of qy: (C_yx, C_yy)
        comp[qy][1] = cc[1][1];
        f[qx] = g[qx] - stretch[0];
        f[qy] = g[qy] - stretch[1];
      }
      for (int q = 0; q < ns; ++q) {
        const double af = f[q] < 0 ? -f[q] : f[q];
        worst = af > worst ? af : worst;
      }
      if (worst <= 1e-12 * scale) {
        converged = true;
        break;
      }
      // (I + C S) dg = -F, banded, no pivoting (similar to a symmetric positive definite matrix).
      form_system(p, comp, A);
      for (int q = 0; q < ns; ++q) f[q] = -f[q];
      solve_system(ns, ab(p), A, f);
      for (int q = 0; q < ns; ++q) g[q] += f[q];
    }
    if (!converged) trial[FLAG] = -1.0;
    // lambda = base - K_b E g, with g the chains' stretches of the last evaluation.
    double v[NDOF] = {}, y[NDOF];  // all of v zeroed: gcc cannot see that only the first nd are read
    for (int q = 0; q < ns; ++q) {
      double s = 0.0;
      for (int j = 0; j < Chain::NSTATE; ++j) s += trial[q * Chain::NSTATE + j];
      for (int k = 0; k < 3; ++k) v[6 * (q / 2) + k] += p.e[q % 2 + 1][k] * s;
    }
    apply_table(p, v, w, y);
    for (int i = 0; i < nd; ++i) lambda[i] = base[i] - y[i];
  }

  // The tangent at a computed state: dlambda = K_b dgap - K_b E (I + C S)^-1 C E^T K_b dgap, C the
  // compliances of the parts that move at the forces `lambda` (the result of compute for the same
  // committed state). Symmetric positive semi-definite (K_b^-1 + E C E^T, inverted).
  FEMORAX_HD static void tangent_apply(const Params& p, Strided<const double> committed, const double* lambda, const double* dgap,
                                       double* dlambda) {
    const int nd = 6 * used(p), ns = 2 * used(p);
    double base[NDOF], w[NDOF];
    apply_table(p, dgap, w, base);
    if (!p.sliders) {
      for (int i = 0; i < nd; ++i) dlambda[i] = base[i];
      return;
    }
    double f[NS], comp[NS][2], A[NS * (2 * AB + 1)], sx[Chain::NSTATE], sy[Chain::NSTATE], force[NS], rate[NS];
    for (int q = 0; q < ns; ++q) {
      force[q] = rate[q] = 0.0;
      for (int k = 0; k < 3; ++k) {
        force[q] += p.e[q % 2 + 1][k] * lambda[6 * (q / 2) + k];
        rate[q] += p.e[q % 2 + 1][k] * base[6 * (q / 2) + k];
      }
    }
    for (int a = 0; a < ns / 2; ++a) {
      const int qx = 2 * a, qy = 2 * a + 1;
      const double fa[2] = {force[qx], force[qy]};
      double stretch[2], cc[2][2];
      Chain::update_plane(p.chain[qx], Strided<const double>{&committed[qx * Chain::NSTATE], committed.stride},
                          Strided<const double>{&committed[qy * Chain::NSTATE], committed.stride}, Strided<double>{sx, 1}, Strided<double>{sy, 1}, fa,
                          stretch, cc);
      comp[qx][0] = cc[0][0];
      comp[qx][1] = cc[0][1];
      comp[qy][0] = cc[1][0];
      comp[qy][1] = cc[1][1];
      f[qx] = cc[0][0] * rate[qx] + cc[0][1] * rate[qy];  // C E^T K_b dgap
      f[qy] = cc[1][0] * rate[qx] + cc[1][1] * rate[qy];
    }
    form_system(p, comp, A);
    solve_system(ns, ab(p), A, f);
    double v[NDOF] = {}, y[NDOF];  // all of v zeroed: gcc cannot see that only the first nd are read
    for (int q = 0; q < ns; ++q)
      for (int k = 0; k < 3; ++k) v[6 * (q / 2) + k] += p.e[q % 2 + 1][k] * f[q];
    apply_table(p, v, w, y);
    for (int i = 0; i < nd; ++i) dlambda[i] = base[i] - y[i];
  }

  // A = I + C S (half band AB): row q of C has its node's two entries (comp[q][0] on the node's x slider,
  // comp[q][1] on its y slider).
  FEMORAX_HD static void form_system(const Params& p, const double (*comp)[2], double* A) {
    const int ns = 2 * used(p), W = 2 * SB + 1, WA = 2 * AB + 1, sbp = sb(p);
    for (int q = 0; q < ns; ++q) {
      for (int c = 0; c < WA; ++c) A[q * WA + c] = c == AB ? 1.0 : 0.0;
      const int q0 = 2 * (q / 2);
      for (int t = 0; t < 2; ++t) {
        const int k = q0 + t;  // C[q][k]: then S's row k
        const double ck = comp[q][t];
        if (ck == 0.0) continue;
        for (int r = (k - sbp > 0 ? k - sbp : 0); r <= k + sbp && r < ns; ++r) A[q * WA + (r - q + AB)] += ck * p.S[k * W + (r - k + SB)];
      }
    }
  }
  // Solves A x = f in place (banded elimination without pivoting, half band abp <= AB; the storage's AB).
  FEMORAX_HD static void solve_system(int ns, int abp, double* A, double* f) {
    const int WA = 2 * AB + 1;
    for (int k = 0; k < ns; ++k) {
      const double piv = A[k * WA + AB];
      for (int r = k + 1; r <= k + abp && r < ns; ++r) {
        const double m = A[r * WA + (k - r + AB)] / piv;
        if (m == 0.0) continue;
        for (int c = k; c <= k + abp && c < ns; ++c) A[r * WA + (c - r + AB)] -= m * A[k * WA + (c - k + AB)];
        f[r] -= m * f[k];
      }
    }
    for (int k = ns - 1; k >= 0; --k) {
      double sum = f[k];
      for (int c = k + 1; c <= k + abp && c < ns; ++c) sum -= A[k * WA + (c - k + AB)] * f[c];
      f[k] = sum / A[k * WA + AB];
    }
  }

  FEMORAX_HD static bool converged(Strided<const double> state) { return state[FLAG] >= 0.0; }
};

}  // namespace femorax
