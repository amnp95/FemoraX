#pragma once

// PML3D: OpenSees' `element PML` in 3D, PML3DVISCOUS (W. Zhang, E. Taciroglu, A. Pakzad, P. Arduino):
// the hybrid displacement-stress perfectly matched layer of Fathi, Poursartip and Kallivokas (2015,
// the symmetric form) with Rayleigh damping inside the layer. An 8-node hexahedron with 9 DOFs a node:
// the displacements u (3) and the time integral S of the stress (6: 11 22 33 12 13 23), so that
// sigma = dS/dt in the regular domain. The element's equations are
//
//   M d'' + C d' + K d + G dbar + H dbarbar = f,   d = [u; S],  dbar = int d dt,  dbarbar = int dbar dt,
//
// with the matrices of pml_3d.f (27 Gauss points, 64 when m >= 3):
//   M = [M_a, beta A_eu; 0, -N_a]          C = [M_b + alpha M_a, A_eu + beta A_pu; A_eu^T, -N_b]
//   K = [M_c + alpha M_b, A_pu + beta A_wu; A_pu^T, -N_c]
//   G = [M_d + alpha M_c, A_wu; A_wu^T, -N_d]                      H = [alpha M_d, 0; 0, 0]
// M_x = int coef_x rho N N (each displacement component), N_x = int coef_x N N (x) compliance,
// A_iu = int grad(N) N weighted by the stretch products coef_Li (i = e, p, w), alpha = alphaM and
// beta = max(betaK, betaK0, betaKc) of the element's Rayleigh region.
//
// Ported from OpenSees 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea: SRC/element/PML/pml_3d.f (the
// matrices: PML_3D, abq_UEL_3D_integrationpoints, abq_UEL_3D_shapefunctions, abq_UEL_invert3d) and
// SRC/element/PML/PML3DVISCOUS.cpp (alpha_0 and beta_0 from m and R, the Box mesh type, the extended
// Newmark update of ubar and ubarbar); names kept close to the originals. Deliberate differences
// (docs/deviations.md, "PML"): the Box mesh type classifies each element by its own centre (OpenSees
// computes the centre in a commented-out block, so every element is classified as if its centre were
// the origin); ubarbar is accumulated and committed (OpenSees' `int c5` truncates dt^4 keisi to 0 and
// commitState never copies ubarbar); exact Gauss-Legendre constants by default (pml_3d.f's 27-point
// rule has single-precision points and truncated weights) and the 64-point rule when m >= 3 (pml_3d.f
// integrates with its 27 points then); Params::quadrature = 1 reproduces OpenSees' rule.
//
// Two time integrations, chosen by the step context (StepContext::pml_phase):
// - implicit (phase 0): OpenSees' extended Newmark (gamma, beta, eta, keisi). The force is
//   K d + C d' + G dbar + H dbarbar at the trial state, with dbar and dbarbar updated from the
//   committed state and the trial acceleration (from the trial displacement by Newmark's relation
//   with the element's beta); the operator is cK (K + eta dt / beta G + keisi dt^2 / beta H) + cC C +
//   cM M. The integrator's inertia term M d'' uses the same operator.
// - explicit (FemoraX's own, docs/design.md "PML"): a staggered scheme, the displacements u at the
//   steps t(n) and their velocity at t(n + 1/2), the stress integrals S at t(n + 1/2) and their rate
//   sigma at t(n). Every mass-like matrix is lumped by row sums (M_x, N_x); the A matrices stay
//   consistent. Phase 2 (the stress rows at t(n + 1/2), from the new velocity) and phase 1 (the
//   displacement rows at t(n + 1), from the new stress rate) each give their own rows; the time loop
//   solves the stress rows per node with (N_a + dt/2 N_b) and the displacement rows with
//   (M_a + dt/2 (M_b + alpha M_a)) (the velocity terms by the trapezoidal rule), so the layer's
//   attenuation never limits the step. In the regular domain this is the staggered leapfrog of the
//   velocity-stress equations.
//
// Static stages (StepContext::dynamic = 0; FemoraX's own, docs/design.md "PML"): a layer that absorbs waves
// has no static equations of its own, so there the element is elastic soil, stdBrick's stiffness on the
// displacements (static_stiffness), with S held at zero; it carries the ground beside it, and its state stays
// zero. The time loop holds its static force from the first dynamic stage on, and the layer absorbs the motion
// since then (InternalForce::begin_dynamic_pml).
//
// State (one point, POINT_STATE doubles): the committed DOF values u (72), velocities v (72),
// accelerations a (72), dbar (72) and dbarbar (72). In explicit stages the stress part of dbar holds
// Sbar at t(n + 1/2) and the stress part of v holds sigma(t(n)).

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

struct Pml3d {
  using Material = ElasticIsotropic;
  static constexpr int NDM = 3, NNODE = 8, NEXTRA = 0, NGP = 1, NDF = 9, NDOF = 72;
  static constexpr std::array<int, NNODE> NODE_NDF = {9, 9, 9, 9, 9, 9, 9, 9};
  // The state blocks, each NDOF long: committed u, v, a; dbar; dbarbar.
  static constexpr int ST_U = 0, ST_V = NDOF, ST_A = 2 * NDOF, ST_BAR = 3 * NDOF, ST_BARBAR = 4 * NDOF;
  static constexpr int POINT_STATE = 5 * NDOF;
  static constexpr int NSTATE = NGP * POINT_STATE;
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::NDMaterial3D;
  // Non-symmetric with stiffness-proportional damping (M = [M_a, beta A_eu; 0, -N_a]), symmetric
  // indefinite without: GMRES either way.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::General;

  struct Params {
    ElasticIsotropic::Params mat;  // E, nu, rho of the layer
    double PML_L = 0.0;            // the layer's thickness
    int meshType = 0;              // 0 General (Xref Yref Zref n1 n2 n3), 1 Box (XC YC ZC L W H)
    double mesh[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double alpha0 = 0.0, beta0 = 0.0;  // the stretch profile's scales
    double m = 2.0;                    // its exponent (afp); 64 Gauss points when m >= 3
    double gamma = 0.5, beta = 0.25, eta = 1.0 / 12.0, keisi = 1.0 / 48.0;  // extended Newmark
    // 0: exact Gauss-Legendre constants, 27 points (64 when m >= 3); 1: OpenSees as built, pml_3d.f's
    // 27-point literals for every m (pml_3d.f asks for its rule before it sets n_points to 64, so with
    // m >= 3 its points 28 to 64 are never written and add nothing: docs/deviations.md, "PML").
    int quadrature = 0;
    // 1: the implicit path lumps the mass-like matrices too (tests; 0 is OpenSees'). Explicit stages always
    // lump them (docs/design.md, "PML").
    int lumped = 0;
  };

  // alpha_0 and beta_0 from m and R as OPS_PML3DVISCOUS computes them (log10, as OpenSees; the
  // thickness cancels in alpha_0). Cp: the P-wave speed of the layer's material by default.
  static double p_wave_speed(const ElasticIsotropic::Params& mat) {
    return std::sqrt(mat.E * (1.0 - mat.v) / mat.rho / (1.0 + mat.v) / (1.0 - 2.0 * mat.v));
  }
  static void alpha_beta(double PML_b, double m_coeff, double R, double Cp, double& alpha_0, double& beta_0) {
    alpha_0 = ((m_coeff + 1) * PML_b) / (2.0 * PML_b) * std::log10(1.0 / R);
    beta_0 = ((m_coeff + 1) * Cp) / (2.0 * PML_b) * std::log10(1.0 / R);
  }

  // The element's reference point and outward normal: General gives them; Box classifies the
  // element by its centre against the box (XC, YC, ZC at the top centre; L, W, H), as
  // OPS_PML3DVISCOUS_Box, with the centre computed from the element's own nodes.
  struct Frame {
    double xref[3], n[3];
  };
  FEMORAX_HD static Frame frame(const Params& p, const double (*xe)[NDM]) {
    Frame f{};
    if (p.meshType == 0) {
      for (int d = 0; d < 3; ++d) {
        f.xref[d] = p.mesh[d];
        f.n[d] = p.mesh[3 + d];
      }
      return f;
    }
    double c[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < NNODE; ++a)
      for (int d = 0; d < 3; ++d) c[d] += xe[a][d];
    for (int d = 0; d < 3; ++d) c[d] /= 8;
    const double widthx = p.mesh[3] / 2., widthy = p.mesh[4] / 2., depth = p.mesh[5];
    const double Xmesh = p.mesh[0], Ymesh = p.mesh[1], Zmesh = p.mesh[2];
    const double sx = c[0] < Xmesh - widthx ? -1.0 : (c[0] < Xmesh + widthx ? 0.0 : 1.0);
    const double sy = c[1] < Ymesh - widthy ? -1.0 : (c[1] < Ymesh + widthy ? 0.0 : 1.0);
    const bool below = c[2] < Zmesh - depth;
    f.n[0] = sx;
    f.n[1] = sy;
    f.n[2] = below ? -1.0 : 0.0;
    f.xref[0] = sx < 0.0 ? Xmesh - widthx : (sx > 0.0 ? Xmesh + widthx : Xmesh);
    f.xref[1] = sy < 0.0 ? Ymesh - widthy : (sy > 0.0 ? Ymesh + widthy : Ymesh);
    f.xref[2] = below ? Zmesh - depth : Zmesh;
    return f;
  }

  // One Gauss point of pml_3d.f: shape functions N and their spatial derivatives dN (Phi_x, Phi_y,
  // Phi_z), the weight w * det(J), and the stretch coefficients at the point.
  struct Point {
    double N[8];
    double dN[8][3];
    double det, wd;                        // det(J), w * det(J)
    double ca, cb, cc, cd;                 // coef_a .. coef_d
    double Le[3][3], Lp[3][3], Lw[3][3];  // coef_Le, coef_Lp, coef_Lw
  };

  FEMORAX_HD static int num_points(const Params& p) { return (p.m < 3.0 || p.quadrature == 1) ? 27 : 64; }

  // abq_UEL_3D_integrationpoints: point kint (0-based) of the 27-point rule, n = 9 k + 3 j + i
  // (i, j, k from -, 0, +), or of the 64-point rule, n = 16 k + 4 j + i (from + to -).
  FEMORAX_HD static void rule(const Params& p, int kint, double xi[3], double& w) {
    if (num_points(p) == 27) {
      double x1D[3], w1D[3];
      if (p.quadrature == 1) {
        // pml_3d.f's literals: single-precision points, truncated weights.
        x1D[0] = static_cast<double>(-0.7745966692f);
        x1D[1] = 0.0;
        x1D[2] = static_cast<double>(0.7745966692f);
        w1D[0] = 0.5555555555;
        w1D[1] = 0.888888888;
        w1D[2] = 0.55555555555;
      } else {
        x1D[0] = -0.77459666924148337704;  // -sqrt(3/5)
        x1D[1] = 0.0;
        x1D[2] = 0.77459666924148337704;
        w1D[0] = 5.0 / 9.0;
        w1D[1] = 8.0 / 9.0;
        w1D[2] = 5.0 / 9.0;
      }
      const int i = kint % 3, j = (kint / 3) % 3, k = kint / 9;
      xi[0] = x1D[i];
      xi[1] = x1D[j];
      xi[2] = x1D[k];
      w = w1D[i] * w1D[j] * w1D[k];
    } else {
      const double x1D[4] = {.8611363115940526e+00, .3399810435848563e+00, -.3399810435848563e+00,
                             -.8611363115940526e+00};
      const double w1D[4] = {.3478548451374538e+00, .6521451548625461e+00, .6521451548625461e+00,
                             .3478548451374538e+00};
      const int i = kint % 4, j = (kint / 4) % 4, k = kint / 16;
      xi[0] = x1D[i];
      xi[1] = x1D[j];
      xi[2] = x1D[k];
      w = w1D[i] * w1D[j] * w1D[k];
    }
  }

  FEMORAX_HD static void point(const Params& p, const Frame& fr, const double (*xe)[NDM], int kint, Point& g) {
    double xi[3], w;
    rule(p, kint, xi, w);
    // abq_UEL_3D_shapefunctions, 8 nodes
    double f[8], df[8][3];
    f[0] = (1. - xi[0]) * (1. - xi[1]) * (1. - xi[2]) / 8.;
    f[1] = (1. + xi[0]) * (1. - xi[1]) * (1. - xi[2]) / 8.;
    f[2] = (1. + xi[0]) * (1. + xi[1]) * (1. - xi[2]) / 8.;
    f[3] = (1. - xi[0]) * (1. + xi[1]) * (1. - xi[2]) / 8.;
    f[4] = (1. - xi[0]) * (1. - xi[1]) * (1. + xi[2]) / 8.;
    f[5] = (1. + xi[0]) * (1. - xi[1]) * (1. + xi[2]) / 8.;
    f[6] = (1. + xi[0]) * (1. + xi[1]) * (1. + xi[2]) / 8.;
    f[7] = (1. - xi[0]) * (1. + xi[1]) * (1. + xi[2]) / 8.;
    df[0][0] = -(1. - xi[1]) * (1. - xi[2]) / 8.;
    df[0][1] = -(1. - xi[0]) * (1. - xi[2]) / 8.;
    df[0][2] = -(1. - xi[0]) * (1. - xi[1]) / 8.;
    df[1][0] = (1. - xi[1]) * (1. - xi[2]) / 8.;
    df[1][1] = -(1. + xi[0]) * (1. - xi[2]) / 8.;
    df[1][2] = -(1. + xi[0]) * (1. - xi[1]) / 8.;
    df[2][0] = (1. + xi[1]) * (1. - xi[2]) / 8.;
    df[2][1] = (1. + xi[0]) * (1. - xi[2]) / 8.;
    df[2][2] = -(1. + xi[0]) * (1. + xi[1]) / 8.;
    df[3][0] = -(1. + xi[1]) * (1. - xi[2]) / 8.;
    df[3][1] = (1. - xi[0]) * (1. - xi[2]) / 8.;
    df[3][2] = -(1. - xi[0]) * (1. + xi[1]) / 8.;
    df[4][0] = -(1. - xi[1]) * (1. + xi[2]) / 8.;
    df[4][1] = -(1. - xi[0]) * (1. + xi[2]) / 8.;
    df[4][2] = (1. - xi[0]) * (1. - xi[1]) / 8.;
    df[5][0] = (1. - xi[1]) * (1. + xi[2]) / 8.;
    df[5][1] = -(1. + xi[0]) * (1. + xi[2]) / 8.;
    df[5][2] = (1. + xi[0]) * (1. - xi[1]) / 8.;
    df[6][0] = (1. + xi[1]) * (1. + xi[2]) / 8.;
    df[6][1] = (1. + xi[0]) * (1. + xi[2]) / 8.;
    df[6][2] = (1. + xi[0]) * (1. + xi[1]) / 8.;
    df[7][0] = -(1. + xi[1]) * (1. + xi[2]) / 8.;
    df[7][1] = (1. - xi[0]) * (1. + xi[2]) / 8.;
    df[7][2] = (1. - xi[0]) * (1. + xi[1]) / 8.;
    // dxdxi = coords * dNdxi; abq_UEL_invert3d; dNdx = dNdxi * dxidx
    double A[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double s = 0.0;
        for (int a = 0; a < 8; ++a) s += xe[a][i] * df[a][j];
        A[i][j] = s;
      }
    const double det = A[0][0] * A[1][1] * A[2][2] - A[0][0] * A[1][2] * A[2][1] - A[0][1] * A[1][0] * A[2][2] +
                       A[0][1] * A[1][2] * A[2][0] + A[0][2] * A[1][0] * A[2][1] - A[0][2] * A[1][1] * A[2][0];
    double cof[3][3];
    cof[0][0] = +(A[1][1] * A[2][2] - A[1][2] * A[2][1]);
    cof[0][1] = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
    cof[0][2] = +(A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    cof[1][0] = -(A[0][1] * A[2][2] - A[0][2] * A[2][1]);
    cof[1][1] = +(A[0][0] * A[2][2] - A[0][2] * A[2][0]);
    cof[1][2] = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]);
    cof[2][0] = +(A[0][1] * A[1][2] - A[0][2] * A[1][1]);
    cof[2][1] = -(A[0][0] * A[1][2] - A[0][2] * A[1][0]);
    cof[2][2] = +(A[0][0] * A[1][1] - A[0][1] * A[1][0]);
    double inv[3][3];  // transpose(COFACTOR) / determinant
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) inv[i][j] = cof[j][i] / det;
    for (int a = 0; a < 8; ++a) {
      g.N[a] = f[a];
      for (int j = 0; j < 3; ++j) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) s += df[a][k] * inv[k][j];
        g.dN[a][j] = s;
      }
    }
    g.det = det;
    g.wd = w * det;
    // The point's position and the stretch functions alpha_i = 1 + alpha_0 ((x_i - x0_i) n_i / L)^m,
    // beta_i = beta_0 ((x_i - x0_i) n_i / L)^m.
    double x[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < 8; ++a)
      for (int d = 0; d < 3; ++d) x[d] = x[d] + f[a] * xe[a][d];
    double ab[2][3];
    for (int d = 0; d < 3; ++d) {
      const double r = (x[d] - fr.xref[d]) * fr.n[d] / p.PML_L;
      ab[0][d] = p.alpha0 * std::pow(r, p.m);
      ab[0][d] = 1.0 + ab[0][d];
      ab[1][d] = p.beta0 * std::pow(r, p.m);
    }
    g.ca = ab[0][0] * ab[0][1] * ab[0][2];
    g.cb = ab[0][0] * ab[0][1] * ab[1][2] + ab[0][0] * ab[0][2] * ab[1][1] + ab[0][1] * ab[0][2] * ab[1][0];
    g.cc = ab[0][0] * ab[1][1] * ab[1][2] + ab[0][1] * ab[1][2] * ab[1][0] + ab[0][2] * ab[1][1] * ab[1][0];
    g.cd = ab[1][0] * ab[1][1] * ab[1][2];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        g.Le[i][j] = ab[0][i] * ab[0][j];
        g.Lp[i][j] = ab[0][i] * ab[1][j] + ab[1][i] * ab[0][j];
        g.Lw[i][j] = ab[1][i] * ab[1][j];
      }
  }

  // The compliance of the layer's material (11 22 33 12 13 23; engineering shear): the factors
  // pml_3d.f multiplies M_x / rho by for N_x.
  struct Compliance {
    double diag, off, shear;  // (lambda+mu)/(mu(3 lambda+2 mu)), -lambda/(2 mu (3 lambda+2 mu)), 1/mu
  };
  FEMORAX_HD static Compliance compliance(const Params& p) {
    const double E = p.mat.E, xnu = p.mat.v;
    const double lambda = xnu * E / ((1.0 + xnu) * (1.0 - 2.0 * xnu));
    const double mu = 0.5 * E / (1.0 + xnu);
    return {(lambda + mu) / mu / (3.0 * lambda + 2.0 * mu), -(lambda) / mu / 2.0 / (3.0 * lambda + 2.0 * mu), 1.0 / mu};
  }
  FEMORAX_HD static void apply_compliance(const Compliance& c, const double* s, double* e) {
    e[0] = c.diag * s[0] + c.off * (s[1] + s[2]);
    e[1] = c.diag * s[1] + c.off * (s[0] + s[2]);
    e[2] = c.diag * s[2] + c.off * (s[0] + s[1]);
    e[3] = c.shear * s[3];
    e[4] = c.shear * s[4];
    e[5] = c.shear * s[5];
  }

  // The element's damping factors: alpha = alphaM, beta = the largest of the three stiffness factors
  // (PML3DVISCOUS::calculateMatrices).
  FEMORAX_HD static double max_beta(const Rayleigh& d) {
    double b = (d.betaKinit > d.betaK) ? d.betaKinit : d.betaK;
    b = (d.betaKcomm > b) ? d.betaKcomm : b;
    return b;
  }

  // DOF index of node a, component c (0..8: ux uy uz S11 S22 S33 S12 S13 S23).
  FEMORAX_HD static constexpr int dof(int a, int c) { return 9 * a + c; }

  // B_L^T s: the u rows of A_L s for one point's interpolated stress s (6) and stretch weights L
  // (u_x: Phi_x L23 s11 + Phi_y L13 s12 + Phi_z L12 s13; u_y: Phi_y L13 s22 + Phi_x L23 s12 + Phi_z L12 s23;
  // u_z: Phi_z L12 s33 + Phi_x L23 s13 + Phi_y L13 s23), times wd, added to y.
  FEMORAX_HD static void add_div(const Point& g, const double (*L)[3], const double* s, double scale, double* y) {
    for (int a = 0; a < 8; ++a) {
      const double gx = g.dN[a][0] * L[1][2], gy = g.dN[a][1] * L[0][2], gz = g.dN[a][2] * L[0][1];
      y[dof(a, 0)] += scale * (gx * s[0] + gy * s[3] + gz * s[4]);
      y[dof(a, 1)] += scale * (gy * s[1] + gx * s[3] + gz * s[5]);
      y[dof(a, 2)] += scale * (gz * s[2] + gx * s[4] + gy * s[5]);
    }
  }

  static constexpr int kLumpAll = 15;  // combine's `lump`: every mass-like matrix lumped

  // The weighted combination y = wM M xM + wC C xC + wK K xK + wG G xG + wH H xH (a null x is zero),
  // applied point by point without forming the matrices. `lump`: bit k (k = 0 .. 3 for a .. d) makes
  // M_k and N_k their row sums (kLumpAll: every mass-like matrix; the A matrices stay consistent). `sflip` multiplies the stress rows: 1
  // gives OpenSees' signs, -1 the explicit scheme's (its stress rows read N_a sigma' + ... = A^T ...
  // with a positive N_a). `which`: 1 the displacement rows only, 2 the stress rows only, 3 both.
  struct Terms {
    const double* x[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};  // M, C, K, G, H
    double w[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
  };
  FEMORAX_HD static void combine(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const Terms& t,
                                 int lump, double sflip, int which, double* y) {
    const Frame fr = frame(p, xe);
    const Compliance cp = compliance(p);
    const double alpha = damp.alphaM;
    const double beta = max_beta(damp);
    const double rho = p.mat.rho;
    for (int i = 0; i < NDOF; ++i) y[i] = 0.0;
    // value of term k (0 M, 1 C, 2 K, 3 G, 4 H) at DOF q, with its weight
    auto at = [&](int k, int q) { return t.x[k] ? t.w[k] * t.x[k][q] : 0.0; };
    const int np = num_points(p);
    for (int kint = 0; kint < np; ++kint) {
      Point g;
      point(p, fr, xe, kint, g);
      if (which & 1) {
        // M_a (xM + alpha xC) + M_b (xC + alpha xK) + M_c (xK + alpha xG) + M_d (xG + alpha xH), per component.
        for (int c = 0; c < 3; ++c) {
          double U[4] = {0.0, 0.0, 0.0, 0.0};  // the consistent parts, interpolated at the point
          for (int b = 0; b < 8; ++b) {
            const int q = dof(b, c);
            for (int k = 0; k < 4; ++k)
              if (!(lump & (1 << k))) U[k] += g.N[b] * (at(k, q) + alpha * at(k + 1, q));
          }
          const double cf[4] = {g.ca, g.cb, g.cc, g.cd};
          for (int a = 0; a < 8; ++a) {
            const int q = dof(a, c);
            double sum = 0.0;
            for (int k = 0; k < 4; ++k)
              sum += cf[k] * ((lump & (1 << k)) ? at(k, q) + alpha * at(k + 1, q) : U[k]);
            y[q] += rho * g.wd * g.N[a] * sum;
          }
        }
        // A_e (beta xM_S + xC_S) + A_p (beta xC_S + xK_S) + A_w (beta xK_S + xG_S)
        double Se[6] = {}, Sp[6] = {}, Sw[6] = {};
        for (int b = 0; b < 8; ++b)
          for (int s = 0; s < 6; ++s) {
            const int q = dof(b, 3 + s);
            Se[s] += g.N[b] * (beta * at(0, q) + at(1, q));
            Sp[s] += g.N[b] * (beta * at(1, q) + at(2, q));
            Sw[s] += g.N[b] * (beta * at(2, q) + at(3, q));
          }
        add_div(g, g.Le, Se, g.wd, y);
        add_div(g, g.Lp, Sp, g.wd, y);
        add_div(g, g.Lw, Sw, g.wd, y);
      }
      if (which & 2) {
        // A_e^T xC + A_p^T xK + A_w^T xG - (N_a xM + N_b xC + N_c xK + N_d xG) on the stress rows
        double e[6] = {};
        for (int a = 0; a < 8; ++a) {
          const double gx[3] = {g.dN[a][0] * g.Le[1][2], g.dN[a][1] * g.Le[0][2], g.dN[a][2] * g.Le[0][1]};
          const double gp[3] = {g.dN[a][0] * g.Lp[1][2], g.dN[a][1] * g.Lp[0][2], g.dN[a][2] * g.Lp[0][1]};
          const double gw[3] = {g.dN[a][0] * g.Lw[1][2], g.dN[a][1] * g.Lw[0][2], g.dN[a][2] * g.Lw[0][1]};
          double u[3][3];  // [term C, K, G][component]
          for (int c = 0; c < 3; ++c) {
            u[0][c] = at(1, dof(a, c));
            u[1][c] = at(2, dof(a, c));
            u[2][c] = at(3, dof(a, c));
          }
          const double* G3[3] = {gx, gp, gw};
          for (int k = 0; k < 3; ++k) {
            const double* gg = G3[k];
            e[0] += gg[0] * u[k][0];
            e[1] += gg[1] * u[k][1];
            e[2] += gg[2] * u[k][2];
            e[3] += gg[1] * u[k][0] + gg[0] * u[k][1];
            e[4] += gg[2] * u[k][0] + gg[0] * u[k][2];
            e[5] += gg[2] * u[k][1] + gg[1] * u[k][2];
          }
        }
        const double cf[4] = {g.ca, g.cb, g.cc, g.cd};
        double Sc[6] = {};  // the consistent parts, interpolated at the point
        for (int b = 0; b < 8; ++b)
          for (int s = 0; s < 6; ++s) {
            const int q = dof(b, 3 + s);
            for (int k = 0; k < 4; ++k)
              if (!(lump & (1 << k))) Sc[s] += g.N[b] * cf[k] * at(k, q);
          }
        for (int a = 0; a < 8; ++a) {
          double Sn[6], CSn[6];
          for (int s = 0; s < 6; ++s) {
            const int q = dof(a, 3 + s);
            Sn[s] = Sc[s];
            for (int k = 0; k < 4; ++k)
              if (lump & (1 << k)) Sn[s] += cf[k] * at(k, q);
          }
          apply_compliance(cp, Sn, CSn);
          for (int s = 0; s < 6; ++s) y[dof(a, 3 + s)] += sflip * g.wd * g.N[a] * (e[s] - CSn[s]);
        }
      }
    }
  }

  // The operator's diagonal for weights w (M, C, K, G, H): the A blocks are off the diagonal.
  FEMORAX_HD static void combine_diagonal(const Params& p, const Rayleigh& damp, const double (*xe)[NDM],
                                          const double* w, bool lumped, double sflip, double* y) {
    const Frame fr = frame(p, xe);
    const Compliance cp = compliance(p);
    const double alpha = damp.alphaM;
    for (int i = 0; i < NDOF; ++i) y[i] = 0.0;
    const int np = num_points(p);
    for (int kint = 0; kint < np; ++kint) {
      Point g;
      point(p, fr, xe, kint, g);
      const double cu = w[0] * g.ca + w[1] * (g.cb + alpha * g.ca) + w[2] * (g.cc + alpha * g.cb) +
                        w[3] * (g.cd + alpha * g.cc) + w[4] * alpha * g.cd;
      const double cs = w[0] * g.ca + w[1] * g.cb + w[2] * g.cc + w[3] * g.cd;
      for (int a = 0; a < 8; ++a) {
        const double nn = lumped ? g.N[a] : g.N[a] * g.N[a];
        for (int c = 0; c < 3; ++c) y[dof(a, c)] += p.mat.rho * g.wd * nn * cu;
        for (int s = 0; s < 6; ++s)
          y[dof(a, 3 + s)] -= sflip * g.wd * nn * cs * (s < 3 ? cp.diag : cp.shear);
      }
    }
  }

  // The lumped weights W_x(a) = sum over the points of w det coef_x N_a (x = a, b, c, d): the row sums
  // of M_x / rho and of N_x / compliance.
  FEMORAX_HD static void lumped_weights(const Params& p, const double (*xe)[NDM], double W[4][8]) {
    const Frame fr = frame(p, xe);
    for (int k = 0; k < 4; ++k)
      for (int a = 0; a < 8; ++a) W[k][a] = 0.0;
    const int np = num_points(p);
    for (int kint = 0; kint < np; ++kint) {
      Point g;
      point(p, fr, xe, kint, g);
      for (int a = 0; a < 8; ++a) {
        W[0][a] += g.wd * g.ca * g.N[a];
        W[1][a] += g.wd * g.cb * g.N[a];
        W[2][a] += g.wd * g.cc * g.N[a];
        W[3][a] += g.wd * g.cd * g.N[a];
      }
    }
  }

  // Precomputed operators. The layer is linear, so every matrix is constant and an element's force
  // and operator need only these numbers, built once from its coordinates and parameters by
  // precompute (the launch layer keeps them per element when they fit;
  // otherwise each evaluation builds them again with the same function, so both give the same bits):
  //   A[l][a][b][k] = sum w det N_b dN_a/dx_k L_l(k)  (l = e, p, w; L(0) = L12, L(1) = L02, L(2) = L01),
  //   W[x][a]       = sum w det coef_x N_a            (the lumped weights; x = a, b, c, d),
  //   C[x][a][b]    = sum w det coef_x N_a N_b        (M_x over rho, and N_x over the compliance),
  //   K[i][j]       = stdBrick's stiffness of the layer's material, i <= j < 24 (static stages only).
  // The force then costs no Gauss points: about 2,000 multiply-adds a phase instead of 27 points'
  // shape functions, Jacobians and stretch profiles.
  static constexpr int PRE_A = 0, PRE_W = PRE_A + 3 * 8 * 8 * 3, PRE_C = PRE_W + 4 * 8;
  static constexpr int PRE_K = PRE_C + 4 * 8 * 8;           // 864 doubles in dynamic stages
  static constexpr int NPRECOMPUTED = PRE_K + 24 * 25 / 2;  // 1,164
  FEMORAX_HD static constexpr int pre_a(int l, int a, int b, int k) { return PRE_A + ((l * 8 + a) * 8 + b) * 3 + k; }
  FEMORAX_HD static constexpr int pre_w(int x, int a) { return PRE_W + x * 8 + a; }
  FEMORAX_HD static constexpr int pre_c(int x, int a, int b) { return PRE_C + (x * 8 + a) * 8 + b; }
  FEMORAX_HD static constexpr int packed(int i, int j) { return i <= j ? i * (47 - i) / 2 + j : j * (47 - j) / 2 + i; }

  FEMORAX_HD static void precompute(const Params& p, const double (*xe)[NDM], double* out) {
    precompute_operators(p, xe, out);
    static_stiffness(p, xe, out + PRE_K);
  }
  // K: stdBrick's stiffness (its 8 points) of the layer's material, the upper triangle row by row.
  FEMORAX_HD static void static_stiffness(const Params& p, const double (*xe)[NDM], double* k) {
    using Brick = StdBrick<ElasticIsotropic>;
    double xl[NDM][NNODE], D[6][6];
    Brick::local_coords(xe, xl);
    ElasticIsotropic::initial_tangent(p.mat, D);
    for (int i = 0; i < NPRECOMPUTED - PRE_K; ++i) k[i] = 0.0;
    for (int gp = 0; gp < Brick::NGP; ++gp) {
      typename Brick::PointShape s;
      Brick::point_geometry(xl, gp, s);
      for (int a = 0; a < NNODE; ++a)
        for (int b = a; b < NNODE; ++b) {
          double kab[3][3];
          Brick::point_block_tangent(s, D, a, b, kab);
          for (int r = 0; r < 3; ++r)
            for (int c = a == b ? r : 0; c < 3; ++c) k[packed(3 * a + r, 3 * b + c)] += kab[r][c];
        }
    }
  }
  // y = K x on the displacements, y = x on the stress DOFs (which hold S at zero), or the diagonal of that; k:
  // static_stiffness.
  template <class K>
  FEMORAX_HD static void static_product(const K& k, const double* x, bool diagonal, double* y) {
    for (int a = 0; a < NNODE; ++a) {
      for (int r = 0; r < 3; ++r) {
        const int i = 3 * a + r;
        double sum = 0.0;
        if (diagonal) sum = k[packed(i, i)];
        else
          for (int j = 0; j < 24; ++j) sum += k[packed(i, j)] * x[dof(j / 3, j % 3)];
        y[dof(a, r)] = sum;
      }
      for (int s = 0; s < 6; ++s) y[dof(a, 3 + s)] = diagonal ? 1.0 : x[dof(a, 3 + s)];
    }
  }
  // The operators of dynamic stages: A, W and C.
  FEMORAX_HD static void precompute_operators(const Params& p, const double (*xe)[NDM], double* out) {
    for (int i = 0; i < PRE_K; ++i) out[i] = 0.0;
    const Frame fr = frame(p, xe);
    const int np = num_points(p);
    for (int kint = 0; kint < np; ++kint) {
      Point g;
      point(p, fr, xe, kint, g);
      const double (*Ls[3])[3] = {g.Le, g.Lp, g.Lw};
      for (int l = 0; l < 3; ++l) {
        const double Lk[3] = {Ls[l][1][2], Ls[l][0][2], Ls[l][0][1]};
        for (int a = 0; a < 8; ++a)
          for (int b = 0; b < 8; ++b) {
            const double wn = g.wd * g.N[b];
            for (int k = 0; k < 3; ++k) out[pre_a(l, a, b, k)] += wn * g.dN[a][k] * Lk[k];
          }
      }
      const double cf[4] = {g.ca, g.cb, g.cc, g.cd};
      for (int x = 0; x < 4; ++x)
        for (int a = 0; a < 8; ++a) {
          out[pre_w(x, a)] += g.wd * cf[x] * g.N[a];
          for (int b = 0; b < 8; ++b) out[pre_c(x, a, b)] += g.wd * cf[x] * g.N[a] * g.N[b];
        }
    }
  }
  FEMORAX_HD static void precompute(const Params& p, const double (*xe)[NDM], Strided<double> out) {
    double pc[NPRECOMPUTED];
    precompute(p, xe, pc);
    for (int i = 0; i < NPRECOMPUTED; ++i) out[i] = pc[i];
  }

  // combine with the precomputed operators c: the same terms, summed per element instead of per point.
  FEMORAX_HD static void combine_pre(const Params& p, const Rayleigh& damp, Strided<const double> c, const Terms& t,
                                     int lump, double sflip, int which, double* y) {
    const Compliance cp = compliance(p);
    const double alpha = damp.alphaM;
    const double beta = max_beta(damp);
    const double rho = p.mat.rho;
    for (int i = 0; i < NDOF; ++i) y[i] = 0.0;
    auto at = [&](int k, int q) { return t.x[k] ? t.w[k] * t.x[k][q] : 0.0; };
    if (which & 1) {
      // M_a (xM + alpha xC) + M_b (xC + alpha xK) + M_c (xK + alpha xG) + M_d (xG + alpha xH), per component.
      for (int a = 0; a < 8; ++a)
        for (int d = 0; d < 3; ++d) {
          double sum = 0.0;
          for (int k = 0; k < 4; ++k) {
            if (lump & (1 << k)) {
              const int q = dof(a, d);
              sum += c[pre_w(k, a)] * (at(k, q) + alpha * at(k + 1, q));
            } else {
              for (int b = 0; b < 8; ++b) {
                const int q = dof(b, d);
                sum += c[pre_c(k, a, b)] * (at(k, q) + alpha * at(k + 1, q));
              }
            }
          }
          y[dof(a, d)] += rho * sum;
        }
      // A_e (beta xM_S + xC_S) + A_p (beta xC_S + xK_S) + A_w (beta xK_S + xG_S)
      for (int b = 0; b < 8; ++b) {
        double S[3][6];
        for (int s = 0; s < 6; ++s) {
          const int q = dof(b, 3 + s);
          S[0][s] = beta * at(0, q) + at(1, q);
          S[1][s] = beta * at(1, q) + at(2, q);
          S[2][s] = beta * at(2, q) + at(3, q);
        }
        for (int a = 0; a < 8; ++a)
          for (int l = 0; l < 3; ++l) {
            const double gx = c[pre_a(l, a, b, 0)], gy = c[pre_a(l, a, b, 1)], gz = c[pre_a(l, a, b, 2)];
            const double* sl = S[l];
            y[dof(a, 0)] += gx * sl[0] + gy * sl[3] + gz * sl[4];
            y[dof(a, 1)] += gy * sl[1] + gx * sl[3] + gz * sl[5];
            y[dof(a, 2)] += gz * sl[2] + gx * sl[4] + gy * sl[5];
          }
      }
    }
    if (which & 2) {
      // A_e^T xC + A_p^T xK + A_w^T xG - (N_a xM + N_b xC + N_c xK + N_d xG) on the stress rows
      for (int a2 = 0; a2 < 8; ++a2) {
        double e[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a)
          for (int l = 0; l < 3; ++l) {
            const double ux = at(l + 1, dof(a, 0)), uy = at(l + 1, dof(a, 1)), uz = at(l + 1, dof(a, 2));
            const double gx = c[pre_a(l, a, a2, 0)], gy = c[pre_a(l, a, a2, 1)], gz = c[pre_a(l, a, a2, 2)];
            e[0] += gx * ux;
            e[1] += gy * uy;
            e[2] += gz * uz;
            e[3] += gy * ux + gx * uy;
            e[4] += gz * ux + gx * uz;
            e[5] += gz * uy + gy * uz;
          }
        double Sn[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, CSn[6];
        for (int s = 0; s < 6; ++s)
          for (int k = 0; k < 4; ++k) {
            if (lump & (1 << k)) {
              Sn[s] += c[pre_w(k, a2)] * at(k, dof(a2, 3 + s));
            } else {
              for (int b = 0; b < 8; ++b) Sn[s] += c[pre_c(k, a2, b)] * at(k, dof(b, 3 + s));
            }
          }
        apply_compliance(cp, Sn, CSn);
        for (int s = 0; s < 6; ++s) y[dof(a2, 3 + s)] += sflip * (e[s] - CSn[s]);
      }
    }
  }

  // combine_diagonal with the precomputed operators.
  FEMORAX_HD static void combine_diagonal_pre(const Params& p, const Rayleigh& damp, Strided<const double> c,
                                              const double* w, bool lumped, double sflip, double* y) {
    const Compliance cp = compliance(p);
    const double alpha = damp.alphaM;
    for (int a = 0; a < 8; ++a) {
      double X[4];
      for (int k = 0; k < 4; ++k) X[k] = lumped ? c[pre_w(k, a)] : c[pre_c(k, a, a)];
      const double cu = w[0] * X[0] + w[1] * (X[1] + alpha * X[0]) + w[2] * (X[2] + alpha * X[1]) +
                        w[3] * (X[3] + alpha * X[2]) + w[4] * alpha * X[3];
      const double cs = w[0] * X[0] + w[1] * X[1] + w[2] * X[2] + w[3] * X[3];
      for (int d = 0; d < 3; ++d) y[dof(a, d)] = p.mat.rho * cu;
      for (int s = 0; s < 6; ++s) y[dof(a, 3 + s)] = -sflip * cs * (s < 3 ? cp.diag : cp.shear);
    }
  }

  // The implicit integrals at the trial state (PML3DVISCOUS::update with the trial acceleration from
  // Newmark's relation with the element's beta), ubarbar accumulated (OpenSees drops both of its
  // last terms: docs/deviations.md).
  FEMORAX_HD static void implicit_integrals(const Params& p, double dt, Strided<const double> c, const double* ue,
                                            double* a, double* ubar, double* ubarbar) {
    const double c1 = dt, c2 = dt * dt * 0.5, c3 = dt * dt * dt * ((1.0 / 6.0) - p.eta), c4 = dt * dt * dt * p.eta;
    const double d1 = dt, d2 = dt * dt * 0.5, d3 = dt * dt * dt / 6.0, d4 = dt * dt * dt * dt * (1.0 / 24.0 - p.keisi),
                 d5 = dt * dt * dt * dt * p.keisi;
    const double b2 = p.beta * dt * dt;
    for (int i = 0; i < NDOF; ++i) {
      const double un = c[ST_U + i], vn = c[ST_V + i], an = c[ST_A + i];
      a[i] = (ue[i] - un - dt * vn) / b2 - (0.5 / p.beta - 1.0) * an;
      ubar[i] = c[ST_BAR + i] + un * c1 + vn * c2 + an * c3 + a[i] * c4;
      ubarbar[i] = c[ST_BARBAR + i] + c[ST_BAR + i] * d1 + un * d2 + vn * d3 + an * d4 + a[i] * d5;
    }
  }

  // The element's force for the step context's phase (StepContext::pml_phase; see the header).
  // Phase 0: K u + C v + G ubar + H ubarbar (consistent; the integrator adds M a), the trial state
  // written. Phase 1 (explicit, t(n+1)): the displacement rows, the trial state written. Phase 2
  // (explicit, t(n+1/2)): the stress rows of the explicit scheme (N_b sigma + N_c S + N_d Sbar -
  // A^T ...); no state written (phase 1 follows before the commit). WantK: the implicit tangent
  // K + eta dt/beta G + keisi dt^2/beta H (tests and reference assemblies; host). Static stages: elastic soil (the header).
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double> committed, PointArray<double> trial,
                                 double* fe, double (*Ke)[NDOF]) {
    double pc[NPRECOMPUTED];
    if (is_static(damp.step)) static_stiffness(p, xe, pc + PRE_K);
    else precompute_operators(p, xe, pc);
    compute_pre<WantK>(p, damp, Strided<const double>{pc, 1}, xe, ue, ve, committed, trial, fe, Ke);
  }
  // compute with the element's precomputed operators (pre); xe only for the dense tangent (WantK).
  template <bool WantK>
  FEMORAX_HD static void compute_pre(const Params& p, const Rayleigh& damp, Strided<const double> pre,
                                     const double (*xe)[NDM], const double* ue, const double* ve,
                                     PointArray<const double> committed, PointArray<double> trial, double* fe,
                                     double (*Ke)[NDOF]) {
    const Strided<const double> c = committed.point(0);
    const Strided<double> tr = trial.point(0);
    const double dt = damp.step.dT;
    const int phase = damp.step.pml_phase;
    if (is_static(damp.step)) {
      static_product(Strided<const double>{&pre[PRE_K], pre.stride}, ue, false, fe);
      for (int i = 0; i < POINT_STATE; ++i) tr[i] = 0.0;
      if constexpr (WantK) tangent(p, damp, xe, Ke);
      return;
    }
    if (phase == 0) {
      double a[NDOF], ubar[NDOF], ubarbar[NDOF];
      const bool dyn = damp.step.dynamic != 0 && dt > 0.0;
      if (dyn) {
        implicit_integrals(p, dt, c, ue, a, ubar, ubarbar);
      } else {
        for (int i = 0; i < NDOF; ++i) {
          a[i] = 0.0;
          ubar[i] = c[ST_BAR + i];
          ubarbar[i] = c[ST_BARBAR + i];
        }
      }
      Terms t;
      t.x[1] = dyn ? ve : nullptr;
      t.x[2] = ue;
      t.x[3] = dyn ? ubar : nullptr;
      t.x[4] = dyn ? ubarbar : nullptr;
      combine_pre(p, damp, pre, t, p.lumped ? kLumpAll : 0, 1.0, 3, fe);
      for (int i = 0; i < NDOF; ++i) {
        tr[ST_U + i] = ue[i];
        tr[ST_V + i] = dyn ? ve[i] : 0.0;
        tr[ST_A + i] = a[i];
        tr[ST_BAR + i] = ubar[i];
        tr[ST_BARBAR + i] = ubarbar[i];
      }
      if constexpr (WantK) tangent(p, damp, xe, Ke);
      return;
    }
    // Explicit phases: u at t(n+1) and v at t(n+1/2) on the displacement DOFs; S at t(n+3/2) (phase 1)
    // or t(n+1/2) (phase 2) and sigma at t(n+1) (phase 1) or t(n) (phase 2) on the stress DOFs.
    double xC[NDOF], xK[NDOF], xG[NDOF], xH[NDOF], xM[NDOF];
    for (int a = 0; a < NNODE; ++a) {
      for (int k = 0; k < 3; ++k) {
        const int q = dof(a, k);
        const double un = c[ST_U + q], u1 = ue[q], barn = c[ST_BAR + q];
        xC[q] = ve[q];
        xM[q] = 0.0;
        if (phase == 1) {
          const double bar1 = barn + 0.5 * dt * (un + u1);
          xK[q] = u1;
          xG[q] = bar1;
          xH[q] = c[ST_BARBAR + q] + 0.5 * dt * (barn + bar1);
          tr[ST_U + q] = u1;
          tr[ST_V + q] = ve[q];
          tr[ST_A + q] = 0.0;
          tr[ST_BAR + q] = bar1;
          tr[ST_BARBAR + q] = xH[q];
        } else {
          xK[q] = 0.5 * (un + u1);
          xG[q] = barn + 0.25 * dt * (un + u1);
          xH[q] = 0.0;
        }
      }
      for (int s = 0; s < 6; ++s) {
        const int q = dof(a, 3 + s);
        const double sig = ve[q], Sbar = c[ST_BAR + q];
        xC[q] = sig;
        xH[q] = 0.0;
        if (phase == 1) {
          const double S1 = ue[q] - 0.5 * dt * sig;  // S(t(n+1)) from S(t(n+3/2)) and sigma(t(n+1))
          xK[q] = S1;
          xG[q] = Sbar + 0.5 * dt * S1;
          xM[q] = dt > 0.0 ? (sig - c[ST_V + q]) / dt : 0.0;  // sigma' at t(n+1/2), for beta A_eu
          tr[ST_U + q] = ue[q];
          tr[ST_V + q] = sig;
          tr[ST_A + q] = xM[q];
          tr[ST_BAR + q] = Sbar + dt * S1;
          tr[ST_BARBAR + q] = 0.0;
        } else {
          xK[q] = ue[q];
          xG[q] = Sbar;
          xM[q] = 0.0;
        }
      }
    }
    Terms t;
    t.x[0] = xM;
    t.x[1] = xC;
    t.x[2] = xK;
    t.x[3] = xG;
    t.x[4] = xH;
    if (phase == 1) {
      // The displacement rows without the inertia of u (solved by the time loop): xM holds only
      // sigma' on the stress DOFs, which enters through beta A_eu.
      combine_pre(p, damp, pre, t, kLumpAll, 1.0, 1, fe);
    } else {
      combine_pre(p, damp, pre, t, kLumpAll, -1.0, 2, fe);
    }
    if constexpr (WantK) {
      for (int i = 0; i < NDOF; ++i)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
    }
    (void)xe;
  }

  // Whether the element is elastic soil at this step (static stages; the header).
  FEMORAX_HD static bool is_static(const StepContext& s) { return s.dynamic == 0 && s.pml_phase == 0; }

  // K_eff = K + eta dt/beta G + keisi dt^2/beta H (PML3DVISCOUS::getTangentStiff), as a dense matrix
  // (host: tests and reference assemblies).
  FEMORAX_HD static void tangent(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], double (*Ke)[NDOF]) {
    const double dt = damp.step.dT;
    const bool dyn = damp.step.dynamic != 0 && dt > 0.0;
    double x[NDOF], y[NDOF], k[NPRECOMPUTED - PRE_K];
    if (is_static(damp.step)) static_stiffness(p, xe, k);
    for (int j = 0; j < NDOF; ++j) {
      for (int i = 0; i < NDOF; ++i) x[i] = i == j ? 1.0 : 0.0;
      if (is_static(damp.step)) {
        static_product(k, x, false, y);
        for (int i = 0; i < NDOF; ++i) Ke[i][j] = y[i];
        continue;
      }
      Terms t;
      t.x[2] = x;
      if (dyn) {
        t.x[3] = x;
        t.w[3] = p.eta * dt / p.beta;
        t.x[4] = x;
        t.w[4] = dt * dt * p.keisi / p.beta;
      }
      combine(p, damp, xe, t, p.lumped ? kLumpAll : 0, 1.0, 3, y);
      for (int i = 0; i < NDOF; ++i) Ke[i][j] = y[i];
    }
  }

  // y = cK K_eff x + cC C x + cM M x (implicit stages; the initial stiffness is the tangent, as
  // PML3DVISCOUS::getInitialStiff), or its diagonal.
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                        const double (*xe)[NDM], const double*, const double* x,
                                        PointArray<const double>, PointArray<double>, bool diagonal, double* y) {
    double pc[NPRECOMPUTED];
    if (is_static(damp.step)) static_stiffness(p, xe, pc + PRE_K);
    else precompute_operators(p, xe, pc);
    operator_apply_pre(p, damp, k, Strided<const double>{pc, 1}, x, diagonal, y);
  }
  FEMORAX_HD static void operator_apply_pre(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                            Strided<const double> pre, const double* x, bool diagonal, double* y) {
    const double dt = damp.step.dT;
    if (is_static(damp.step)) {
      static_product(Strided<const double>{&pre[PRE_K], pre.stride}, x, diagonal, y);
      for (int i = 0; i < NDOF; ++i) y[i] *= k.stiffness;
      return;
    }
    const bool dyn = damp.step.dynamic != 0 && dt > 0.0;
    const double w[5] = {k.mass, k.damping, k.stiffness, dyn ? k.stiffness * p.eta * dt / p.beta : 0.0,
                         dyn ? k.stiffness * dt * dt * p.keisi / p.beta : 0.0};
    if (diagonal) {
      combine_diagonal_pre(p, damp, pre, w, p.lumped != 0, 1.0, y);
      return;
    }
    Terms t;
    for (int i = 0; i < 5; ++i) {
      t.x[i] = w[i] != 0.0 ? x : nullptr;
      t.w[i] = w[i];
    }
    combine_pre(p, damp, pre, t, p.lumped ? kLumpAll : 0, 1.0, 3, y);
  }

  // The lumped mass per DOF: rho W_a on the displacements, W_a times the compliance's diagonal on the
  // stress DOFs (what the explicit stage's per-node stress blocks start from; positive, so the check
  // that every free DOF has mass holds).
  FEMORAX_HD static void lumped_mass_dof(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    double W[4][8];
    lumped_weights(p, xe, W);
    const Compliance cp = compliance(p);
    for (int a = 0; a < NNODE; ++a) {
      for (int k = 0; k < 3; ++k) m[dof(a, k)] = p.mat.rho * W[0][a];
      for (int s = 0; s < 6; ++s) m[dof(a, 3 + s)] = W[0][a] * (s < 3 ? cp.diag : cp.shear);
    }
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }

  // The consistent mass M of pml_3d.f, dense, Me[a * NDOF + c] (host: tests).
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    double x[NDOF], y[NDOF];
    for (int j = 0; j < NDOF; ++j) {
      for (int i = 0; i < NDOF; ++i) x[i] = i == j ? 1.0 : 0.0;
      Terms t;
      t.x[0] = x;
      combine(p, Rayleigh{}, xe, t, 0, 1.0, 3, y);
      for (int i = 0; i < NDOF; ++i) Me[i * NDOF + j] = y[i];
    }
  }

  // The stable step: the staggered scheme's highest frequency in the layer is at most that of a
  // stdBrick of the same material and nodes with its lumped mass (the regular domain's
  // A N_L^-1 A^T is at most B^T D B; the stretch only lowers it; docs/design.md, "PML"); the
  // stiffness-proportional damping acts on the lagged stress rate (ExplicitDifference's limit), the
  // attenuation and alphaM by the trapezoidal rule (no limit).
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>) {
    typename StdBrick<ElasticIsotropic>::Params sp{};
    sp.mat = p.mat;
    sp.massType = 1;
    return StdBrick<ElasticIsotropic>::max_omega_sq(sp, xe, PointArray<const double>{});
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme,
                                       const double (*xe)[NDM], PointArray<const double> committed) {
    Rayleigh d{};
    d.betaK = max_beta(damp);
    return stable_dt(scheme, d, max_omega_sq(p, xe, committed));
  }

  // Host only: the five matrices of pml_3d.f, dense in the element's DOF order (node by node: ux uy
  // uz S11 S22 S33 S12 S13 S23), accumulated in its order (the reference driver compares them with
  // OpenSees'; with quadrature = 1 to the last bits).
  static void form_matrices(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], double (*Mo)[NDOF],
                            double (*Co)[NDOF], double (*Ko)[NDOF], double (*Go)[NDOF], double (*Ho)[NDOF]) {
    const Frame fr = frame(p, xe);
    const double rho = p.mat.rho;
    const double Damp_alpha = damp.alphaM, Damp_beta = max_beta(damp);
    double Ma[8][8] = {}, Mb[8][8] = {}, Mc[8][8] = {}, Md[8][8] = {};
    double Aeu[24][48] = {}, Awu[24][48] = {}, Apu[24][48] = {};
    const int np = num_points(p);
    for (int kint = 0; kint < np; ++kint) {
      Point g;
      point(p, fr, xe, kint, g);
      double xi[3], w;
      rule(p, kint, xi, w);
      const double det = g.det;
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
          Ma[i][j] = Ma[i][j] + g.ca * rho * g.N[i] * g.N[j] * w * det;
          Mb[i][j] = Mb[i][j] + g.cb * rho * g.N[i] * g.N[j] * w * det;
          Mc[i][j] = Mc[i][j] + g.cc * rho * g.N[i] * g.N[j] * w * det;
          Md[i][j] = Md[i][j] + g.cd * rho * g.N[i] * g.N[j] * w * det;
          const double Px = g.dN[i][0], Py = g.dN[i][1], Pz = g.dN[i][2];
          const double (*Ls[3])[3] = {g.Le, g.Lw, g.Lp};
          double (*As[3])[48] = {Aeu, Awu, Apu};
          for (int k = 0; k < 3; ++k) {
            const double (*L)[3] = Ls[k];
            double (*A)[48] = As[k];
            A[i][j] = A[i][j] + Px * g.N[j] * L[1][2] * w * det;
            A[i][j + 24] = A[i][j + 24] + Py * g.N[j] * L[0][2] * w * det;
            A[i][j + 32] = A[i][j + 32] + Pz * g.N[j] * L[0][1] * w * det;
            A[i + 8][j + 8] = A[i + 8][j + 8] + Py * g.N[j] * L[0][2] * w * det;
            A[i + 8][j + 24] = A[i + 8][j + 24] + Px * g.N[j] * L[1][2] * w * det;
            A[i + 8][j + 40] = A[i + 8][j + 40] + Pz * g.N[j] * L[0][1] * w * det;
            A[i + 16][j + 16] = A[i + 16][j + 16] + Pz * g.N[j] * L[0][1] * w * det;
            A[i + 16][j + 32] = A[i + 16][j + 32] + Px * g.N[j] * L[1][2] * w * det;
            A[i + 16][j + 40] = A[i + 16][j + 40] + Py * g.N[j] * L[0][2] * w * det;
          }
        }
    }
    // N_x from M_x as pml_3d.f forms it: M/rho*(lambda+mu)/mu/(3 lambda+2 mu) on the normal diagonal blocks,
    // -M/rho*lambda/mu/2/(3 lambda+2 mu) off them, M/rho/mu on the shear blocks.
    const double E = p.mat.E, xnu = p.mat.v;
    const double lambda = xnu * E / ((1.0 + xnu) * (1.0 - 2.0 * xnu));
    const double mu = 0.5 * E / (1.0 + xnu);
    auto Nblock = [&](const double (*Mx)[8], int s, int r, int i, int j) {
      if (s < 3 && r < 3) {
        if (s == r) return Mx[i][j] / rho * (lambda + mu) / mu / (3.0 * lambda + 2.0 * mu);
        return -(Mx[i][j] / rho * (lambda) / mu / 2.0 / (3.0 * lambda + 2.0 * mu));
      }
      if (s == r) return Mx[i][j] / rho / mu;
      return 0.0;
    };
    // Block order: rows/columns d * 8 + node (d = 0..8), then reordered node by node.
    auto put = [&](double (*out)[NDOF], int bi, int bj, double v) { out[9 * (bi % 8) + bi / 8][9 * (bj % 8) + bj / 8] = v; };
    for (int i = 0; i < NDOF; ++i)
      for (int j = 0; j < NDOF; ++j) Mo[i][j] = Co[i][j] = Ko[i][j] = Go[i][j] = Ho[i][j] = 0.0;
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
          const int bi = 8 * c + i, bj = 8 * c + j;
          put(Mo, bi, bj, Ma[i][j]);
          put(Co, bi, bj, Mb[i][j] + Ma[i][j] * Damp_alpha);
          put(Ko, bi, bj, Mc[i][j] + Mb[i][j] * Damp_alpha);
          put(Go, bi, bj, Md[i][j] + Mc[i][j] * Damp_alpha);
          put(Ho, bi, bj, Md[i][j] * Damp_alpha);
        }
    for (int r = 0; r < 24; ++r)
      for (int s = 0; s < 48; ++s) {
        put(Mo, r, 24 + s, Aeu[r][s] * Damp_beta);
        put(Co, r, 24 + s, Apu[r][s] * Damp_beta + Aeu[r][s]);
        put(Co, 24 + s, r, Aeu[r][s]);
        put(Ko, r, 24 + s, Apu[r][s] + Awu[r][s] * Damp_beta);
        put(Ko, 24 + s, r, Apu[r][s]);
        put(Go, r, 24 + s, Awu[r][s]);
        put(Go, 24 + s, r, Awu[r][s]);
      }
    for (int s = 0; s < 6; ++s)
      for (int r = 0; r < 6; ++r)
        for (int i = 0; i < 8; ++i)
          for (int j = 0; j < 8; ++j) {
            const int bi = 24 + 8 * s + i, bj = 24 + 8 * r + j;
            put(Mo, bi, bj, -Nblock(Ma, s, r, i, j));
            put(Co, bi, bj, -Nblock(Mb, s, r, i, j));
            put(Ko, bi, bj, -Nblock(Mc, s, r, i, j));
            put(Go, bi, bj, -Nblock(Md, s, r, i, j));
          }
  }
};

}  // namespace femorax
