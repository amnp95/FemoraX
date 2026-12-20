// PML3D (physics/elements/pml_3d.hpp): the element matrices against OpenSees' PML3DVISCOUS
// (tests/reference/drivers/pml_element.cpp), the matrix-free combination against the matrices, the
// Box mesh type's frame, and the element's properties (rigid motion, symmetry, the lumped weights).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "physics/elements/pml_3d.hpp"
#include "reference_data.hpp"

namespace femorax {
namespace {

using Mat72 = std::vector<std::vector<double>>;

struct Matrices {
  Mat72 M, C, K, G, H;
};

Mat72 zeros() { return Mat72(72, std::vector<double>(72, 0.0)); }

Matrices form(const Pml3d::Params& p, const Rayleigh& d, const double (*xe)[3]) {
  static double M[72][72], C[72][72], K[72][72], G[72][72], H[72][72];
  Pml3d::form_matrices(p, d, xe, M, C, K, G, H);
  Matrices out{zeros(), zeros(), zeros(), zeros(), zeros()};
  for (int i = 0; i < 72; ++i)
    for (int j = 0; j < 72; ++j) {
      out.M[i][j] = M[i][j];
      out.C[i][j] = C[i][j];
      out.K[i][j] = K[i][j];
      out.G[i][j] = G[i][j];
      out.H[i][j] = H[i][j];
    }
  return out;
}

double max_abs(const Mat72& a) {
  double m = 0.0;
  for (const auto& r : a)
    for (double x : r) m = std::max(m, std::fabs(x));
  return m;
}

// Largest |a - b| over the largest |b| (or over `scale` when given).
double rel_diff(const Mat72& a, const Mat72& b, double scale = 0.0) {
  double d = 0.0;
  for (int i = 0; i < 72; ++i)
    for (int j = 0; j < 72; ++j) d = std::max(d, std::fabs(a[i][j] - b[i][j]));
  const double s = scale > 0.0 ? scale : max_abs(b);
  return s > 0.0 ? d / s : d;
}

struct RefCase {
  Pml3d::Params p;
  Rayleigh d;
  double xe[8][3];
  Matrices ref;
};

RefCase load(const std::string& name) {
  const auto f = test::read_reference(test::reference_data_dir() / "pml" / ("PML3D_" + name + ".txt"));
  EXPECT_EQ(f.header.at("opensees_commit"), test::opensees_pinned_commit);
  RefCase c{};
  std::vector<double> nums;  // E nu rho L m alpha0 beta0
  {
    std::istringstream in("E " + f.header.at("E"));
    std::string k;
    double v;
    while (in >> k >> v) nums.push_back(v);
  }
  c.p.mat = {nums[0], nums[1], nums[2]};
  c.p.PML_L = nums[3];
  c.p.m = nums[4];
  c.p.alpha0 = nums[5];
  c.p.beta0 = nums[6];
  c.p.meshType = 0;
  {
    std::istringstream in("xref " + f.header.at("xref"));
    std::string k;
    in >> k >> c.p.mesh[0] >> c.p.mesh[1] >> c.p.mesh[2] >> k >> c.p.mesh[3] >> c.p.mesh[4] >> c.p.mesh[5];
  }
  const auto ray = f.values("rayleigh");
  c.d.alphaM = ray[0];
  c.d.betaK = ray[1];
  c.d.betaKinit = ray[2];
  c.d.betaKcomm = ray[3];
  const auto x = f.values("coords");
  for (int a = 0; a < 8; ++a)
    for (int k = 0; k < 3; ++k) c.xe[a][k] = x[static_cast<std::size_t>(3 * a + k)];
  EXPECT_EQ(f.rows.size(), 5u * 72u);
  Mat72* dst[5] = {&c.ref.M, &c.ref.C, &c.ref.K, &c.ref.G, &c.ref.H};
  for (int k = 0; k < 5; ++k) {
    *dst[k] = zeros();
    for (int i = 0; i < 72; ++i) (*dst[k])[i] = f.rows[static_cast<std::size_t>(72 * k + i)];
  }
  return c;
}

const char* kCases[] = {"face_x", "face_x_damped", "corner_skew", "corner_skew_damped", "edge_m3", "regular"};

// With pml_3d.f's own quadrature constants the five matrices are OpenSees' to rounding (the
// Fortran's sums in another association order), for faces, edges and corners, m = 2 (27 points) and
// m = 3 (64 points), with and without Rayleigh damping.
TEST(Pml3d, MatricesAreOpenSees) {
  for (const char* name : kCases) {
    SCOPED_TRACE(name);
    RefCase c = load(name);
    c.p.quadrature = 1;
    const Matrices m = form(c.p, c.d, c.xe);
    // Each matrix against the largest entry of its own row block (the displacement rows carry rho,
    // the stress rows the compliance: 1e-9 of them).
    const Mat72* mine[5] = {&m.M, &m.C, &m.K, &m.G, &m.H};
    const Mat72* ref[5] = {&c.ref.M, &c.ref.C, &c.ref.K, &c.ref.G, &c.ref.H};
    for (int k = 0; k < 5; ++k) {
      double worst = 0.0;
      for (int block = 0; block < 2; ++block) {
        double scale = 0.0, diff = 0.0;
        for (int i = 0; i < 72; ++i) {
          if ((i % 9 < 3) != (block == 0)) continue;
          for (int j = 0; j < 72; ++j) {
            scale = std::max(scale, std::fabs((*ref[k])[i][j]));
            diff = std::max(diff, std::fabs((*mine[k])[i][j] - (*ref[k])[i][j]));
          }
        }
        if (scale > 0.0) worst = std::max(worst, diff / scale);
        else EXPECT_EQ(diff, 0.0);
      }
      EXPECT_LT(worst, 1e-13) << "matrix " << "MCKGH"[k];
    }
  }
}

// The exact Gauss-Legendre constants (FemoraX's default) move the matrices by the single-precision
// points' and truncated weights' size only; with m = 3 FemoraX integrates with 64 points where
// OpenSees takes 27 (its 64-point rule is never filled): 0.3 % of the stiffness here.
TEST(Pml3d, ExactQuadratureIsCloseToOpenSees) {
  for (const char* name : kCases) {
    SCOPED_TRACE(name);
    RefCase c = load(name);
    c.p.quadrature = 0;
    const Matrices m = form(c.p, c.d, c.xe);
    const double tol = c.p.m >= 3.0 ? 1e-2 : 1e-6;
    EXPECT_LT(rel_diff(m.K, c.ref.K), tol);
    EXPECT_LT(rel_diff(m.M, c.ref.M), tol);
    EXPECT_LT(rel_diff(m.G, c.ref.G), tol);
    if (c.p.m >= 3.0) {
      EXPECT_GT(rel_diff(m.K, c.ref.K), 1e-4);
    }
  }
}

// The matrix-free combination (combine, combine_diagonal, operator_apply) is the matrices'.
TEST(Pml3d, MatrixFreeEqualsTheMatrices) {
  for (const char* name : kCases) {
    SCOPED_TRACE(name);
    RefCase c = load(name);
    const Matrices m = form(c.p, c.d, c.xe);
    const double w[5] = {1.3, -0.7, 1.1, 0.9, 0.5};
    Mat72 y = zeros(), r = zeros();
    for (int j = 0; j < 72; ++j) {
      double x[72] = {}, out[72];
      x[j] = 1.0;
      Pml3d::Terms t;
      for (int k = 0; k < 5; ++k) {
        t.x[k] = x;
        t.w[k] = w[k];
      }
      Pml3d::combine(c.p, c.d, c.xe, t, 0, 1.0, 3, out);
      for (int i = 0; i < 72; ++i) {
        y[i][j] = out[i];
        r[i][j] = w[0] * m.M[i][j] + w[1] * m.C[i][j] + w[2] * m.K[i][j] + w[3] * m.G[i][j] + w[4] * m.H[i][j];
      }
    }
    EXPECT_LT(rel_diff(y, r), 1e-14);
    double dg[72];
    Pml3d::combine_diagonal(c.p, c.d, c.xe, w, false, 1.0, dg);
    for (int i = 0; i < 72; ++i) EXPECT_NEAR(dg[i], r[i][i], 1e-14 * max_abs(r));

    // The precomputed operators (what the kernels apply) give the same combination, consistent and
    // lumped, the same diagonals and the same lumped weights, to rounding.
    std::vector<double> pre(Pml3d::NPRECOMPUTED);
    Pml3d::precompute(c.p, c.xe, pre.data());
    const Strided<const double> pc{pre.data(), 1};
    for (const int lump : {0, Pml3d::kLumpAll}) {
      for (const double sflip : {1.0, -1.0}) {
        Mat72 a = zeros(), b = zeros();
        for (int j = 0; j < 72; ++j) {
          double x[72] = {}, out[72], outp[72];
          x[j] = 1.0;
          Pml3d::Terms t;
          for (int k = 0; k < 5; ++k) {
            t.x[k] = x;
            t.w[k] = w[k];
          }
          Pml3d::combine(c.p, c.d, c.xe, t, lump, sflip, 3, out);
          Pml3d::combine_pre(c.p, c.d, pc, t, lump, sflip, 3, outp);
          for (int i = 0; i < 72; ++i) {
            a[i][j] = out[i];
            b[i][j] = outp[i];
          }
        }
        EXPECT_LT(rel_diff(b, a), 1e-14);
      }
      double d1[72], d2[72];
      Pml3d::combine_diagonal(c.p, c.d, c.xe, w, lump != 0, 1.0, d1);
      Pml3d::combine_diagonal_pre(c.p, c.d, pc, w, lump != 0, 1.0, d2);
      for (int i = 0; i < 72; ++i) EXPECT_NEAR(d2[i], d1[i], 1e-14 * max_abs(r));
    }
    double W[4][8];
    Pml3d::lumped_weights(c.p, c.xe, W);
    for (int k = 0; k < 4; ++k)
      for (int a = 0; a < 8; ++a) EXPECT_EQ(pre[static_cast<std::size_t>(Pml3d::pre_w(k, a))], W[k][a]);
  }
}

// The element's own properties: without Rayleigh damping M, C, K and G are symmetric (Fathi et al.'s
// symmetric form); a rigid translation strains nothing (A^T u = 0); the lumped weights are the
// mass-like matrices' row sums.
TEST(Pml3d, SymmetryRigidMotionAndLumpedWeights) {
  RefCase c = load("corner_skew");
  const Matrices m = form(c.p, Rayleigh{}, c.xe);
  for (const Mat72* a : {&m.M, &m.C, &m.K, &m.G}) {
    double asym = 0.0;
    for (int i = 0; i < 72; ++i)
      for (int j = 0; j < 72; ++j) asym = std::max(asym, std::fabs((*a)[i][j] - (*a)[j][i]));
    EXPECT_LT(asym, 1e-13 * max_abs(*a));
  }
  for (int k = 0; k < 3; ++k) {
    double u[72] = {};
    for (int a = 0; a < 8; ++a) u[9 * a + k] = 1.0;
    for (const Mat72* a : {&m.C, &m.K, &m.G})
      for (int i = 0; i < 72; ++i) {
        if (i % 9 < 3) continue;  // the stress rows: A^T u
        double s = 0.0;
        for (int j = 0; j < 72; ++j) s += (*a)[i][j] * u[j];
        EXPECT_NEAR(s, 0.0, 1e-12 * max_abs(*a));
      }
  }
  double W[4][8];
  Pml3d::lumped_weights(c.p, c.xe, W);
  const double rho = c.p.mat.rho;
  for (int a = 0; a < 8; ++a) {
    double row = 0.0;
    for (int b = 0; b < 8; ++b) row += m.M[9 * a][9 * b];
    EXPECT_NEAR(rho * W[0][a], row, 1e-12 * row);
  }
}

// The Box mesh type: each element classified by its own centre (OPS_PML3DVISCOUS_Box). OpenSees
// computes the centre in a commented-out block, so its centre is the origin for every element
// (docs/deviations.md, "PML"); here a face, an edge and a corner element of a box centred at x = y = 0
// with its top at z = 0 get their own frames.
TEST(Pml3d, BoxFrameFollowsTheElementsCentre) {
  Pml3d::Params p{};
  p.meshType = 1;
  const double box[6] = {0.0, 0.0, 0.0, 20.0, 10.0, 8.0};  // XC YC ZC L W H
  for (int i = 0; i < 6; ++i) p.mesh[i] = box[i];
  auto at = [&](double cx, double cy, double cz) {
    double xe[8][3];
    for (int a = 0; a < 8; ++a) {
      xe[a][0] = cx + ((a == 1 || a == 2 || a == 5 || a == 6) ? 0.5 : -0.5);
      xe[a][1] = cy + ((a == 2 || a == 3 || a == 6 || a == 7) ? 0.5 : -0.5);
      xe[a][2] = cz + (a >= 4 ? 0.5 : -0.5);
    }
    return Pml3d::frame(p, xe);
  };
  const auto face = at(11.0, 0.0, -2.0);
  EXPECT_EQ(face.n[0], 1.0);
  EXPECT_EQ(face.n[1], 0.0);
  EXPECT_EQ(face.n[2], 0.0);
  EXPECT_EQ(face.xref[0], 10.0);
  const auto edge = at(-11.0, 0.0, -9.0);
  EXPECT_EQ(edge.n[0], -1.0);
  EXPECT_EQ(edge.n[2], -1.0);
  EXPECT_EQ(edge.xref[0], -10.0);
  EXPECT_EQ(edge.xref[2], -8.0);
  const auto corner = at(11.0, -6.0, -9.0);
  EXPECT_EQ(corner.n[0], 1.0);
  EXPECT_EQ(corner.n[1], -1.0);
  EXPECT_EQ(corner.n[2], -1.0);
  const auto inside = at(0.0, 0.0, -2.0);  // the regular domain: no stretching
  EXPECT_EQ(inside.n[0], 0.0);
  EXPECT_EQ(inside.n[1], 0.0);
  EXPECT_EQ(inside.n[2], 0.0);
}

}  // namespace
}  // namespace femorax
