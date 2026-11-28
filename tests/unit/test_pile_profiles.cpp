// The pile-soil connection judged by its profiles (asked by the user, 2026-11-27): the displacement,
// the bending moment and the shear along the whole pile, not only the peaks, for every way of joining a
// pile beam to soil bricks that do not follow it, against a fine model. Elastic soil, perfect bonding,
// static loads at the head (sideways, and axial). Host code with Eigen's direct solvers; nothing here
// runs the FemoraX solver (its spring is checked against these host forms in test_pile_run).
//
// The connections, each between the same Euler-Bernoulli pile and the same coarse bricks:
//   - spring:   FemoraX's measured spring (the table from the pile's bricks and one ring, banded) between
//               each pile node and its shadow (the soil's mean over the pile's surface near the node);
//   - mortar:   each pile node's six DOFs equal to its shadow's (the spring made infinitely stiff; the
//               kind of tie OpenSees' EmbeddedBeamInterface enforces, here exactly);
//   - rigid:    each pile node tied to the brick it stands in at the axis, rotations to half the curl
//               (FemoraX's embedded node with -rot);
//   - point(k): every point of the pile's surface tied to the soil at that point by springs of stiffness
//               k per area, normal and tangential (Turello's interaction surface; a large k is the
//               perfect bond enforced point by point, a small k an interface material), with n_around
//               points around and n_along points per segment.
// The reference: the whole box refined into small bricks of R / 2 near the pile, the pile's nodes every
// D / 4, its cross-sections tied to the small nodes inside it (the setup's fine model, the default tie
// rule; judged against a pile of solid elements in docs/design.md). The soil is uniform, so the same
// reference serves every coarse mesh, distorted or not.
//
// Per case and connection: the head, the largest moment, and the profile errors (the largest difference
// over the pile over the reference's largest value) of the displacement, the moment (at the nodes) and
// the shear (the mean over each segment), and the total variation of the shear profile over the
// reference's (a zig-zag makes it larger than 1). With FEMORAX_PILE_PROFILES set to a directory, every
// profile is written there as a CSV file.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "compile/embedded_beam_interface.hpp"
#include "compile/linear_constraints.hpp"
#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_table.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "physics/interfaces/pile_spring.hpp"

namespace {

using namespace femorax::compile;
using Sparse = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;
using Eigen::Index;

constexpr double R = 0.3, D = 2.0 * R, Es = 30.0e3, nus = 0.3, W = 7.2, Hbox = 9.6, Lp = 7.2;
constexpr double Gs = Es / (2.0 * (1.0 + nus));
constexpr double kRefSpacing = 0.25 * D;  // the reference pile's node spacing

// ---------------------------------------------------------------------------------------------
// The soil box: W x W x Hbox, bricks of size h, sides and base held; distorted: interior nodes moved by
// up to 0.12 h (smooth fields; the faces stay flat).
struct Mesh {
  double h = 1.0;
  std::vector<std::array<double, 3>> x;
  std::vector<BrickNodes> bricks;
  std::vector<Brick8> geo;
  std::vector<char> held;  // [node]
  std::vector<std::int32_t> held_list;
};
Mesh box(double h, bool distort) {
  Mesh m;
  m.h = h;
  const int nx = static_cast<int>(std::lround(W / h)), nz = static_cast<int>(std::lround(Hbox / h));
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= nx; ++j)
      for (int k = 0; k <= nz; ++k) {
        std::array<double, 3> p{h * i, h * j, h * k};
        const bool face = i == 0 || i == nx || j == 0 || j == nx || k == 0 || k == nz;
        if (distort && !face)
          p = {p[0] + 0.12 * h * std::sin(1.3 * k + 0.7 * j), p[1] - 0.10 * h * std::cos(1.1 * k + 0.9 * i), p[2] + 0.08 * h * std::sin(1.7 * i + 1.2 * j)};
        m.x.push_back(p);
        const bool held = i == 0 || i == nx || j == 0 || j == nx || k == 0;
        m.held.push_back(held ? 1 : 0);
        if (held) m.held_list.push_back(static_cast<std::int32_t>(m.x.size() - 1));
      }
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (nx + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < nx; ++j)
      for (int k = 0; k < nz; ++k)
        m.bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  m.geo.resize(m.bricks.size());
  for (std::size_t b = 0; b < m.geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) m.geo[b][a] = m.x[static_cast<std::size_t>(m.bricks[b][a])];
  return m;
}

std::vector<Point3> pile_nodes(double xp, double yp, double delta) {
  std::vector<Point3> p;
  const int ns = static_cast<int>(std::lround(Lp / delta));
  for (int i = 0; i <= ns; ++i) p.push_back({xp, yp, Hbox - Lp * i / ns});
  return p;
}

// ---------------------------------------------------------------------------------------------
// The pile: Euler-Bernoulli elements in the pile's frame (e[0] its axis from the head, e[1], e[2]
// lateral); local DOFs per node: u0, v (e1), w (e2), twist, rotations about e1 and e2.
struct Beam {
  double e[3][3];
  Eigen::MatrixXd Rm;                     // 12 x 12: local = Rm global
  Eigen::MatrixXd K;                      // global
  std::vector<Eigen::MatrixXd> elements;  // local end forces from global DOFs
};
Beam beam(const std::vector<Point3>& pile, double EA, double EI, double GJ) {
  Beam b;
  pile_frame(pile.front(), pile.back(), b.e);
  b.Rm = Eigen::MatrixXd::Zero(12, 12);
  for (int blk = 0; blk < 4; ++blk)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) b.Rm(3 * blk + i, 3 * blk + j) = b.e[i][j];
  const auto n = static_cast<Index>(6 * pile.size());
  b.K = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    const double h = std::abs(pile[sg + 1][2] - pile[sg][2]);
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(12, 12);
    k(0, 0) = k(6, 6) = EA / h;
    k(0, 6) = k(6, 0) = -EA / h;
    k(3, 3) = k(9, 9) = GJ / h;
    k(3, 9) = k(9, 3) = -GJ / h;
    const double bb[4][4] = {{12, 6 * h, -12, 6 * h}, {6 * h, 4 * h * h, -6 * h, 2 * h * h}, {-12, -6 * h, 12, -6 * h}, {6 * h, 2 * h * h, -6 * h, 4 * h * h}};
    const int iv[4] = {1, 5, 7, 11}, iw[4] = {2, 4, 8, 10};
    const double sw[4] = {1.0, -1.0, 1.0, -1.0};
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        k(iv[i], iv[j]) += EI / (h * h * h) * bb[i][j];
        k(iw[i], iw[j]) += EI / (h * h * h) * sw[i] * sw[j] * bb[i][j];
      }
    b.elements.push_back(k * b.Rm);
    b.K.block(static_cast<Index>(6 * sg), static_cast<Index>(6 * sg), 12, 12) += b.Rm.transpose() * k * b.Rm;
  }
  return b;
}

// The displacement of a point of the pile's surface (offset r from the axis, at s in its segment) from
// the segment's 12 global DOFs: the Euler-Bernoulli shape (cubic lateral deflection, the section
// turning with its slope, axial displacement and twist linear) plus the section's rotation times r.
// The same kinematics as the fine model's tie (pile_tie).
Eigen::Matrix<double, 3, 12> surface_kinematics(const Beam& b, double L, double s, const Point3& r) {
  const double H1 = 1 - 3 * s * s + 2 * s * s * s, H2 = L * (s - 2 * s * s + s * s * s), H3 = 3 * s * s - 2 * s * s * s, H4 = L * (-s * s + s * s * s);
  const double d1 = (-6 * s + 6 * s * s) / L, d2 = 1 - 4 * s + 3 * s * s, d3 = (6 * s - 6 * s * s) / L, d4 = -2 * s + 3 * s * s;
  // Local displacement of the axis point (u0, v, w) and the section's rotation (t0, t1, t2), 6 x 12.
  Eigen::Matrix<double, 6, 12> A = Eigen::Matrix<double, 6, 12>::Zero();
  A(0, 0) = 1 - s, A(0, 6) = s;                                          // u0
  A(1, 1) = H1, A(1, 5) = H2, A(1, 7) = H3, A(1, 11) = H4;               // v, v' = t2
  A(2, 2) = H1, A(2, 4) = -H2, A(2, 8) = H3, A(2, 10) = -H4;             // w, w' = -t1
  A(3, 3) = 1 - s, A(3, 9) = s;                                          // twist
  A(4, 2) = -d1, A(4, 4) = d2, A(4, 8) = -d3, A(4, 10) = d4;             // t1 = -w'
  A(5, 1) = d1, A(5, 5) = d2, A(5, 7) = d3, A(5, 11) = d4;               // t2 = v'
  double rl[3];
  for (int i = 0; i < 3; ++i) rl[i] = b.e[i][0] * r[0] + b.e[i][1] * r[1] + b.e[i][2] * r[2];
  // u + t x r in the local frame.
  Eigen::Matrix<double, 3, 6> C = Eigen::Matrix<double, 3, 6>::Zero();
  for (int i = 0; i < 3; ++i) C(i, i) = 1.0;
  C(0, 4) = rl[2], C(0, 5) = -rl[1];
  C(1, 3) = -rl[2], C(1, 5) = rl[0];
  C(2, 3) = rl[1], C(2, 4) = -rl[0];
  Eigen::Matrix3d Rt;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Rt(i, j) = b.e[j][i];  // global = Rt local
  return Rt * C * A * b.Rm;
}

// ---------------------------------------------------------------------------------------------
// The soil's stiffness on its free DOFs (the held nodes left out), from the element's own physics.
struct Soil {
  std::vector<Index> dof;  // [3 node + d]: free index or -1
  Index n = 0;
  Sparse K;
  std::shared_ptr<Eigen::SimplicialLDLT<Sparse>> ldlt;  // of K, once per mesh
};
template <class Element>
void add_element(const Mesh& m, const BrickNodes& b, std::vector<Triplet>& out, const std::vector<Index>& dof) {
  typename Element::Params p{};
  p.mat.E = Es;
  p.mat.v = nus;
  p.mat.rho = 0.0;
  double xe[8][3], u[24] = {}, v[24] = {}, fe[24], Ke[24][24];
  for (std::size_t a = 0; a < 8; ++a)
    for (std::size_t k = 0; k < 3; ++k) xe[a][k] = m.x[static_cast<std::size_t>(b[a])][k];
  Element::template compute<true>(p, femorax::Rayleigh{}, xe, u, v, {}, {}, fe, Ke);
  for (int i = 0; i < 24; ++i) {
    const Index gi = dof[static_cast<std::size_t>(3 * b[static_cast<std::size_t>(i / 3)] + i % 3)];
    if (gi < 0) continue;
    for (int j = 0; j < 24; ++j) {
      const Index gj = dof[static_cast<std::size_t>(3 * b[static_cast<std::size_t>(j / 3)] + j % 3)];
      if (gj >= 0) out.emplace_back(gi, gj, Ke[i][j]);
    }
  }
}
Soil soil(const Mesh& m, PileSoilElement element) {
  Soil s;
  s.dof.assign(3 * m.x.size(), -1);
  for (std::size_t q = 0; q < m.x.size(); ++q)
    if (!m.held[q])
      for (std::size_t d = 0; d < 3; ++d) s.dof[3 * q + d] = s.n++;
  std::vector<Triplet> t;
  for (const auto& b : m.bricks) {
    if (element == PileSoilElement::SSPbrick) add_element<femorax::SSPbrick<femorax::ElasticIsotropic>>(m, b, t, s.dof);
    else add_element<femorax::StdBrick<femorax::ElasticIsotropic>>(m, b, t, s.dof);
  }
  s.K.resize(s.n, s.n);
  s.K.setFromTriplets(t.begin(), t.end());
  s.ldlt = std::make_shared<Eigen::SimplicialLDLT<Sparse>>(s.K);
  EXPECT_EQ(s.ldlt->info(), Eigen::Success);
  return s;
}

// ---------------------------------------------------------------------------------------------
// The connections. Each gives the soil and interface as the pile sees them: either a stiffness S on the
// pile's DOFs (spring, point), or a map P from the soil's free DOFs to the pile's DOFs (mortar, rigid:
// the pile's DOFs are eliminated, q = P u).
struct Connection {
  std::string name;
  bool eliminated = false;
  Eigen::MatrixXd S;  // 6 n x 6 n: the soil and interface's stiffness on the pile's DOFs
  Eigen::MatrixXd F;  // eliminated ties: P K^-1 P^T (may be singular: the pile then solves (I + F Kb) q = F f)
};

Sparse rows_to_sparse(const std::vector<std::vector<std::pair<Index, double>>>& rows, Index cols) {
  std::vector<Triplet> t;
  for (std::size_t r = 0; r < rows.size(); ++r)
    for (const auto& [c, w] : rows[r]) t.emplace_back(static_cast<Index>(r), c, w);
  Sparse P(static_cast<Index>(rows.size()), cols);
  P.setFromTriplets(t.begin(), t.end());
  return P;
}

Connection mortar(const Mesh& m, const Soil& s, const std::vector<Point3>& pile, int n_around = 12, int n_along = 3) {
  auto pts = pile_surface_points(pile, R, n_around, n_along);
  locate_surface_points(BrickSearch(m.geo), pts);
  const auto shadows = pile_shadows(pile, R, pts, m.bricks);
  std::vector<std::vector<std::pair<Index, double>>> rows(6 * pile.size());
  for (const auto& sh : shadows)
    for (std::size_t r = 0; r < 6; ++r)
      for (const auto& t : sh.rows[r]) {
        const Index c = s.dof[static_cast<std::size_t>(3 * t.brick_node + t.dir)];
        if (c >= 0) rows[6 * static_cast<std::size_t>(sh.node) + r].push_back({c, t.weight});
      }
  Connection c;
  c.name = "mortar";
  c.eliminated = true;
  const Sparse P = rows_to_sparse(rows, s.n);
  c.F = P * s.ldlt->solve(Eigen::MatrixXd(P.transpose()));
  return c;
}

Connection rigid(const Mesh& m, const Soil& s, const std::vector<Point3>& pile) {
  const BrickSearch search(m.geo);
  std::vector<std::vector<std::pair<Index, double>>> rows(6 * pile.size());
  const auto base = static_cast<std::int32_t>(3 * m.x.size());
  for (std::size_t a = 0; a < pile.size(); ++a) {
    Point3 xi;
    std::array<double, 8> N;
    // A node on a brick face: nudge it into the brick below (the pile's head on the ground surface).
    Point3 xa = pile[a];
    if (a == 0) xa[2] -= 1e-9;
    const auto b = search.locate(xa, xi, N);
    if (b < 0) continue;
    std::int32_t host[8];
    double xe[8][3];
    for (std::size_t q = 0; q < 8; ++q) {
      host[q] = 3 * m.bricks[static_cast<std::size_t>(b)][q];
      for (std::size_t k = 0; k < 3; ++k) xe[q][k] = m.geo[static_cast<std::size_t>(b)][q][k];
    }
    std::vector<LinearConstraint> out;
    const std::int32_t c0 = base + static_cast<std::int32_t>(6 * a);
    embedded_in_hex8(host, xe, c0, xa, true, out, "");
    for (const auto& lc : out)
      for (const auto& [dof, w] : lc.terms) {
        const Index col = s.dof[static_cast<std::size_t>(dof)];
        if (col >= 0) rows[6 * a + static_cast<std::size_t>(lc.dof - c0)].push_back({col, w});
      }
  }
  Connection c;
  c.name = "rigid";
  c.eliminated = true;
  const Sparse P = rows_to_sparse(rows, s.n);
  c.F = P * s.ldlt->solve(Eigen::MatrixXd(P.transpose()));
  return c;
}

// The pile seen through a stiffness on the soil's side: S = Kqq - Kqu Kuu^-1 Kuq.
Eigen::MatrixXd schur(const Soil& s, const std::vector<Triplet>& kuu_extra, const Eigen::MatrixXd& Kqq, const Eigen::MatrixXd& Kqu) {
  Sparse Kuu = s.K;
  Sparse extra(s.n, s.n);
  extra.setFromTriplets(kuu_extra.begin(), kuu_extra.end());
  Kuu += extra;
  Eigen::SimplicialLDLT<Sparse> ldlt(Kuu);
  EXPECT_EQ(ldlt.info(), Eigen::Success);
  const Eigen::MatrixXd X = ldlt.solve(Eigen::MatrixXd(Kqu.transpose()));
  return Kqq - Kqu * X;
}

// Turello's interaction surface: n_around x n_along points per segment, springs kn (normal) and kt
// (tangential) per area between the pile's surface and the soil at the point. The whole system: the
// pile's block Kqq, the coupling Kqu and the soil's extra stiffness (added to the soil's own).
struct PointSystem {
  Eigen::MatrixXd Kqq, Kqu;
  std::vector<Triplet> kuu;
  std::vector<Eigen::Matrix<double, 3, 12>> H;  // per point: the pile's surface displacement
  std::vector<std::size_t> seg;
  std::vector<std::array<Index, 24>> nd;        // per point: the soil DOFs of its brick
  std::vector<std::array<double, 8>> N;
};
PointSystem point_system(const Mesh& m, const Soil& s, const std::vector<Point3>& pile, const Beam& b, double kn, double kt, int n_around, int n_along) {
  std::vector<PileSurfacePoint> pts;
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    const double L = std::abs(pile[sg + 1][2] - pile[sg][2]);
    for (int i = 0; i < n_along; ++i)
      for (int j = 0; j < n_around; ++j) {
        PileSurfacePoint p;
        p.segment = static_cast<std::int32_t>(sg);
        p.s = (i + 0.5) / n_along;
        p.theta = 2.0 * M_PI * (j + 0.5) / n_around;
        for (int q = 0; q < 3; ++q) {
          p.r[q] = R * (std::cos(p.theta) * b.e[1][q] + std::sin(p.theta) * b.e[2][q]);
          p.x[q] = pile[sg][q] + p.s * (pile[sg + 1][q] - pile[sg][q]) + p.r[q];
        }
        p.weight = 2.0 * M_PI * R * L / (n_around * n_along);
        pts.push_back(p);
      }
  }
  locate_surface_points(BrickSearch(m.geo), pts);
  const auto n = static_cast<Index>(6 * pile.size());
  PointSystem ps;
  ps.Kqq = Eigen::MatrixXd::Zero(n, n);
  ps.Kqu = Eigen::MatrixXd::Zero(n, s.n);
  auto& Kqq = ps.Kqq;
  auto& Kqu = ps.Kqu;
  auto& kuu = ps.kuu;
  for (const auto& p : pts) {
    if (p.brick < 0) continue;
    const auto sg = static_cast<std::size_t>(p.segment);
    const double L = std::abs(pile[sg + 1][2] - pile[sg][2]);
    const Eigen::Matrix<double, 3, 12> H = surface_kinematics(b, L, p.s, p.r);
    Eigen::Vector3d nr(p.r[0] / R, p.r[1] / R, p.r[2] / R);
    const Eigen::Matrix3d k = p.weight * (kn * nr * nr.transpose() + kt * (Eigen::Matrix3d::Identity() - nr * nr.transpose()));
    Kqq.block(static_cast<Index>(6 * sg), static_cast<Index>(6 * sg), 12, 12) += H.transpose() * k * H;
    std::array<Index, 24> nd;
    const auto& br = m.bricks[static_cast<std::size_t>(p.brick)];
    for (std::size_t a = 0; a < 8; ++a)
      for (std::size_t d = 0; d < 3; ++d) nd[3 * a + d] = s.dof[3 * static_cast<std::size_t>(br[a]) + d];
    // N (3 x 24) u = soil displacement at the point.
    for (std::size_t a = 0; a < 8; ++a)
      for (std::size_t d = 0; d < 3; ++d) {
        const Index ca = nd[3 * a + d];
        if (ca < 0) continue;
        // column of N: N_a e_d
        const Eigen::Vector3d col = p.N[a] * k.col(static_cast<Index>(d));
        Kqu.block(static_cast<Index>(6 * sg), ca, 12, 1) -= H.transpose() * col;
        for (std::size_t a2 = 0; a2 < 8; ++a2)
          for (std::size_t d2 = 0; d2 < 3; ++d2) {
            const Index cb = nd[3 * a2 + d2];
            if (cb >= 0) kuu.emplace_back(ca, cb, p.N[a] * p.N[a2] * k(static_cast<Index>(d), static_cast<Index>(d2)));
          }
      }
    ps.H.push_back(H);
    ps.seg.push_back(sg);
    ps.nd.push_back(nd);
    ps.N.push_back(p.N);
  }
  return ps;
}
Connection point(const Mesh& m, const Soil& s, const std::vector<Point3>& pile, const Beam& b, double kn, double kt, int n_around, int n_along) {
  const PointSystem ps = point_system(m, s, pile, b, kn, kt, n_around, n_along);
  Connection c;
  c.S = schur(s, ps.kuu, ps.Kqq, ps.Kqu);
  char name[64];
  std::snprintf(name, sizeof name, "point kR/G=%.0e %dx%d", kn * R / Gs, n_around, n_along);
  c.name = name;
  return c;
}

// OpenSees' mortar tie (EmbeddedBeamInterfaceL / P, its exact limit): for every pile DOF, the integral
// over the pile's surface of the gap weighted by that DOF's own surface shape is zero,
// sum_p w H^T (N u - H q) = 0, so q = (sum w H^T H)^-1 (sum w H^T N) u: the pile's DOFs eliminated.
// n_around x n_along points per segment (OpenSees' default: 8 x 10 per beam element).
Connection mortar_opensees(const Mesh& m, const Soil& s, const std::vector<Point3>& pile, const Beam& b, int n_around, int n_along) {
  const PointSystem ps = point_system(m, s, pile, b, 1.0, 1.0, n_around, n_along);
  const Eigen::MatrixXd P = ps.Kqq.ldlt().solve(-ps.Kqu);
  Connection c;
  c.name = "mortar OpenSees";
  c.eliminated = true;
  c.F = P * s.ldlt->solve(Eigen::MatrixXd(P.transpose()));
  return c;
}

// OpenSees' EmbeddedBeamInterfaceP as ported (compile/embedded_beam_interface.hpp: OpenSees' points, nP x nL
// per beam element, and its matrices A, B), as a penalty eps on the conditions G = A^T u_s - B^T u_b: the
// soil gets eps A A^T, the pile eps B B^T, the coupling -eps B A^T. `reduced`: the three force conditions and
// the twist per node only (the two tilt conditions left out; docs/design.md, "The pile interface"). eps is
// `stiff` times the soil's largest diagonal over eps A A^T's, so 1e6 and more is the exact limit.
Connection ebip(const Mesh& m, const Soil& s, const std::vector<Point3>& pile, bool reduced, double stiff, int nP = 8, int nL = 10) {
  std::vector<EbipBeam> beams;
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    EbipBeam eb;
    eb.tag = static_cast<std::int32_t>(sg);
    eb.node_i = static_cast<std::int32_t>(sg);
    eb.node_j = static_cast<std::int32_t>(sg + 1);
    eb.xi = pile[sg];
    eb.xj = pile[sg + 1];
    eb.transf.vecxz[0] = 1.0;  // the pile is vertical
    beams.push_back(eb);
  }
  std::vector<EbipBrick> bricks(m.bricks.size());
  for (std::size_t b = 0; b < bricks.size(); ++b) {
    bricks[b].tag = static_cast<std::int32_t>(b);
    for (std::size_t a = 0; a < 8; ++a) {
      bricks[b].nodes[a] = m.bricks[b][a];
      bricks[b].x[a] = m.geo[b][a];
    }
  }
  EbipOptions o;
  o.radius = R;
  o.nP = nP;
  o.nL = nL;
  const EmbeddedBeamInterface e = embedded_beam_interface(beams, bricks, o);
  const Index ns = e.num_solid_dofs(), nb = e.num_beam_dofs(), nq = static_cast<Index>(6 * pile.size());
  EXPECT_EQ(e.beam_nodes.size(), pile.size());
  // The conditions kept: T (nb x nc), multipliers = T * kept values.
  Eigen::MatrixXd T;
  if (!reduced) {
    T = Eigen::MatrixXd::Identity(nb, nb);
  } else {
    const Index nn = nb / 6;
    T = Eigen::MatrixXd::Zero(nb, 4 * nn);
    for (Index k = 0; k < nn; ++k) {
      for (Index d = 0; d < 3; ++d) T(6 * k + d, 4 * k + d) = 1.0;
      for (Index d = 0; d < 3; ++d) T(6 * k + 3 + d, 4 * k + 3) = e.R[0][d];  // the twist about the pile's axis
    }
  }
  const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A0(e.A.data(), ns, nb), B0(e.B.data(), nb, nb);
  const Eigen::MatrixXd A = A0 * T, B = B0 * T;
  // Soil rows -> the soil's free DOFs (held DOFs dropped); eps A A^T on the interface's own soil DOFs only.
  std::vector<Index> col(static_cast<std::size_t>(ns), -1);
  for (std::size_t i = 0; i < e.solid_nodes.size(); ++i)
    for (std::size_t d = 0; d < 3; ++d) col[3 * i + d] = s.dof[3 * static_cast<std::size_t>(e.solid_nodes[i]) + d];
  const Eigen::MatrixXd AAt = A * A.transpose();
  double kmax = 0.0, amax = 0.0;
  for (Index i = 0; i < s.n; ++i) kmax = std::max(kmax, s.K.coeff(i, i));
  for (Index i = 0; i < ns; ++i)
    if (col[static_cast<std::size_t>(i)] >= 0) amax = std::max(amax, AAt(i, i));
  const double eps = stiff * kmax / amax;
  std::vector<Triplet> kuu;
  Eigen::MatrixXd Kqu = Eigen::MatrixXd::Zero(nq, s.n);
  const Eigen::MatrixXd BAt = B * A.transpose();
  for (Index i = 0; i < ns; ++i) {
    const Index ci = col[static_cast<std::size_t>(i)];
    if (ci < 0) continue;
    Kqu.col(ci) += -eps * BAt.col(i);
    for (Index j = 0; j < ns; ++j) {
      const Index cj = col[static_cast<std::size_t>(j)];
      if (cj >= 0 && AAt(i, j) != 0.0) kuu.emplace_back(ci, cj, eps * AAt(i, j));
    }
  }
  Connection c;
  c.S = schur(s, kuu, eps * B * B.transpose(), Kqu);
  EXPECT_EQ(c.S.rows(), nq);
  char name[96];
  std::snprintf(name, sizeof name, "OpenSees EBIP%s, eps %.0e", reduced ? " reduced" : "", stiff);
  c.name = name;
  return c;
}

// FemoraX's measured spring: the table from the pile's patch (its bricks and one ring), cut to the
// run-time band (band < 0: the whole table), in series with the coarse soil seen through the shadows.
Connection spring(const Mesh& m, const std::vector<Point3>& pile, PileSoilElement element, int band, int n_around = 12, int n_along = 3) {
  const std::size_t nn = pile.size();
  const auto n = static_cast<Index>(6 * nn);
  auto pts = pile_surface_points(pile, R, n_around, n_along);
  locate_surface_points(BrickSearch(m.geo), pts);
  const auto shadows = pile_shadows(pile, R, pts, m.bricks);
  std::vector<std::int32_t> seed, all(m.bricks.size());
  for (const auto& p : pts)
    if (p.brick >= 0) seed.push_back(p.brick);
  for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
  const auto patch = patch_bricks(m.bricks, seed, 1);
  std::vector<BrickNodes> pb;
  for (const auto b : patch) pb.push_back(m.bricks[static_cast<std::size_t>(b)]);
  const auto sheets = brick_sheets(pb);
  PatchCutOptions opt;
  opt.h_near = 0.5 * R;
  opt.h_along = std::abs(pile[1][2] - pile[0][2]);
  if (const char* g = std::getenv("FEMORAX_PILE_PROFILE_GROWTH")) opt.growth = std::atof(g);  // the patch's far field (default 0.5)
  auto r = refine_patch(m.x, m.bricks, patch, sheets, patch_cuts(m.x, m.bricks, patch, sheets, pile, R, pts, opt));
  for (std::size_t q = 0; q < r.x.size(); ++q)
    if (r.x[q][0] < 1e-9 || r.x[q][0] > W - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > W - 1e-9 || r.x[q][2] < 1e-9) r.on_cut[q] = 1;
  const std::vector<double> E(patch.size(), Es), nu(patch.size(), nus), Eall(all.size(), Es), nuall(all.size(), nus);
  const auto fine = pile_fine_flexibility(r, E, nu, pile, R, pile_small_brick(R, opt.h_near));
  const auto coarse = pile_coarse_flexibility(m.x, m.bricks, patch, E, nu, held_mesh_nodes(r), shadows, nn, element);
  const char* ff = std::getenv("FEMORAX_PILE_PROFILE_FLOOR");
  if (band == -2) {  // the setup's rule: about one brick along the pile
    band = static_cast<int>(std::ceil(m.h / std::abs(pile[1][2] - pile[0][2]) - 1e-9));
    band = std::min(std::max(band, femorax::kPileBand), femorax::kPileMaxBand);
  }
  PileSpringTable table = pile_spring_table(fine, coarse, nn, band, ff ? std::atof(ff) : -1.0);
  if (std::getenv("FEMORAX_PILE_PROFILE_FLOORED_BAND") && table.floored > 0 && band >= 0 && band < std::atoi(std::getenv("FEMORAX_PILE_PROFILE_FLOORED_BAND"))) {
    band = std::atoi(std::getenv("FEMORAX_PILE_PROFILE_FLOORED_BAND"));
    table = pile_spring_table(fine, coarse, nn, band, ff ? std::atof(ff) : -1.0);
  }
  Eigen::MatrixXd K(n, n);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) K(i, j) = table.K[static_cast<std::size_t>(i * n + j)];
  const auto fc = pile_coarse_flexibility(m.x, m.bricks, all, Eall, nuall, m.held_list, shadows, nn, element);
  const Eigen::MatrixXd Fc = Eigen::Map<const Eigen::MatrixXd>(fc.data(), n, n);
  Connection c;
  c.name = band < 0 ? "spring, whole table" : "spring";
  if (band != femorax::kPileBand && band >= 0) c.name += ", band " + std::to_string(band);
  if (table.floored > 0) c.name += " (floored " + std::to_string(table.floored) + ")";
  c.S = (Fc + K.inverse()).inverse();
  return c;
}

// ---------------------------------------------------------------------------------------------
// A solve: the pile's DOFs under a head load (lateral: a force along x; otherwise a force along -z).
Eigen::VectorXd solve(const Connection& c, const Beam& b, bool lateral, double force) {
  const auto n = b.K.rows();
  Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
  if (lateral) f(0) = force;
  else f(2) = -force;
  if (!c.eliminated) return (b.K + c.S).ldlt().solve(f);
  // q = P u with (K + P^T Kb P) u = P^T f: q = F (f - Kb q).
  return (Eigen::MatrixXd::Identity(n, n) + c.F * b.K).partialPivLu().solve(c.F * f);
}

// ---------------------------------------------------------------------------------------------
// Profiles along the pile: the displacement and the moment at the nodes, the shear in each segment
// (lateral: x displacement, moment about y, shear along x; axial: z displacement, axial force).
struct Profile {
  std::vector<double> z, u, M;  // at the nodes
  std::vector<double> zs, V;    // at the segments' middles
};
Profile profile(const std::vector<Point3>& pile, const Beam& b, const Eigen::VectorXd& q, bool lateral) {
  Profile p;
  const std::size_t nn = pile.size();
  std::vector<double> msum(nn, 0.0);
  std::vector<int> mcount(nn, 0);
  for (std::size_t sg = 0; sg + 1 < nn; ++sg) {
    const Eigen::VectorXd f = b.elements[sg] * q.segment(static_cast<Index>(6 * sg), 12);
    // Global components of the end forces and moments (forces on the element).
    Eigen::Vector3d Fi, Mi, Mj;
    for (int k = 0; k < 3; ++k) {
      Fi(k) = b.e[0][k] * f(0) + b.e[1][k] * f(1) + b.e[2][k] * f(2);
      Mi(k) = b.e[0][k] * f(3) + b.e[1][k] * f(4) + b.e[2][k] * f(5);
      Mj(k) = b.e[0][k] * f(9) + b.e[1][k] * f(10) + b.e[2][k] * f(11);
    }
    if (lateral) {
      msum[sg] += -Mi(1);  // the section's moment: minus the force on the element below the node
      mcount[sg]++;
      msum[sg + 1] += Mj(1);
      mcount[sg + 1]++;
      p.V.push_back(-Fi(0));
    } else {
      p.V.push_back(-Fi(2));  // the axial force
    }
    p.zs.push_back(0.5 * (pile[sg][2] + pile[sg + 1][2]));
  }
  for (std::size_t a = 0; a < nn; ++a) {
    p.z.push_back(Hbox - pile[a][2]);
    p.u.push_back(q(static_cast<Index>(6 * a + (lateral ? 0 : 2))));
    p.M.push_back(mcount[a] ? msum[a] / mcount[a] : 0.0);
  }
  for (auto& z : p.zs) z = Hbox - z;
  return p;
}

// The reference sampled at a coarser pile's nodes and segments (the reference's spacing divides it).
Profile sample(const Profile& ref, std::size_t stride) {
  Profile p;
  for (std::size_t a = 0; a < ref.z.size(); a += stride) {
    p.z.push_back(ref.z[a]);
    p.u.push_back(ref.u[a]);
    p.M.push_back(ref.M[a]);
  }
  for (std::size_t s0 = 0; s0 + stride <= ref.V.size(); s0 += stride) {
    double v = 0.0, z = 0.0;
    for (std::size_t k = 0; k < stride; ++k) {
      v += ref.V[s0 + k];
      z += ref.zs[s0 + k];
    }
    p.V.push_back(v / stride);
    p.zs.push_back(z / stride);
  }
  return p;
}

double peak(const std::vector<double>& v) {
  double m = 0.0;
  for (const double x : v) m = std::max(m, std::abs(x));
  return m;
}
double error(const std::vector<double>& a, const std::vector<double>& r) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size() && i < r.size(); ++i) m = std::max(m, std::abs(a[i] - r[i]));
  return m / peak(r);
}
double variation(const std::vector<double>& v) {
  double t = 0.0;
  for (std::size_t i = 1; i < v.size(); ++i) t += std::abs(v[i] - v[i - 1]);
  return t;
}

struct Summary {
  double head = 0.0, moment = 0.0, eu = 0.0, eM = 0.0, eV = 0.0, tvV = 0.0;
};
Summary compare(const Profile& p, const Profile& r, bool lateral) {
  Summary s;
  s.head = p.u[0] / r.u[0];
  s.moment = lateral ? peak(p.M) / peak(r.M) : peak(p.V) / peak(r.V);
  s.eu = error(p.u, r.u);
  s.eM = lateral ? error(p.M, r.M) : 0.0;
  s.eV = error(p.V, r.V);
  s.tvV = variation(p.V) / variation(r.V);
  return s;
}

void write_csv(const std::string& tag, const Profile& p, const Profile& r) {
  const char* dir = std::getenv("FEMORAX_PILE_PROFILES");
  if (!dir) return;
  std::string name = tag;
  for (auto& ch : name)
    if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '.') ch = '_';
  std::ofstream out(std::string(dir) + "/" + name + ".csv");
  out << "kind,depth,value,reference\n";
  for (std::size_t i = 0; i < p.z.size(); ++i) out << "u," << p.z[i] << "," << p.u[i] << "," << r.u[i] << "\n";
  for (std::size_t i = 0; i < p.z.size(); ++i) out << "M," << p.z[i] << "," << p.M[i] << "," << r.M[i] << "\n";
  for (std::size_t i = 0; i < p.zs.size(); ++i) out << "V," << p.zs[i] << "," << p.V[i] << "," << r.V[i] << "\n";
}

// The reference's soil flexibility on its pile (nodes every D / 4), for a pile at (xp, yp).
Eigen::MatrixXd reference_flexibility(double xp, double yp, std::vector<Point3>& pile) {
  const Mesh m = box(0.6, false);
  pile = pile_nodes(xp, yp, kRefSpacing);
  auto pts = pile_surface_points(pile, R, 12, 3);
  locate_surface_points(BrickSearch(m.geo), pts);
  std::vector<std::int32_t> all(m.bricks.size());
  for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
  const auto sheets = brick_sheets(m.bricks);
  PatchCutOptions opt;
  opt.h_near = 0.5 * R;
  opt.h_along = kRefSpacing;
  auto r = refine_patch(m.x, m.bricks, all, sheets, patch_cuts(m.x, m.bricks, all, sheets, pile, R, pts, opt));
  for (std::size_t q = 0; q < r.x.size(); ++q)
    r.on_cut[q] = r.x[q][0] < 1e-9 || r.x[q][0] > W - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > W - 1e-9 || r.x[q][2] < 1e-9;
  const std::vector<double> E(all.size(), Es), nu(all.size(), nus);
  const auto n = static_cast<Index>(6 * pile.size());
  const auto F = pile_fine_flexibility(r, E, nu, pile, R, pile_small_brick(R, opt.h_near));
  std::printf("[profiles] the reference at (%.2f, %.2f): %zu small bricks, %zu pile nodes\n", xp, yp, r.bricks.size(), pile.size());
  std::fflush(stdout);
  return Eigen::Map<const Eigen::MatrixXd>(F.data(), n, n);
}

void print(const char* what, const std::string& name, const Summary& s) {
  std::printf("[profiles] %-44s %-32s head %.3f  max M %.3f  | profile errors: u %.3f  M %.3f  V %.3f  | V variation %.2f\n", what, name.c_str(), s.head,
              s.moment, s.eu, s.eM, s.eV, s.tvV);
  std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------
// Quick checks of the connections on a small mesh: the point connection's pile surface follows the soil
// more closely as its springs stiffen (the gap at the points over the head's displacement falls with
// k), its condensed stiffness S gives the same pile as the whole system, and the mortar tie's pile nodes
// equal their shadows by construction while its head moves less than the spring's (an infinite spring).
TEST(PileProfiles, TheConnectionsOnASmallMesh) {
  const Mesh m = box(1.2, false);
  const Soil s = soil(m, PileSoilElement::StdBrick);
  const auto pile = pile_nodes(3.31, 3.46, 0.6);
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0, Ep = 30.0e6;
  const Beam b = beam(pile, Ep * A, Ep * I, Ep / 2.4 * 2.0 * I);
  std::vector<double> gaps;
  for (const double kRG : {1e2, 1e4, 1e6}) {
    const double k = kRG * Gs / R;
    const PointSystem ps = point_system(m, s, pile, b, k, k, 8, 4);
    Connection c;
    c.S = schur(s, ps.kuu, ps.Kqq, ps.Kqu);
    const Eigen::VectorXd q = solve(c, b, true, 10.0);
    // The whole system [Kb + Kqq, Kqu; Kuq, K + kuu] solved directly: the same pile.
    Sparse Kuu = s.K, extra(s.n, s.n);
    extra.setFromTriplets(ps.kuu.begin(), ps.kuu.end());
    Kuu += extra;
    const Eigen::SimplicialLDLT<Sparse> ldlt(Kuu);
    const Eigen::VectorXd u = ldlt.solve(-(ps.Kqu.transpose() * q));
    const Eigen::VectorXd res = (b.K + ps.Kqq) * q + ps.Kqu * u;
    EXPECT_LT(std::abs(res(0) - 10.0), 1e-6 * 10.0) << kRG;
    for (Index i = 1; i < res.size(); ++i) EXPECT_LT(std::abs(res(i)), 1e-6 * 10.0) << kRG << " " << i;
    double gap = 0.0;
    for (std::size_t pt = 0; pt < ps.H.size(); ++pt) {
      const Eigen::Vector3d up = ps.H[pt] * q.segment(static_cast<Index>(6 * ps.seg[pt]), 12);
      Eigen::Vector3d us = Eigen::Vector3d::Zero();
      for (std::size_t a = 0; a < 8; ++a)
        for (std::size_t d = 0; d < 3; ++d) {
          const Index c2 = ps.nd[pt][3 * a + d];
          if (c2 >= 0) us(static_cast<Index>(d)) += ps.N[pt][a] * u(c2);
        }
      gap = std::max(gap, (up - us).norm());
    }
    gaps.push_back(gap / std::abs(q(0)));
  }
  std::printf("[profiles] point connection, the largest gap at a point over the head's displacement: k R / G 1e2 %.2e, 1e4 %.2e, 1e6 %.2e\n", gaps[0], gaps[1],
              gaps[2]);
  EXPECT_LT(gaps[1], 0.1 * gaps[0]);
  EXPECT_LT(gaps[2], 0.1 * gaps[1]);
  Connection mo = mortar(m, s, pile);
  Connection sp = spring(m, pile, PileSoilElement::StdBrick, femorax::kPileBand);
  const Eigen::VectorXd qm = solve(mo, b, true, 10.0), qs = solve(sp, b, true, 10.0);
  EXPECT_TRUE(qm.allFinite());
  EXPECT_LT(qm(0), qs(0));
  EXPECT_GT(qm(0), 0.0);
}

// The sweep (release build): two pile positions, coarse bricks of h / D = 0.5, 1, 2, 4, straight and
// distorted, two pile stiffnesses, two node spacings, lateral and axial head loads. Environment
// (to split the sweep over processes): FEMORAX_PILE_PROFILE_POS (0 or 1), FEMORAX_PILE_PROFILE_H (one
// h / D), FEMORAX_PILE_PROFILE_ELEMENT ("ssp" for SSPbrick as the coarse bricks).
std::vector<double> env_list(const char* name, std::vector<double> dflt) {
  const char* v = std::getenv(name);
  if (!v) return dflt;
  return {std::atof(v)};
}
TEST(PileProfiles, DISABLED_TheConnectionsAlongThePile) {
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
  const double Eps[2] = {30.0e6, 3.0e6};
  const PileSoilElement element = std::getenv("FEMORAX_PILE_PROFILE_ELEMENT") && std::string(std::getenv("FEMORAX_PILE_PROFILE_ELEMENT")) == "ssp"
                                      ? PileSoilElement::SSPbrick
                                      : PileSoilElement::StdBrick;
  const double positions[2][2] = {{3.31, 3.46}, {3.6, 3.6}};
  for (const double posd : env_list("FEMORAX_PILE_PROFILE_POS", {0.0, 1.0})) {
    const auto pi = static_cast<std::size_t>(posd);
    const double xp = positions[pi][0], yp = positions[pi][1];
    std::vector<Point3> ref_pile;
    const Eigen::MatrixXd Sref = reference_flexibility(xp, yp, ref_pile).inverse();
    Profile ref[2][2];  // [pile stiffness][lateral, axial]
    for (int ie = 0; ie < 2; ++ie) {
      const Beam bref = beam(ref_pile, Eps[ie] * A, Eps[ie] * I, Eps[ie] / 2.4 * 2.0 * I);
      for (const bool lateral : {true, false}) {
        Eigen::VectorXd f = Eigen::VectorXd::Zero(bref.K.rows());
        if (lateral) f(0) = 10.0;
        else f(2) = -100.0;
        ref[ie][lateral ? 0 : 1] = profile(ref_pile, bref, (bref.K + Sref).ldlt().solve(f), lateral);
      }
    }
    for (const double hD : env_list("FEMORAX_PILE_PROFILE_H", {0.5, 1.0, 2.0, 4.0}))
      for (const bool distort : {false, true}) {
        if (distort && hD < 1.0) continue;
        const Mesh m = box(hD * D, distort);
        const Soil s = soil(m, element);
        for (const double dD : {0.5, 1.0}) {
          const auto pile = pile_nodes(xp, yp, dD * D);
          const auto stride = static_cast<std::size_t>(std::lround(dD * D / kRefSpacing));
          const Beam b0 = beam(pile, 1.0, 1.0, 1.0);  // the frame and the kinematics only
          std::vector<Connection> cons;
          const char* only = std::getenv("FEMORAX_PILE_PROFILE_ONLY");
          if (only && std::string(only) == "spring-rule") {
            cons.push_back(spring(m, pile, element, -2));
          } else if (only && std::string(only) == "spring-bands") {
            for (const int band : {2, 3, 4, 6, 8, -1}) {
              cons.push_back(spring(m, pile, element, band));
              if (band >= 0) cons.back().name = "spring, band " + std::to_string(band) + cons.back().name.substr(6);
            }
          } else if (only && std::string(only) == "spring-whole") {
            cons.push_back(spring(m, pile, element, -1));
            cons.push_back(spring(m, pile, element, 4));
            cons.back().name = "spring, band 4";
          } else if (only && std::string(only) == "spring") {
            cons.push_back(spring(m, pile, element, femorax::kPileBand));
            cons.back().name += std::getenv("FEMORAX_PILE_PROFILE_GROWTH") ? std::string(", growth ") + std::getenv("FEMORAX_PILE_PROFILE_GROWTH") : "";
          } else if (only && std::string(only) == "ebip") {
            // OpenSees' EmbeddedBeamInterfaceP as ported, and without its tilt conditions; the exact limit
            // shown by two penalties; the earlier least-squares mortar and the spring beside them.
            for (const bool reduced : {false, true})
              for (const double stiff : {1e6, 1e8}) cons.push_back(ebip(m, s, pile, reduced, stiff));
            cons.push_back(mortar_opensees(m, s, pile, b0, 8, 10));
            cons.back().name = "least-squares mortar";
            try {
              cons.push_back(spring(m, pile, element, -2));
            } catch (const std::exception& e) {
              std::printf("[profiles] h/D %.1f D/D %.1f: the spring refused: %s\n", hD, dD, e.what());
            }
          } else if (only && std::string(only) == "mortar-opensees") {
            cons.push_back(mortar_opensees(m, s, pile, b0, 8, 10));
            cons.push_back(mortar_opensees(m, s, pile, b0, 16, 20));
            cons.back().name = "mortar OpenSees 16x20";
          } else {
          try {
            cons.push_back(spring(m, pile, element, femorax::kPileBand));
          } catch (const std::exception& e) {
            std::printf("[profiles] h/D %.1f D/D %.1f: the spring refused: %s\n", hD, dD, e.what());
          }
          cons.push_back(mortar(m, s, pile));
          cons.push_back(rigid(m, s, pile));
          if (element == PileSoilElement::StdBrick) {
            for (const double kRG : {1.0, 10.0, 1e4}) cons.push_back(point(m, s, pile, b0, kRG * Gs / R, kRG * Gs / R, 8, 10));
            cons.push_back(point(m, s, pile, b0, 1e4 * Gs / R, 1e4 * Gs / R, 16, 20));
          }
          }
          for (int ie = 0; ie < 2; ++ie) {
            const Beam b = beam(pile, Eps[ie] * A, Eps[ie] * I, Eps[ie] / 2.4 * 2.0 * I);
            for (const auto& c : cons)
              for (const bool lateral : {true, false}) {
                const Eigen::VectorXd q = solve(c, b, lateral, lateral ? 10.0 : 100.0);
                const Profile p = profile(pile, b, q, lateral);
                const Profile r = sample(ref[ie][lateral ? 0 : 1], stride);
                char what[160];
                std::snprintf(what, sizeof what, "%s(%.2f,%.2f) Ep/Es %4.0f h/D %.1f%s D/D %.1f %s", element == PileSoilElement::SSPbrick ? "ssp " : "", xp, yp,
                              Eps[ie] / Es, hD, distort ? " dist" : "     ", dD, lateral ? "lat" : "ax ");
                print(what, c.name, compare(p, r, lateral));
                write_csv(std::string(what) + " " + c.name, p, r);
              }
          }
        }
      }
  }
}

}  // namespace

namespace {
// The refused case (distorted bricks of one diameter, two pile nodes per brick): the eigenvalues of the
// missing flexibility (fine - coarse) and the motions where it is negative.
TEST(PileProfiles, DISABLED_TheRefusedCase) {
  for (const double xy : {3.31, 3.6})
  for (const double dD : {0.5, 1.0})
    for (const bool distort : {false, true}) {
      const Mesh m = box(D, distort);
      const auto pile = pile_nodes(xy, xy == 3.31 ? 3.46 : 3.6, dD * D);
      const std::size_t nn = pile.size();
      const auto n = static_cast<Index>(6 * nn);
      auto pts = pile_surface_points(pile, R, 12, 3);
      locate_surface_points(BrickSearch(m.geo), pts);
      const auto shadows = pile_shadows(pile, R, pts, m.bricks);
      std::vector<std::int32_t> seed;
      for (const auto& p : pts)
        if (p.brick >= 0) seed.push_back(p.brick);
      const auto patch = patch_bricks(m.bricks, seed, 1);
      std::vector<BrickNodes> pb;
      for (const auto b : patch) pb.push_back(m.bricks[static_cast<std::size_t>(b)]);
      const auto sheets = brick_sheets(pb);
      PatchCutOptions opt;
      opt.h_near = 0.5 * R;
      opt.h_along = dD * D;
      auto r = refine_patch(m.x, m.bricks, patch, sheets, patch_cuts(m.x, m.bricks, patch, sheets, pile, R, pts, opt));
      for (std::size_t q = 0; q < r.x.size(); ++q)
        if (r.x[q][0] < 1e-9 || r.x[q][0] > W - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > W - 1e-9 || r.x[q][2] < 1e-9) r.on_cut[q] = 1;
      const std::vector<double> E(patch.size(), Es), nu(patch.size(), nus);
      const auto fine = pile_fine_flexibility(r, E, nu, pile, R, pile_small_brick(R, opt.h_near));
      const auto coarse = pile_coarse_flexibility(m.x, m.bricks, patch, E, nu, held_mesh_nodes(r), shadows, nn);
      const Eigen::MatrixXd dF = Eigen::Map<const Eigen::MatrixXd>(fine.data(), n, n) - Eigen::Map<const Eigen::MatrixXd>(coarse.data(), n, n);
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (dF + dF.transpose()));
      const auto& ev = es.eigenvalues();
      int neg = 0;
      for (Index i = 0; i < n; ++i) neg += ev(i) < 0;
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ef(Eigen::Map<const Eigen::MatrixXd>(fine.data(), n, n));
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ec(Eigen::Map<const Eigen::MatrixXd>(coarse.data(), n, n));
      std::printf("[refused] x %.2f D/D %.1f %s: fine - coarse from %.3e to %.3e, %d negative; fine %.3e to %.3e; coarse %.3e to %.3e\n", xy, dD,
                  distort ? "distorted" : "straight", ev(0), ev(n - 1), neg, ef.eigenvalues()(0), ef.eigenvalues()(n - 1), ec.eigenvalues()(0), ec.eigenvalues()(n - 1));
      for (Index i = n - 3; i < n; ++i) {
        double part[6] = {};
        Index node = 0;
        double best = 0.0;
        for (Index j = 0; j < n; ++j) {
          const double v = ef.eigenvectors()(j, i) * ef.eigenvectors()(j, i);
          part[j % 6] += v;
          if (v > best) best = v, node = j / 6;
        }
        std::printf("[refused]   fine top %.3e: x %.2f y %.2f z %.2f rx %.2f ry %.2f rz %.2f, mostly node %ld\n", ef.eigenvalues()(i), part[0], part[1], part[2], part[3],
                    part[4], part[5], static_cast<long>(node));
      }
      for (Index i = 0; i < n && ev(i) < 0; ++i) {
        // Which DOF kinds the mode lives on (per node: x, y, z, rx, ry, rz).
        double part[6] = {};
        for (Index j = 0; j < n; ++j) part[j % 6] += es.eigenvectors()(j, i) * es.eigenvectors()(j, i);
        std::printf("[refused]   %.3e: x %.2f y %.2f z %.2f rx %.2f ry %.2f rz %.2f\n", ev(i), part[0], part[1], part[2], part[3], part[4], part[5]);
      }
      std::fflush(stdout);
    }
}
}  // namespace
