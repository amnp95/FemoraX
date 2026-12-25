#pragma once

// ShellElement: what FourNodeShell and ThreeNodeShell share (docs/design.md, "Shells"). Six DOFs a node (three displacements,
// three rotations, global axes), small displacements, a section with 8 resultants per length (contracts.hpp, ShellSection).
//
// Ports of OpenSees' ASDShellQ4 and ASDShellT3 (M. Petracca, G. Camata, ASDEA Software Technology), OpenSees commit
// 7c26b36b711664930be16e585a7daa82d6a5a918; each Shape header names its source and has its formulas.
//
// A Shape gives
//   NNODE, NGP, NMODE        nodes, integration points, internal membrane modes (condensed out; 0: none)
//   DRILLING                 whether its drilling rotations need a stiffness of their own (Bd)
//   BENDING_INERTIA, DRILLING_INERTIA  see "Mass" below
//   Frame, frame(xe, f)      the element's axes R (rows e1, e2, e3), its nodes' x, y in them, its area, and warp: the nodes
//                            lie at z = +warp, -warp, +warp, -warp
//   ShellPoint, points(f, p) the strains at each integration point
//   node_areas(f, a)         each node's share of the area, the integral of its shape function
//   shear_factor(f, ks)      what multiplies the transverse shear stiffness
//   section_direction(xe, d) the section's x axis when the element gives none (Params::axis)
// In the element's axes the DOFs of a flat shell fall into two groups that do not couple (for a section that is UNCOUPLED):
//   membrane (u, v, rz) and bending (w, rx, ry) of every node, 3 NNODE values each.
//
// With an elastic section the element is linear: its force is K u + (betaK + betaK0 + betaKc) K v + alphaM M v. K is kept as
// the two groups' matrices in the element's axes, packed, with R, warp and the nodes' areas (NPRECOMPUTED values: 170 for four
// nodes, against 300 for the packed 24 x 24 matrix in global axes, and fewer operations), one set per shape.
//
// Mass: lumped. The translations as OpenSees; the rotations get the section's rotary inertia over the node's area (OpenSees:
// none). In explicit stages (explicitMass 1) a node's rotary inertia is at least its mass times a part of the element's area,
// the Shape's BENDING_INERTIA about the shell's own axes and DRILLING_INERTIA about its normal: the least that keeps the
// rotations from setting the stable step (Hughes, Cohen and Haroun 1978 for bending; docs/deviations.md, "Shells").
//
// Uniform damping: of a section that asks for it (uniform_damped_shell.hpp) the element filters its internal nodal forces, the
// last node's by equilibrium (add_damping), and its stiffness is multiplied by the filters' multiplier.

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/common/sym_eigen.hpp"
#include "physics/contracts.hpp"
#include "physics/damping/uniform_damped_shell.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

template <int NNODE>
struct ShellFrame {
  double R[3][3];
  double x[NNODE], y[NNODE];
  double warp, area;
};

// The strains at one integration point: columns are the group's DOFs, node by node.
template <int NNODE, int NMODE>
struct ShellPoint {
  double Bm[3][3 * NNODE];                   // membrane strains from (u, v, rz)
  double Bd[3 * NNODE];                      // drilling strain from (u, v, rz)
  double Bq[3][NMODE > 0 ? NMODE : 1];       // membrane strains from the internal modes
  double Bb[3][3 * NNODE];                   // curvatures from (w, rx, ry)
  double Bs[2][3 * NNODE];                   // transverse shears from (w, rx, ry)
  double dA;
};

// The axes from the normal e3 (not yet of unit length) and a direction in the element, and the nodes in them.
template <int NNODE>
FEMORAX_HD inline void shell_axes(const double (*xe)[3], const double e3[3], const double dir[3], ShellFrame<NNODE>& f) {
  const double n3 = std::sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) f.R[2][i] = e3[i] / n3;
  const double along = dir[0] * f.R[2][0] + dir[1] * f.R[2][1] + dir[2] * f.R[2][2];
  double e1[3];
  for (int i = 0; i < 3; ++i) e1[i] = dir[i] - along * f.R[2][i];
  const double n1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
  for (int i = 0; i < 3; ++i) f.R[0][i] = e1[i] / n1;
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    f.R[1][i] = f.R[2][j] * f.R[0][k] - f.R[2][k] * f.R[0][j];
  }
  f.area = 0.5 * n3;
  double center[3] = {0.0, 0.0, 0.0};
  for (int a = 0; a < NNODE; ++a)
    for (int i = 0; i < 3; ++i) center[i] += xe[a][i] / NNODE;
  for (int a = 0; a < NNODE; ++a) {
    f.x[a] = f.y[a] = 0.0;
    for (int i = 0; i < 3; ++i) {
      f.x[a] += f.R[0][i] * (xe[a][i] - center[i]);
      f.y[a] += f.R[1][i] * (xe[a][i] - center[i]);
    }
  }
  f.warp = 0.0;
  for (int i = 0; i < 3; ++i) f.warp += f.R[2][i] * (xe[0][i] - center[i]);
}

// What the elastic shells (ShellElement, below) and those whose section has a history (InelasticShellElement) share: the traits,
// the parameters, the way between the nodes' values and the two groups, the masses.
template <class Shape_, class Sec>
struct ShellBase {
  using Shape = Shape_;
  using Material = Sec;
  static constexpr int NDM = 3, NNODE = Shape::NNODE, NEXTRA = 0, NGP = Shape::NGP, NDOF = 6 * NNODE;
  static constexpr std::array<int, NNODE> NODE_NDF = [] {
    std::array<int, NNODE> n{};
    for (int& v : n) v = 6;
    return n;
  }();
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;  // it keeps an operator instead (PrecomputedElement)
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::ShellSection;
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;
  static constexpr bool OPERATOR_PER_SHAPE = true;
  // The stable step uses the element's share of its nodes' masses (docs/design.md, "Structures").
  static constexpr bool NODAL_MASS_IN_STEP = true;

  struct Params {
    typename Sec::Params mat;           // the section (named mat, as every element names its material)
    double axis[3] = {0.0, 0.0, 0.0};   // -local: the section's x axis is this direction's part in the shell; 0: the default
    int explicitMass = 0;               // 1: the rotary inertia of explicit stages
  };

  static constexpr int NGROUP = 3 * NNODE;  // DOFs of the membrane or the bending group
  // What both forms keep per shape begins with R (9 values), warp and the nodes' areas.
  static constexpr int PRE_WARP = 9, PRE_AREA = 10;

  // The width a crack takes in the element, which a concrete's fracture energy is spread over: the least distance between two
  // nodes, half of it with internal modes (the strain then concentrates in one row of points; ASDShellQ4::getCharacteristicLength).
  FEMORAX_HD static double crack_band(const double (*xe)[NDM]) {
    double least = 0.0;
    for (int a = 0; a < NNODE; ++a)
      for (int b = a + 1; b < NNODE; ++b) {
        double d2 = 0.0;
        for (int i = 0; i < 3; ++i) d2 += (xe[b][i] - xe[a][i]) * (xe[b][i] - xe[a][i]);
        if (least == 0.0 || d2 < least) least = d2;
      }
    return std::sqrt(least) * (Shape::NMODE > 0 ? 0.5 : 1.0);
  }

  // The sign of a node's height above the element's plane over warp.
  FEMORAX_HD static constexpr double side(int a) { return a % 2 == 0 ? 1.0 : -1.0; }

  // The factor of the drilling stiffness: 0.233 of the section's in-plane shear stiffness (setDomain).
  FEMORAX_HD static double drilling_stiffness(const double (*ks)[8]) { return 0.233 * ks[2][2]; }

  // The nodal values u (global axes) as the two groups' DOFs in the element's axes: rotated, then taken from the node to the
  // element's plane (a warped shell's nodes lie off it by +-warp along e3).
  FEMORAX_HD static void to_groups(const double R[9], double warp, const double* u, double m[NGROUP], double b[NGROUP]) {
    for (int a = 0; a < NNODE; ++a) {
      const double* d = u + 6 * a;
      double t[3], r[3];
      for (int i = 0; i < 3; ++i) {
        t[i] = R[3 * i] * d[0] + R[3 * i + 1] * d[1] + R[3 * i + 2] * d[2];
        r[i] = R[3 * i] * d[3] + R[3 * i + 1] * d[4] + R[3 * i + 2] * d[5];
      }
      const double z = side(a) * warp;
      m[3 * a] = t[0] - z * r[1];
      m[3 * a + 1] = t[1] + z * r[0];
      m[3 * a + 2] = r[2];
      b[3 * a] = t[2];
      b[3 * a + 1] = r[0];
      b[3 * a + 2] = r[1];
    }
  }
  // Its transpose, on forces; f is overwritten.
  FEMORAX_HD static void from_groups(const double R[9], double warp, const double m[NGROUP], const double b[NGROUP],
                                     double* f) {
    for (int a = 0; a < NNODE; ++a) {
      const double z = side(a) * warp;
      const double t[3] = {m[3 * a], m[3 * a + 1], b[3 * a]};
      const double r[3] = {b[3 * a + 1] + z * m[3 * a + 1], b[3 * a + 2] - z * m[3 * a], m[3 * a + 2]};
      double* d = f + 6 * a;
      for (int i = 0; i < 3; ++i) {
        d[i] = R[i] * t[0] + R[3 + i] * t[1] + R[6 + i] * t[2];
        d[3 + i] = R[i] * r[0] + R[3 + i] * r[1] + R[6 + i] * r[2];
      }
    }
  }

  // The lumped mass per DOF, from the nodes' areas and the normal. The rotations' is the diagonal, in global axes, of the
  // inertia about the shell's axes and its normal (exact for a shell in a global plane, as the beams').
  FEMORAX_HD static void lumped_mass_of(const Params& p, const double normal[3], const double area[NNODE], double m[NDOF]) {
    const double per_area = Sec::mass_per_area(p.mat);
    double bending = Sec::rotary_inertia(p.mat), drilling = bending;
    if (p.explicitMass != 0) {
      double whole = 0.0;
      for (int a = 0; a < NNODE; ++a) whole += area[a];
      const double b = per_area * whole * Shape::BENDING_INERTIA, d = per_area * whole * Shape::DRILLING_INERTIA;
      if (b > bending) bending = b;
      if (d > drilling) drilling = d;
    }
    for (int i = 0; i < 3; ++i) {
      const double rotary = bending + (drilling - bending) * normal[i] * normal[i];
      for (int a = 0; a < NNODE; ++a) {
        m[6 * a + i] = per_area * area[a];
        m[6 * a + 3 + i] = rotary * area[a];
      }
    }
  }
  FEMORAX_HD static void lumped_mass_dof(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    ShellFrame<NNODE> f;
    Shape::frame(xe, f);
    double area[NNODE];
    Shape::node_areas(f, area);
    lumped_mass_of(p, f.R[2], area, m);
  }
  // y += c M x.
  FEMORAX_HD static void add_mass(const Params& p, Strided<const double> pre, double c, const double* x, double* y) {
    double normal[3], area[NNODE], m[NDOF];
    for (int i = 0; i < 3; ++i) normal[i] = pre[6 + i];
    for (int a = 0; a < NNODE; ++a) area[a] = pre[PRE_AREA + a];
    lumped_mass_of(p, normal, area, m);
    for (int i = 0; i < NDOF; ++i) y[i] += c * m[i] * x[i];
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    double m[NDOF];
    lumped_mass_dof(p, xe, m);
    for (int a = 0; a < NDOF * NDOF; ++a) Me[a] = 0.0;
    for (int a = 0; a < NDOF; ++a) Me[a * NDOF + a] = m[a];
  }

  // Uniform damping: the nodal forces that are filtered, the filters' state, spread over the points, and what the element keeps
  // per shape for them, the other nodes' places from the last one.
  static constexpr bool DAMPED = kShellFilters<Sec> > 0;
  static constexpr int NDAMPED = DAMPED ? 6 * (NNODE - 1) : 0, NARM = NDAMPED / 2;
  static constexpr int DAMPING_STATE = (NDAMPED * (kShellFilters<Sec> + 2) + NGP - 1) / NGP;  // per point
  FEMORAX_HD static void store_arms(const double (*xe)[NDM], Strided<double> pre, int at) {
    for (int k = 0; k < NARM; ++k) pre[at + k] = xe[k / 3][k % 3] - xe[NNODE - 1][k % 3];
  }
  // fe, the element's internal forces in global axes, plus their damping; the filters' trial state, which starts at value
  // `first` of a point's.
  FEMORAX_HD static void add_damping(const Params& p, const StepContext& step, Strided<const double> pre, int arms,
                                     const PointArray<const double>& committed, const PointArray<double>& trial, int first,
                                     double* fe) {
    if constexpr (DAMPED) {
      const auto c = [&](int k) { return committed.point(k % NGP)[first + k / NGP]; };  // neighbours in memory (exec/layout.hpp)
      const auto t = [&](int k) -> double& { return trial.point(k % NGP)[first + k / NGP]; };
      double qd[NDAMPED], sum[3] = {0.0, 0.0, 0.0}, moment[3] = {0.0, 0.0, 0.0};
      damp_quantities<NDAMPED>(p.mat.fl, p.mat.eta, p.mat.ta, p.mat.td, step, c, t, fe, qd);
      for (int a = 0; a < NNODE - 1; ++a) {
        const double *f = qd + 6 * a, r[3] = {pre[arms + 3 * a], pre[arms + 3 * a + 1], pre[arms + 3 * a + 2]};
        for (int i = 0; i < 3; ++i) {
          const int j = (i + 1) % 3, k = (i + 2) % 3;
          sum[i] += f[i];
          moment[i] += f[3 + i] + r[j] * f[k] - r[k] * f[j];
        }
      }
      for (int k = 0; k < NDAMPED; ++k) fe[k] += qd[k];
      for (int i = 0; i < 3; ++i) {
        fe[NDAMPED + i] -= sum[i];
        fe[NDAMPED + 3 + i] -= moment[i];
      }
    } else {
      (void)p, (void)step, (void)pre, (void)arms, (void)committed, (void)trial, (void)first, (void)fe;
    }
  }

  // The cosine and sine of the angle from the element's x axis to the section's (setDomain): the part in the element's plane
  // of Params::axis or, without one, of the Shape's default direction.
  FEMORAX_HD static void section_axis(const Params& p, const double (*xe)[NDM], const ShellFrame<NNODE>& f, double& c,
                                      double& s) {
    double d[3] = {p.axis[0], p.axis[1], p.axis[2]};
    if (d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0) Shape::section_direction(xe, d);
    c = f.R[0][0] * d[0] + f.R[0][1] * d[1] + f.R[0][2] * d[2];
    s = f.R[1][0] * d[0] + f.R[1][1] * d[1] + f.R[1][2] * d[2];
    const double n = std::sqrt(c * c + s * s);
    c /= n;
    s /= n;
  }
};

// What makes an element unusable: 1, no positive area at every integration point (nodes not in order around it, or on a line);
// 2, a direction `axis` for the section's x axis (zeros: the default) without a part in the shell; 0, nothing.
template <class Shape>
FEMORAX_HD int shell_fault(const double (*xe)[3], const double axis[3]) {
  constexpr int N = Shape::NNODE;
  ShellFrame<N> f;
  Shape::frame(xe, f);
  double longest = 0.0;
  for (int a = 0; a < N; ++a) {
    double l2 = 0.0;
    for (int i = 0; i < 3; ++i) l2 += (xe[(a + 1) % N][i] - xe[a][i]) * (xe[(a + 1) % N][i] - xe[a][i]);
    if (l2 > longest) longest = l2;
  }
  if (!(f.area > 1.0e-12 * longest)) return 1;
  ShellPoint<N, Shape::NMODE> pt[Shape::NGP];
  Shape::points(f, pt);
  for (int g = 0; g < Shape::NGP; ++g)
    if (!(pt[g].dA > 1.0e-12 * longest)) return 1;
  double size = 0.0, across = 0.0;
  for (int i = 0; i < 3; ++i) {
    size += axis[i] * axis[i];
    across += axis[i] * f.R[2][i];
  }
  return size > 0.0 && !(size - across * across > 1.0e-14 * size) ? 2 : 0;
}

template <class Shape_, class Sec>
struct ShellElement : ShellBase<Shape_, Sec> {
  static_assert(Sec::NSTATE == 0 && Sec::UNCOUPLED, "sections with a history: InelasticShellElement");
  using Base = ShellBase<Shape_, Sec>;
  using Shape = Shape_;
  using Params = typename Base::Params;
  using Base::NDM, Base::NNODE, Base::NGP, Base::NDOF, Base::NGROUP, Base::PRE_WARP, Base::PRE_AREA;
  using Base::side, Base::drilling_stiffness, Base::to_groups, Base::from_groups, Base::lumped_mass_dof, Base::add_mass,
      Base::section_axis, Base::DAMPED, Base::NARM, Base::store_arms, Base::add_damping;
  static constexpr int POINT_STATE = Base::DAMPING_STATE, NSTATE = NGP * POINT_STATE;  // the damping's filters

  static constexpr int NPACKED = NGROUP * (NGROUP + 1) / 2;
  // R (9 values), warp, the nodes' areas, then the lower triangles by rows of the membrane and the bending stiffness, then
  // the damping's arms.
  static constexpr int PRE_MEMBRANE = PRE_AREA + NNODE, PRE_BENDING = PRE_MEMBRANE + NPACKED;
  static constexpr int PRE_ARMS = PRE_BENDING + NPACKED, NPRECOMPUTED = PRE_ARMS + NARM;
  FEMORAX_HD static constexpr int packed(int i, int j) { return i * (i + 1) / 2 + j; }  // j <= i

  // The internal modes' strains follow the membrane DOFs, q = -G d (static condensation): G and, with K, its share of the
  // membrane stiffness -Kqu^T Kqq^-1 Kqu.
  FEMORAX_HD static void condense(const ShellPoint<NNODE, Shape::NMODE> (&pt)[NGP], const double (*ks)[8],
                                  double (*G)[NGROUP], double* K) {
    if constexpr (Shape::NMODE > 0) {
      constexpr int Q = Shape::NMODE;
      double kqq[Q][Q] = {}, kqu[Q][NGROUP] = {};
      for (int g = 0; g < NGP; ++g)
        for (int a = 0; a < Q; ++a) {
          double db[3] = {0.0, 0.0, 0.0};
          for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) db[i] += ks[i][k] * pt[g].Bq[k][a] * pt[g].dA;
          for (int b = 0; b < Q; ++b)
            for (int i = 0; i < 3; ++i) kqq[a][b] += db[i] * pt[g].Bq[i][b];
          for (int d = 0; d < NGROUP; ++d)
            for (int i = 0; i < 3; ++i) kqu[a][d] += db[i] * pt[g].Bm[i][d];
        }
      // Cholesky, kqq = L L^T, then kqu <- L^-1 kqu.
      for (int j = 0; j < Q; ++j) {
        for (int k = 0; k < j; ++k) kqq[j][j] -= kqq[j][k] * kqq[j][k];
        kqq[j][j] = std::sqrt(kqq[j][j]);
        for (int i = j + 1; i < Q; ++i) {
          for (int k = 0; k < j; ++k) kqq[i][j] -= kqq[i][k] * kqq[j][k];
          kqq[i][j] /= kqq[j][j];
        }
      }
      for (int d = 0; d < NGROUP; ++d)
        for (int i = 0; i < Q; ++i) {
          for (int k = 0; k < i; ++k) kqu[i][d] -= kqq[i][k] * kqu[k][d];
          kqu[i][d] /= kqq[i][i];
        }
      if (K != nullptr)
        for (int i = 0; i < NGROUP; ++i)
          for (int j = 0; j <= i; ++j)
            for (int q = 0; q < Q; ++q) K[packed(i, j)] -= kqu[q][i] * kqu[q][j];
      if (G != nullptr)
        for (int d = 0; d < NGROUP; ++d)
          for (int i = Q - 1; i >= 0; --i) {
            G[i][d] = kqu[i][d];
            for (int k = i + 1; k < Q; ++k) G[i][d] -= kqq[k][i] * G[k][d];
            G[i][d] /= kqq[i][i];
          }
    } else {
      (void)pt, (void)ks, (void)G, (void)K;
    }
  }

  // K += dA B^T D B, the lower triangle; n strains, D's block from row and column at.
  template <int N>
  FEMORAX_HD static void add_btdb(const double (&B)[N][NGROUP], const double (*ks)[8], int at, double factor, double* K) {
    for (int j = 0; j < NGROUP; ++j) {
      double db[N];
      for (int i = 0; i < N; ++i) {
        db[i] = 0.0;
        for (int k = 0; k < N; ++k) db[i] += ks[at + i][at + k] * B[k][j];
      }
      for (int i = j; i < NGROUP; ++i) {
        double s = 0.0;
        for (int k = 0; k < N; ++k) s += B[k][i] * db[k];
        K[packed(i, j)] += factor * s;
      }
    }
  }

  // The element's operator (docs above). Host and device build it with this function, once per shape.
  FEMORAX_HD static void precompute(const Params& p, const double (*xe)[NDM], Strided<double> pre) {
    ShellFrame<NNODE> f;
    Shape::frame(xe, f);
    ShellPoint<NNODE, Shape::NMODE> pt[NGP];
    Shape::points(f, pt);
    double ks[8][8];
    Sec::initial_tangent(p.mat, ks);
    double Km[NPACKED] = {}, Kb[NPACKED] = {};
    const double shear = Shape::shear_factor(f, ks), drill = drilling_stiffness(ks);
    for (int g = 0; g < NGP; ++g) {
      add_btdb<3>(pt[g].Bm, ks, 0, pt[g].dA, Km);
      if constexpr (Shape::DRILLING)
        for (int i = 0; i < NGROUP; ++i)
          for (int j = 0; j <= i; ++j) Km[packed(i, j)] += pt[g].Bd[i] * drill * pt[g].Bd[j] * pt[g].dA;
      add_btdb<3>(pt[g].Bb, ks, 3, pt[g].dA, Kb);
      add_btdb<2>(pt[g].Bs, ks, 6, pt[g].dA * shear, Kb);
    }
    condense(pt, ks, nullptr, Km);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) pre[3 * i + j] = f.R[i][j];
    pre[PRE_WARP] = f.warp;
    double area[NNODE];
    Shape::node_areas(f, area);
    for (int a = 0; a < NNODE; ++a) pre[PRE_AREA + a] = area[a];
    for (int k = 0; k < NPACKED; ++k) {
      pre[PRE_MEMBRANE + k] = Km[k];
      pre[PRE_BENDING + k] = Kb[k];
    }
    store_arms(xe, pre, PRE_ARMS);
  }

  // y = K x for a packed symmetric K read through a strided view.
  FEMORAX_HD static void packed_product(Strided<const double> pre, int at, const double x[NGROUP], double y[NGROUP]) {
    int k = at;
    for (int i = 0; i < NGROUP; ++i) {
      double s = 0.0;
      for (int j = 0; j < i; ++j, ++k) {
        const double kij = pre[k];
        s += kij * x[j];
        y[j] += kij * x[i];
      }
      y[i] = s + pre[k++] * x[i];
    }
  }
  // y = K x.
  FEMORAX_HD static void stiffness_product(Strided<const double> pre, const double* x, double* y) {
    double R[9], xm[NGROUP], xb[NGROUP], ym[NGROUP], yb[NGROUP];
    for (int i = 0; i < 9; ++i) R[i] = pre[i];
    const double warp = pre[PRE_WARP];
    to_groups(R, warp, x, xm, xb);
    packed_product(pre, PRE_MEMBRANE, xm, ym);
    packed_product(pre, PRE_BENDING, xb, yb);
    from_groups(R, warp, ym, yb, y);
  }

  // Rayleigh's stiffness-proportional damping over the initial stiffness; km: what Uniform damping multiplies the current one by.
  FEMORAX_HD static double stiffness_damping(const Rayleigh& damp, double km) {
    return damp.betaK * km + damp.betaKinit + damp.betaKcomm;
  }

  // getResistingForce() plus getRayleighDampingForces(), and with WantK getTangentStiff().
  template <bool WantK>
  FEMORAX_HD static void compute_pre(const Params& p, const Rayleigh& damp, Strided<const double> pre, const double (*)[NDM],
                                     const double* ue, const double* ve, PointArray<const double> committed,
                                     PointArray<double> trial, double* fe, double (*Ke)[NDOF]) {
    const double km = shell_tangent_multiplier<Sec>(p.mat, damp.step), beta = stiffness_damping(damp, km);
    double x[NDOF];
    if constexpr (DAMPED) {
      stiffness_product(pre, ue, fe);
      add_damping(p, damp.step, pre, PRE_ARMS, committed, trial, 0, fe);
      if (beta != 0.0) {
        stiffness_product(pre, ve, x);
        for (int i = 0; i < NDOF; ++i) fe[i] += beta * x[i];
      }
    } else {
      for (int i = 0; i < NDOF; ++i) x[i] = ue[i] + beta * ve[i];
      stiffness_product(pre, x, fe);
      (void)committed, (void)trial;
    }
    if (damp.alphaM != 0.0) add_mass(p, pre, damp.alphaM, ve, fe);
    if constexpr (WantK)
      for (int j = 0; j < NDOF; ++j) {
        double column[NDOF];
        for (int i = 0; i < NDOF; ++i) x[i] = i == j ? 1.0 : 0.0;
        stiffness_product(pre, x, column);
        for (int i = 0; i < NDOF; ++i) Ke[i][j] = km * column[i];
      }
    (void)Ke;
  }
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    double pre[NPRECOMPUTED];
    precompute(p, xe, Strided<double>{pre, 1});
    compute_pre<WantK>(p, damp, Strided<const double>{pre, 1}, xe, ue, ve, committed, trial, fe, Ke);
  }

  // y = (cK K + cC C + cM M) x, C = alphaM M + (betaK + betaK0 + betaKc) K; with diagonal, y is its diagonal.
  FEMORAX_HD static void operator_apply_pre(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                            Strided<const double> pre, const double* x, bool diagonal, double* y) {
    const double km = shell_tangent_multiplier<Sec>(p.mat, damp.step), mm = k.mass + k.damping * damp.alphaM;
    const double kk = k.stiffness * (k.initial ? 1.0 : km) + k.damping * stiffness_damping(damp, km);
    if (!diagonal) {
      stiffness_product(pre, x, y);
    } else {
      stiffness_diagonal(pre, y);
    }
    for (int i = 0; i < NDOF; ++i) y[i] *= kk;
    if (mm != 0.0) {
      double one[NDOF];
      for (int i = 0; i < NDOF; ++i) one[i] = 1.0;
      add_mass(p, pre, mm, diagonal ? one : x, y);
    }
  }
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                        const double (*xe)[NDM], const double*, const double* x, PointArray<const double>,
                                        PointArray<double>, bool diagonal, double* y) {
    double pre[NPRECOMPUTED];
    precompute(p, xe, Strided<double>{pre, 1});
    operator_apply_pre(p, damp, k, Strided<const double>{pre, 1}, x, diagonal, y);
  }

  // The diagonal of K in global axes: each DOF moves its own node only, so only that node's 3 x 3 blocks count.
  FEMORAX_HD static void stiffness_diagonal(Strided<const double> pre, double y[NDOF]) {
    double R[9];
    for (int i = 0; i < 9; ++i) R[i] = pre[i];
    const double warp = pre[PRE_WARP];
    for (int a = 0; a < NNODE; ++a) {
      double km[3][3], kb[3][3];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
          km[i][j] = km[j][i] = pre[PRE_MEMBRANE + packed(3 * a + i, 3 * a + j)];
          kb[i][j] = kb[j][i] = pre[PRE_BENDING + packed(3 * a + i, 3 * a + j)];
        }
      const double z = side(a) * warp;
      for (int i = 0; i < 3; ++i) {
        const double c[3] = {R[i], R[3 + i], R[6 + i]};  // the unit displacement or rotation i in the element's axes
        const double tm[3] = {c[0], c[1], 0.0}, tb[3] = {c[2], 0.0, 0.0};
        const double rm[3] = {-z * c[1], z * c[0], c[2]}, rb[3] = {0.0, c[0], c[1]};
        double t = 0.0, r = 0.0;
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) {
            t += tm[k] * km[k][l] * tm[l] + tb[k] * kb[k][l] * tb[l];
            r += rm[k] * km[k][l] * rm[l] + rb[k] * kb[k][l] * rb[l];
          }
        y[6 * a + i] = t;
        y[6 * a + 3 + i] = r;
      }
    }
  }

  // The largest omega^2 of K phi = omega^2 M phi with the element's lumped mass plus extra_mass (NDOF values, its share of
  // the nodal masses; may be null). A DOF without mass is held fixed, as the beams do.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>,
                                        const double* extra_mass = nullptr) {
    double pre[NPRECOMPUTED], m[NDOF], x[NDOF], column[NDOF], A[NDOF][NDOF];
    precompute(p, xe, Strided<double>{pre, 1});
    lumped_mass_dof(p, xe, m);
    if (extra_mass != nullptr)
      for (int i = 0; i < NDOF; ++i) m[i] += extra_mass[i];
    for (int j = 0; j < NDOF; ++j) {
      for (int i = 0; i < NDOF; ++i) x[i] = i == j ? 1.0 : 0.0;
      stiffness_product(Strided<const double>{pre, 1}, x, column);
      for (int i = 0; i < NDOF; ++i) A[i][j] = m[i] > 0.0 && m[j] > 0.0 ? column[i] / std::sqrt(m[i] * m[j]) : 0.0;
    }
    return section_stability_multiplier<Sec>(p.mat) * max_eigenvalue_symmetric(A);
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* extra_mass = nullptr) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed, extra_mass));
  }

  // The section's resultants at every integration point (getStressResultant), in the section's axes and with OpenSees' signs
  // (moments: minus the contract's), for recorders.
  FEMORAX_HD static void section_forces(const Params& p, const double (*xe)[NDM], const double* ue,
                                        const PointArray<const double>& /*committed*/, double (*out)[8]) {
    ShellFrame<NNODE> f;
    Shape::frame(xe, f);
    ShellPoint<NNODE, Shape::NMODE> pt[NGP];
    Shape::points(f, pt);
    double ks[8][8], m[NGROUP], b[NGROUP];
    Sec::initial_tangent(p.mat, ks);
    to_groups(&f.R[0][0], f.warp, ue, m, b);
    double q[Shape::NMODE > 0 ? Shape::NMODE : 1] = {};
    if constexpr (Shape::NMODE > 0) {
      double G[Shape::NMODE][NGROUP];
      condense(pt, ks, G, nullptr);
      for (int i = 0; i < Shape::NMODE; ++i)
        for (int d = 0; d < NGROUP; ++d) q[i] -= G[i][d] * m[d];
    }
    double c, s;
    section_axis(p, xe, f, c, s);
    const double shear = std::sqrt(Shape::shear_factor(f, ks));
    for (int g = 0; g < NGP; ++g) {
      double e[8] = {};
      for (int d = 0; d < NGROUP; ++d) {
        for (int i = 0; i < 3; ++i) {
          e[i] += pt[g].Bm[i][d] * m[d];
          e[3 + i] += pt[g].Bb[i][d] * b[d];
        }
        for (int i = 0; i < 2; ++i) e[6 + i] += shear * pt[g].Bs[i][d] * b[d];
      }
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < Shape::NMODE; ++k) e[i] += pt[g].Bq[i][k] * q[k];
      // The strains along the section's axes, turned by the angle (c, s) from the element's.
      double es[8];
      for (int at = 0; at < 6; at += 3) {
        const double xx = e[at], yy = e[at + 1], xy = e[at + 2];
        es[at] = c * c * xx + s * s * yy + s * c * xy;
        es[at + 1] = s * s * xx + c * c * yy - s * c * xy;
        es[at + 2] = 2.0 * s * c * (yy - xx) + (c * c - s * s) * xy;
      }
      es[6] = c * e[6] + s * e[7];
      es[7] = c * e[7] - s * e[6];
      double kt[8][8], r[8];
      Sec::update(p.mat, Strided<const double>{nullptr, 1}, Strided<double>{nullptr, 1}, es, r, kt);
      for (int i = 0; i < 8; ++i) out[g][i] = i >= 3 && i < 6 ? -r[i] : r[i];
    }
  }

};

}  // namespace femorax
