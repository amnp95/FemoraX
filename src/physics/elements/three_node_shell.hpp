#pragma once

// ThreeNodeShell: the 3-node shell, for meshes that need triangles.
//
// Port of OpenSees SRC/element/shell/ASDShellT3.cpp (`element ASDShellT3`; M. Petracca, G. Camata, ASDEA Software
// Technology), OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918. This file has the shape; the rest is ShellElement's
// (shell_element.hpp). Names follow the original's computeBMatrix.
//
// Membrane: ANDeS with drilling rotations (Alvin, de la Fuente, Haugen and Felippa 1992; Felippa 2003), alpha = 3/2, beta0 =
//   1/2: exact in in-plane bending for the shapes it was optimized on; the rotations need no stiffness of their own.
// Bending: linear rotations; the transverse shears from the mid-sides (MITC3: Lee and Bathe 2004), their stiffness times
//   t^2 / (t^2 + 0.1 l^2), l the longest side (Stenberg's stabilization against shear oscillations in thin shells).
// Nodes: counter-clockwise about the normal e3 = (n2 - n1) x (n3 - n1).
// Not ported: -corotational, -reducedIntegration, -drillingNL.

#include <cmath>

#include "physics/elements/inelastic_shell_element.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct ThreeNodeShellShape {
  static constexpr int NNODE = 3, NGP = 3, NMODE = 0;
  static constexpr bool DRILLING = false;
  // The drilling rotations are the membrane's own and stiff: at 1/8 they would cut the step by 40 %.
  static constexpr double BENDING_INERTIA = 1.0 / 12.0, DRILLING_INERTIA = 1.0 / 2.0;
  using Frame = ShellFrame<NNODE>;
  using Point = ShellPoint<NNODE, NMODE>;

  // ASDShellT3LocalCoordinateSystem: e1 along side 1-2.
  FEMORAX_HD static void frame(const double (*xe)[3], Frame& f) {
    double d12[3], d13[3], e3[3];
    for (int i = 0; i < 3; ++i) {
      d12[i] = xe[1][i] - xe[0][i];
      d13[i] = xe[2][i] - xe[0][i];
    }
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3, k = (i + 2) % 3;
      e3[i] = d12[j] * d13[k] - d12[k] * d13[j];
    }
    shell_axes<NNODE>(xe, e3, d12, f);
    f.warp = 0.0;  // three nodes lie in a plane
  }
  FEMORAX_HD static void section_direction(const double (*xe)[3], double d[3]) {
    for (int i = 0; i < 3; ++i) d[i] = xe[1][i] - xe[0][i];
  }
  FEMORAX_HD static void node_areas(const Frame& f, double area[3]) {
    for (int a = 0; a < 3; ++a) area[a] = f.area / 3.0;
  }
  // The thickness from the section's stiffnesses (evaluateSectionThickness), so a cracked section counts as a thinner one.
  FEMORAX_HD static double shear_factor(const Frame& f, const double (*ks)[8]) {
    const double tt = ks[0][0] > 0.0 ? 12.0 * ks[3][3] / ks[0][0] : 0.0;
    double ll = 0.0;
    for (int a = 0; a < 3; ++a) {
      const double dx = f.x[(a + 1) % 3] - f.x[a], dy = f.y[(a + 1) % 3] - f.y[a];
      const double l2 = dx * dx + dy * dy;
      if (l2 > ll) ll = l2;
    }
    return tt / (tt + 0.1 * ll);
  }

  FEMORAX_HD static void points(const Frame& f, Point (&pt)[NGP]) {
    const double *X = f.x, *Y = f.y;
    const double A = f.area, A2 = 2.0 * A, A4 = 4.0 * A;
    // The basic part, constant: node a with the next two nodes b, c.
    double basic[3][9] = {}, dNdX[3][2];
    for (int a = 0; a < 3; ++a) {
      const int b = (a + 1) % 3, c = (a + 2) % 3;
      const double ybc = Y[b] - Y[c], xbc = X[b] - X[c];
      const double yca = Y[c] - Y[a], xca = X[c] - X[a], yab = Y[a] - Y[b], xab = X[a] - X[b];
      dNdX[a][0] = ybc / A2;
      dNdX[a][1] = -xbc / A2;
      basic[0][3 * a] = ybc / A2;
      basic[2][3 * a] = -xbc / A2;
      basic[1][3 * a + 1] = -xbc / A2;
      basic[2][3 * a + 1] = ybc / A2;
      const double alpha = 1.5;
      basic[0][3 * a + 2] = alpha * ybc * (-yca + yab) / 6.0 / A2;
      basic[1][3 * a + 2] = alpha * (-xbc) * (xca - xab) / 6.0 / A2;
      basic[2][3 * a + 2] = alpha * (-xca * yca + xab * yab) / 3.0 / A2;
    }
    // The higher-order part Te Q T0: T0 the hierarchical rotations (a node's rotation less the element's mean rotation), Q
    // their natural strains along the sides 1-2, 2-3, 3-1, Te the natural strains in x, y.
    const double x12 = X[0] - X[1], x23 = X[1] - X[2], x31 = X[2] - X[0], x21 = -x12, x32 = -x23, x13 = -x31;
    const double y12 = Y[0] - Y[1], y23 = Y[1] - Y[2], y31 = Y[2] - Y[0], y21 = -y12, y32 = -y23, y13 = -y31;
    const double l21 = x21 * x21 + y21 * y21, l32 = x32 * x32 + y32 * y32, l13 = x13 * x13 + y13 * y13;
    double T0[3][9];
    for (int i = 0; i < 3; ++i) {
      const double row[9] = {x32, y32, 0.0, x13, y13, 0.0, x21, y21, 0.0};
      for (int k = 0; k < 9; ++k) T0[i][k] = row[k] / A4;
      T0[i][3 * i + 2] = 1.0;
    }
    const double Te[3][3] = {
        {y23 * y13 * l21, y31 * y21 * l32, y12 * y32 * l13},
        {x23 * x13 * l21, x31 * x21 * l32, x12 * x32 * l13},
        {(y23 * x31 + x32 * y13) * l21, (y31 * x12 + x13 * y21) * l32, (y12 * x23 + x21 * y32) * l13}};
    // Felippa's beta_1 .. beta_9 = 1, 2, 1, 0, 1, -1, -1, -1, -2 in the matrices of the three nodes.
    constexpr double Qn[3][3][3] = {{{1, 2, 1}, {0, 1, -1}, {-1, -1, -2}},
                                    {{-2, -1, -1}, {1, 1, 2}, {-1, 0, 1}},
                                    {{1, -1, 0}, {-1, -2, -1}, {2, 1, 1}}};
    const double side[3] = {l21, l32, l13};
    const double higher = std::sqrt(3.0) * std::sqrt(3.0 / 4.0 * 0.5);

    const double phi_x = std::sqrt(x21 * x21 + y21 * y21), phi_y = std::sqrt(x31 * x31 + y31 * y31);
    const double sin1 = y21 / phi_x, cos1 = x21 / phi_x, sin2 = y31 / phi_y, cos2 = x31 / phi_y;

    for (int g = 0; g < NGP; ++g) {
      Point& s = pt[g];
      const double xi = g == 1 ? 0.0 : 0.5, eta = g == 2 ? 0.0 : 0.5;
      const double N[3] = {1.0 - xi - eta, xi, eta};
      s.dA = A2 / 6.0;
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 9; ++k) s.Bb[i][k] = 0.0;
      double QT0[3][9];
      for (int i = 0; i < 3; ++i) {
        double q[3];
        for (int k = 0; k < 3; ++k)
          q[k] = (N[0] * Qn[0][i][k] + N[1] * Qn[1][i][k] + N[2] * Qn[2][i][k]) * (2.0 * A / 3.0) / side[i];
        for (int k = 0; k < 9; ++k) QT0[i][k] = q[0] * T0[0][k] + q[1] * T0[1][k] + q[2] * T0[2][k];
      }
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 9; ++k)
          s.Bm[i][k] = basic[i][k] + higher * (Te[i][0] * QT0[0][k] + Te[i][1] * QT0[1][k] + Te[i][2] * QT0[2][k]) / (A4 * A);
      for (int a = 0; a < 3; ++a) {
        s.Bb[0][3 * a + 2] = -dNdX[a][0];
        s.Bb[1][3 * a + 1] = dNdX[a][1];
        s.Bb[2][3 * a + 1] = dNdX[a][0];
        s.Bb[2][3 * a + 2] = -dNdX[a][1];
      }
      // MITC3: the shears along the natural axes, then along x and y.
      const double t0[9] = {-1.0, -(y21 + y32 * xi) / 2.0, (x21 + x32 * xi) / 2.0,
                            1.0,  -(y21 + y13 * xi) / 2.0, (x21 + x13 * xi) / 2.0,
                            0.0,  -(y21 * xi) / 2.0,       (x21 * xi) / 2.0};
      const double t1[9] = {-1.0, (y13 + y32 * eta) / 2.0, -(x13 + x32 * eta) / 2.0,
                            0.0,  (y13 * eta) / 2.0,       -(x13 * eta) / 2.0,
                            1.0,  (y13 + y21 * eta) / 2.0, -(x13 + x21 * eta) / 2.0};
      for (int k = 0; k < 9; ++k) {
        const double n0 = t0[k] * phi_y / A2, n1 = t1[k] * phi_x / A2;
        s.Bs[0][k] = sin2 * n0 - sin1 * n1;
        s.Bs[1][k] = -cos2 * n0 + cos1 * n1;
      }
      for (int k = 0; k < 9; ++k) s.Bd[k] = 0.0;
      for (int i = 0; i < 3; ++i) s.Bq[i][0] = 0.0;
    }
  }
};

template <class Sec>
using ThreeNodeShell = ShellOf<ThreeNodeShellShape, Sec>;

}  // namespace femorax
