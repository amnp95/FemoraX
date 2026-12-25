#pragma once

// FourNodeShell: the 4-node shell for walls, slabs, mats and linings, thin or thick, flat or warped.
//
// Port of OpenSees SRC/element/shell/ASDShellQ4.cpp (`element ASDShellQ4`; M. Petracca, ASDEA Software Technology), OpenSees
// commit 7c26b36b711664930be16e585a7daa82d6a5a918. This file has the shape; the rest is ShellElement's (shell_element.hpp).
// Names follow the original's MITC4Params, AGQIParams, computeBMatrix and AGQIbeginGaussLoop.
//
// Membrane: AGQ6-I (Chen, Cen, Long and Yao 2004: quadrilateral area coordinates, four internal modes), its modes' strains
//   taken less their mean, so that constant strains are exact on any shape.
// Drilling rotation: tied to the membrane's rotation (Hughes and Brezzi 1989), mostly at the centre: the strain is
//   sqrt(stab) Bd + sqrt(1 - stab) Bd(centre), stab = 0.01.
// Bending: bilinear rotations; the transverse shears from the mid-sides (MITC4: Bathe and Dvorkin 1985).
// Nodes: counter-clockwise about the normal e3 = d13 x d24.
// Not ported: -corotational, -noeas, -drillingStab, -drillingNL.

#include <cmath>

#include "physics/elements/inelastic_shell_element.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct FourNodeShellShape {
  static constexpr int NNODE = 4, NGP = 4, NMODE = 4;
  static constexpr bool DRILLING = true;
  // The drilling strain hardly sees rotations that alternate from node to node (they cancel at the centre): a larger
  // inertia than the step needs would turn that pattern into slow motions.
  static constexpr double BENDING_INERTIA = 1.0 / 8.0, DRILLING_INERTIA = 1.0 / 40.0;
  static constexpr double DRILL_STAB = 0.01;
  using Frame = ShellFrame<NNODE>;
  using Point = ShellPoint<NNODE, NMODE>;

  // ASDShellQ4LocalCoordinateSystem: e3 from the diagonals, e1 along side 1-2.
  FEMORAX_HD static void frame(const double (*xe)[3], Frame& f) {
    double d13[3], d24[3], d12[3], e3[3];
    for (int i = 0; i < 3; ++i) {
      d13[i] = xe[2][i] - xe[0][i];
      d24[i] = xe[3][i] - xe[1][i];
      d12[i] = xe[1][i] - xe[0][i];
    }
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3, k = (i + 2) % 3;
      e3[i] = d13[j] * d24[k] - d13[k] * d24[j];
    }
    shell_axes<NNODE>(xe, e3, d12, f);
  }
  // The section's default x axis: from the middle of side 1-4 to the middle of side 2-3.
  FEMORAX_HD static void section_direction(const double (*xe)[3], double d[3]) {
    for (int i = 0; i < 3; ++i) d[i] = 0.5 * (xe[1][i] + xe[2][i]) - 0.5 * (xe[0][i] + xe[3][i]);
  }
  FEMORAX_HD static double shear_factor(const Frame&, const double (*)[8]) { return 1.0; }

  // Integration point g: natural coordinates, weights 1.
  FEMORAX_HD static void gauss(int g, double& xi, double& eta) {
    const double loc = 0.577350269189626;  // OpenSees' digits
    xi = g == 1 || g == 2 ? loc : -loc;
    eta = g >= 2 ? loc : -loc;
  }
  FEMORAX_HD static double xi_of(int a) { return a == 1 || a == 2 ? 1.0 : -1.0; }
  FEMORAX_HD static double eta_of(int a) { return a >= 2 ? 1.0 : -1.0; }

  FEMORAX_HD static double jacobian(const Frame& f, double xi, double eta) {
    double J[2][2] = {};
    for (int a = 0; a < 4; ++a) {
      const double dxi = 0.25 * xi_of(a) * (1.0 + eta_of(a) * eta), deta = 0.25 * eta_of(a) * (1.0 + xi_of(a) * xi);
      J[0][0] += dxi * f.x[a];
      J[1][0] += dxi * f.y[a];
      J[0][1] += deta * f.x[a];
      J[1][1] += deta * f.y[a];
    }
    return J[0][0] * J[1][1] - J[1][0] * J[0][1];
  }
  FEMORAX_HD static void node_areas(const Frame& f, double area[4]) {
    for (int a = 0; a < 4; ++a) area[a] = 0.0;
    for (int g = 0; g < NGP; ++g) {
      double xi, eta;
      gauss(g, xi, eta);
      const double dA = jacobian(f, xi, eta);
      for (int a = 0; a < 4; ++a) area[a] += 0.25 * (1.0 + xi_of(a) * xi) * (1.0 + eta_of(a) * eta) * dA;
    }
  }

  // The characteristic parameters of the quadrilateral (Chen et al., Eqs. 3 and 4) and the area coordinates of a point.
  struct Agqi {
    double b[4], c[4], g[4], A;
    FEMORAX_HD explicit Agqi(const Frame& f) {
      const double *X = f.x, *Y = f.y;
      for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4, k = (i + 2) % 4;
        b[i] = Y[j] - Y[k];
        c[i] = X[k] - X[j];
      }
      const double A1 = 0.5 * (X[1] * Y[3] + X[0] * Y[1] + X[3] * Y[0] - X[1] * Y[0] - X[3] * Y[1] - X[0] * Y[3]);
      const double A2 = 0.5 * (X[1] * Y[2] + X[0] * Y[1] + X[2] * Y[0] - X[1] * Y[0] - X[2] * Y[1] - X[0] * Y[2]);
      const double A3 = 0.5 * (X[2] * Y[3] + X[1] * Y[2] + X[3] * Y[1] - X[2] * Y[1] - X[3] * Y[2] - X[1] * Y[3]);
      A = A1 + A3;
      g[0] = A1 / A;
      g[1] = A2 / A;
      g[2] = 1.0 - g[0];
      g[3] = 1.0 - g[1];
    }
    // Eq. 7.
    FEMORAX_HD void area_coordinates(double xi, double eta, double L[4]) const {
      L[0] = 0.25 * (1.0 - xi) * (g[1] * (1.0 - eta) + g[2] * (1.0 + eta));
      L[1] = 0.25 * (1.0 - eta) * (g[3] * (1.0 - xi) + g[2] * (1.0 + xi));
      L[2] = 0.25 * (1.0 + xi) * (g[0] * (1.0 - eta) + g[3] * (1.0 + eta));
      L[3] = 0.25 * (1.0 + eta) * (g[0] * (1.0 - xi) + g[1] * (1.0 + xi));
    }
    // The gradients of the nodes' shape functions.
    FEMORAX_HD void gradients(const double L[4], double dNdX[4][2]) const {
      double SX = 0.0, SY = 0.0;
      for (int ii = 0; ii < 4; ++ii) {
        const int jj = (ii + 1) % 4, kk = (ii + 2) % 4, mm = (ii + 3) % 4;
        const double t = xi_of(ii) * eta_of(ii) * (3.0 * (L[jj] - L[mm]) + (g[jj] - g[kk]));
        SX += b[ii] * t;
        SY += c[ii] * t;
      }
      const double d = 1.0 + g[0] * g[2] + g[1] * g[3];
      for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4, k = (i + 2) % 4;
        const double t = xi_of(i) * eta_of(i) * g[k];
        dNdX[i][0] = (b[i] + b[j]) / A / 2.0 + t * SX / 2.0 / A / d;
        dNdX[i][1] = (c[i] + c[j]) / A / 2.0 + t * SY / 2.0 / A / d;
      }
    }
    // The gradient of internal mode i (0, 1), Lk Li: each gives a displacement in x and one in y.
    FEMORAX_HD void mode_gradient(int i, const double L[4], double& NQX, double& NQY) const {
      const int k = i + 2;
      NQX = (b[i] * L[k] + b[k] * L[i]) / A / 2.0;
      NQY = (c[i] * L[k] + c[k] * L[i]) / A / 2.0;
    }
  };

  // computeBdrilling.
  FEMORAX_HD static void drilling(const double dNdX[4][2], double xi, double eta, double Bd[12]) {
    for (int a = 0; a < 4; ++a) {
      Bd[3 * a] = -0.5 * dNdX[a][1];
      Bd[3 * a + 1] = 0.5 * dNdX[a][0];
      Bd[3 * a + 2] = -0.25 * (1.0 + xi_of(a) * xi) * (1.0 + eta_of(a) * eta);
    }
  }

  FEMORAX_HD static void points(const Frame& f, Point (&pt)[NGP]) {
    const Agqi agq(f);
    double L[4], dNdX[4][2], Bd0[12], mean[2][2] = {}, whole = 0.0;
    agq.area_coordinates(0.0, 0.0, L);
    agq.gradients(L, dNdX);
    drilling(dNdX, 0.0, 0.0, Bd0);

    // MITC4: the strains at the middle of the sides 4-1, 1-2, 2-3, 3-4 from (w, rx, ry) of the side's nodes i, j: the
    // difference of w and the mean rotation along the side.
    constexpr int side_i[4] = {0, 0, 1, 3}, side_j[4] = {3, 1, 2, 2};
    double tie[4][12] = {};
    for (int t = 0; t < 4; ++t) {
      const int i = side_i[t], j = side_j[t];
      const double dx = f.x[j] - f.x[i], dy = f.y[j] - f.y[i];
      tie[t][3 * i] = -0.5;
      tie[t][3 * j] = 0.5;
      tie[t][3 * i + 1] = tie[t][3 * j + 1] = -dy * 0.25;
      tie[t][3 * i + 2] = tie[t][3 * j + 2] = dx * 0.25;
    }
    const double *X = f.x, *Y = f.y;
    const double Ax = -X[0] + X[1] + X[2] - X[3], Bx = X[0] - X[1] + X[2] - X[3], Cx = -X[0] - X[1] + X[2] + X[3];
    const double Ay = -Y[0] + Y[1] + Y[2] - Y[3], By = Y[0] - Y[1] + Y[2] - Y[3], Cy = -Y[0] - Y[1] + Y[2] + Y[3];
    // The angles of the natural axes: Alpha of xi, Beta of eta, as sines and cosines.
    const double la = std::sqrt(Ax * Ax + Ay * Ay), lc = std::sqrt(Cx * Cx + Cy * Cy);
    const double sin_a = Ay / la, cos_a = Ax / la, sin_b = Cy / lc, cos_b = Cx / lc;

    for (int g = 0; g < NGP; ++g) {
      Point& s = pt[g];
      double xi, eta;
      gauss(g, xi, eta);
      const double detJ = jacobian(f, xi, eta);
      s.dA = detJ;
      whole += detJ;
      agq.area_coordinates(xi, eta, L);
      agq.gradients(L, dNdX);
      drilling(dNdX, xi, eta, s.Bd);
      const double full = std::sqrt(DRILL_STAB), centre = std::sqrt(1.0 - DRILL_STAB);
      for (int i = 0; i < 12; ++i) s.Bd[i] = full * s.Bd[i] + centre * Bd0[i];
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 12; ++k) s.Bm[i][k] = s.Bb[i][k] = 0.0;
      for (int a = 0; a < 4; ++a) {
        const double dx = dNdX[a][0], dy = dNdX[a][1];
        s.Bm[0][3 * a] = dx;
        s.Bm[1][3 * a + 1] = dy;
        s.Bm[2][3 * a] = dy;
        s.Bm[2][3 * a + 1] = dx;
        s.Bb[0][3 * a + 2] = -dx;
        s.Bb[1][3 * a + 1] = dy;
        s.Bb[2][3 * a + 1] = dx;
        s.Bb[2][3 * a + 2] = -dy;
      }
      for (int m = 0; m < 2; ++m) {
        double NQX, NQY;
        agq.mode_gradient(m, L, NQX, NQY);
        s.Bq[0][2 * m] = NQX;  // the mean is taken off below
        s.Bq[1][2 * m] = NQY;
        mean[m][0] += NQX * detJ;
        mean[m][1] += NQY * detJ;
      }
      // The natural shears at the point: interpolated from the sides, then along x and y.
      const double tx = Cx + xi * Bx, ty = Cy + xi * By, ux = Ax + eta * Bx, uy = Ay + eta * By;
      const double t1 = std::sqrt(tx * tx + ty * ty) / (8.0 * detJ), t2 = std::sqrt(ux * ux + uy * uy) / (8.0 * detJ);
      for (int k = 0; k < 12; ++k) {
        const double n0 = ((1.0 - eta) * tie[1][k] + (1.0 + eta) * tie[3][k]) * t1;
        const double n1 = ((1.0 - xi) * tie[0][k] + (1.0 + xi) * tie[2][k]) * t2;
        s.Bs[0][k] = sin_b * n0 - sin_a * n1;
        s.Bs[1][k] = -cos_b * n0 + cos_a * n1;
      }
    }
    for (int g = 0; g < NGP; ++g)
      for (int m = 0; m < 2; ++m) {
        const double nx = pt[g].Bq[0][2 * m] - mean[m][0] / whole, ny = pt[g].Bq[1][2 * m] - mean[m][1] / whole;
        pt[g].Bq[0][2 * m] = nx;
        pt[g].Bq[1][2 * m] = 0.0;
        pt[g].Bq[2][2 * m] = ny;
        pt[g].Bq[0][2 * m + 1] = 0.0;
        pt[g].Bq[1][2 * m + 1] = ny;
        pt[g].Bq[2][2 * m + 1] = nx;
      }
  }
};

template <class Sec>
using FourNodeShell = ShellOf<FourNodeShellShape, Sec>;

}  // namespace femorax
