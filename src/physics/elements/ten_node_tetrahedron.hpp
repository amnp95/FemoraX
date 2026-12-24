#pragma once

// TenNodeTetrahedron: 10-node tetrahedron with quadratic shape functions, edges straight or curved, 4 Gauss points.
//
// Port of OpenSees SRC/element/tetrahedron/TenNodeTetrahedron.cpp, OpenSees commit
// 7c26b36b711664930be16e585a7daa82d6a5a918 (with its fixes of October 2026: the integration weights and the full Jacobian
// of curved elements). This file has the shape; the rest is SolidElement's (solid_element.hpp). Names follow the
// original's shp3d (zeta, Jx, Jy, Jz, a, b, c, Jdet: Felippa, AFEM, chapter 17).
//
// Nodes, as OpenSees' TenNodeTetrahedron (gmsh's order): corners 1 to 4 with (n2 - n1, n3 - n1, n4 - n1) right-handed;
// then the edges 1-2, 2-3, 3-1, 1-4, 3-4, 2-4. OpenSees' TenNodeTetrahedronStd (VTK's order) has the last two swapped;
// a model has them in this order.
// Mass: consistent (massType 0) is OpenSees', with the stiffness' 4 points; lumped (massType 1, every explicit stage)
// Hinton, Rock and Zienkiewicz' (1976): the consistent mass' diagonal scaled to the total mass, 1/36 of it at a corner
// and 4/27 at an edge node (the row sums would be negative at the corners). OpenSees has no lumped form
// (docs/deviations.md, "Tetrahedra").

#include <cmath>
#include <type_traits>

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/elements/solid_element.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct Tet10CornerPoint;

struct Tet10Shape {
  // What a thread keeps of a point: a GPU the corner coordinates' gradients, a host every node's values (OpenSees' bits).
  using Point = std::conditional_t<FEMORAX_GPU_BUILD != 0, Tet10CornerPoint, NodalPoint<Tet10Shape>>;
  static constexpr int NNODE = 10;
  static constexpr int NGP = 4;

  // Natural coordinates of point gp, zeta[3] = 1 - the others: alpha at corner gp, beta at the others. Weight 1/24.
  FEMORAX_HD static void gauss_point(int gp, double zeta[4]) {
    const double alpha = (5.0 + 3.0 * std::sqrt(5.0)) / 20.;
    const double beta = (5.0 - std::sqrt(5.0)) / 20.;
    for (int i = 0; i < 3; ++i) zeta[i] = i == gp ? alpha : beta;
    zeta[3] = 1 - zeta[0] - zeta[1] - zeta[2];
  }

  // The cofactors of the 4x4 Jacobian [1 1 1 1; Jx; Jy; Jz] (17.24), cof[d][k], and its determinant: cof / Jdet are the
  // gradients dzeta_k / dx_d.
  FEMORAX_HD static void cofactors(const double J[3][4], double cof[3][4], double& Jdet) {
    const double Jx1 = J[0][0], Jx2 = J[0][1], Jx3 = J[0][2], Jx4 = J[0][3];
    const double Jy1 = J[1][0], Jy2 = J[1][1], Jy3 = J[1][2], Jy4 = J[1][3];
    const double Jz1 = J[2][0], Jz2 = J[2][1], Jz3 = J[2][2], Jz4 = J[2][3];

    // The rows a, b, c of (17.24).
    const double c[3][4] = {
        {Jy2 * (Jz4 - Jz3) - Jy3 * (Jz4 - Jz2) + Jy4 * (Jz3 - Jz2),
         -Jy1 * (Jz4 - Jz3) + Jy3 * (Jz4 - Jz1) - Jy4 * (Jz3 - Jz1),
         Jy1 * (Jz4 - Jz2) - Jy2 * (Jz4 - Jz1) + Jy4 * (Jz2 - Jz1),
         -Jy1 * (Jz3 - Jz2) + Jy2 * (Jz3 - Jz1) - Jy3 * (Jz2 - Jz1)},
        {-Jx2 * (Jz4 - Jz3) + Jx3 * (Jz4 - Jz2) - Jx4 * (Jz3 - Jz2),
         Jx1 * (Jz4 - Jz3) - Jx3 * (Jz4 - Jz1) + Jx4 * (Jz3 - Jz1),
         -Jx1 * (Jz4 - Jz2) + Jx2 * (Jz4 - Jz1) - Jx4 * (Jz2 - Jz1),
         Jx1 * (Jz3 - Jz2) - Jx2 * (Jz3 - Jz1) + Jx3 * (Jz2 - Jz1)},
        {Jx2 * (Jy4 - Jy3) - Jx3 * (Jy4 - Jy2) + Jx4 * (Jy3 - Jy2),
         -Jx1 * (Jy4 - Jy3) + Jx3 * (Jy4 - Jy1) - Jx4 * (Jy3 - Jy1),
         Jx1 * (Jy4 - Jy2) - Jx2 * (Jy4 - Jy1) + Jx4 * (Jy2 - Jy1),
         -Jx1 * (Jy3 - Jy2) + Jx2 * (Jy3 - Jy1) - Jx3 * (Jy2 - Jy1)}};

    const double t1 = Jx2 - Jx1, t2 = Jx3 - Jx1, t3 = Jx4 - Jx1;
    const double t4 = Jy2 - Jy1, t5 = Jy3 - Jy1, t6 = Jy4 - Jy1;
    const double t7 = Jz2 - Jz1, t8 = Jz3 - Jz1, t9 = Jz4 - Jz1;
    Jdet = t1 * (t5 * t9 - t6 * t8) - t2 * (t4 * t9 - t6 * t7) + t3 * (t4 * t8 - t5 * t7);
    for (int d = 0; d < 3; ++d)
      for (int k = 0; k < 4; ++k) cof[d][k] = c[d][k];
  }

  // TenNodeTetrahedron::shp3d; dvol = wg * Jdet.
  FEMORAX_HD static void point_geometry(const double xl[3][10], int gp, double shp[4][10], double& dvol) {
    double zeta[4];
    gauss_point(gp, zeta);

    // dN[i][k] = dN_i / dzeta_k
    double dN[10][4] = {};
    for (int k = 0; k < 4; ++k) dN[k][k] = 4 * zeta[k] - 1;
    for (int i = 4; i < 10; ++i) {
      const int p = edge(i, 0), q = edge(i, 1);
      dN[i][p] = 4 * zeta[q];
      dN[i][q] = 4 * zeta[p];
    }

    // Terms of the Jacobian (17.12): J[d][k] = sum_i x_i dN_i / dzeta_k
    double J[3][4];
    for (int d = 0; d < 3; ++d)
      for (int k = 0; k < 4; ++k) {
        double sum = xl[d][0] * dN[0][k];
        for (int i = 1; i < 10; ++i) sum += xl[d][i] * dN[i][k];
        J[d][k] = sum;
      }
    double cof[3][4], Jdet;
    cofactors(J, cof, Jdet);

    const double rJdet = 1 / Jdet;
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < 10; ++i) {
        const double* c = cof[d];
        shp[d][i] = rJdet * (dN[i][0] * c[0] + dN[i][1] * c[1] + dN[i][2] * c[2] + dN[i][3] * c[3]);
      }
    values_at(zeta, shp[3]);
    const double wg = 1.0 / 24.0;
    dvol = wg * Jdet;
  }

  FEMORAX_HD static void shape_values(int gp, double N[10]) {
    double zeta[4];
    gauss_point(gp, zeta);
    values_at(zeta, N);
  }

  static constexpr bool ROW_SUM_LUMPING = false;
  FEMORAX_HD static double lumping_weight(int j) { return j < 4 ? 1.0 / 36.0 : 4.0 / 27.0; }

  FEMORAX_HD static void average_stress(const double (*sig)[6], double out[6]) {
    for (int c = 0; c < 6; ++c) out[c] = 0.25 * (sig[0][c] + sig[1][c] + sig[2][c] + sig[3][c]);
  }
  FEMORAX_HD static void average_strain(const double (*eps)[6], double out[6]) { average_stress(eps, out); }

  // The corners (0 to 3) that edge node i (4 to 9) lies between, in the order OpenSees multiplies them: one hexadecimal
  // digit an edge, from the right.
  FEMORAX_HD static int edge(int i, int end) { return ((end == 0 ? 0x120210 : 0x333021) >> (4 * (i - 4))) & 0xf; }

 private:
  FEMORAX_HD static void values_at(const double zeta[4], double N[10]) {
    for (int i = 0; i < 4; ++i) N[i] = zeta[i] * (2 * zeta[i] - 1);
    for (int i = 4; i < 10; ++i) N[i] = 4 * zeta[edge(i, 0)] * zeta[edge(i, 1)];
  }
};

// The 10-node tetrahedron's shape functions at a Gauss point from the gradients g[d][k] = dzeta_k / dx_d of its four
// corner coordinates (17.24): dN_i/dx = (4 zeta_i - 1) grad zeta_i at a corner and 4 (zeta_q grad zeta_p + zeta_p grad
// zeta_q) at the middle of an edge p-q, straight or curved. Ten doubles stand for the 31 of NodalPoint, in the geometry
// cache and in a GPU thread's registers, and a displacement gradient takes four nodal sums a component, not ten. The
// same values to rounding.
struct Tet10CornerPoint {
  static constexpr int NNODE = 10;
  static constexpr int NSTORED = 10;

  double g[3][4];
  double dvol;
  int gp;

  FEMORAX_HD void form(const double xl[3][NNODE], int point) {
    gp = point;
    double J[3][4], cof[3][4], Jdet;
    for (int d = 0; d < 3; ++d) zeta_derivatives([&](int i) { return xl[d][i]; }, J[d]);
    Tet10Shape::cofactors(J, cof, Jdet);
    const double rJdet = 1 / Jdet;
    for (int d = 0; d < 3; ++d)
      for (int k = 0; k < 3; ++k) g[d][k] = rJdet * cof[d][k];
    fourth();
    dvol = Jdet / 24.0;
  }
  FEMORAX_HD void store(Strided<double> s) const {
    for (int k = 0; k < 9; ++k) s[k] = g[k / 3][k % 3];
    s[9] = dvol;
  }
  FEMORAX_HD void load(int point, Strided<const double> s) {
    gp = point;
    for (int k = 0; k < 9; ++k) g[k / 3][k % 3] = s[k];
    fourth();
    dvol = s[9];
  }

  // dN_j/dx_d and N_j.
  FEMORAX_HD double dN(int d, int j) const {
    if (j < 4) return (4 * zeta(j) - 1) * g[d][j];
    const int p = Tet10Shape::edge(j, 0), q = Tet10Shape::edge(j, 1);
    return 4 * zeta(q) * g[d][p] + 4 * zeta(p) * g[d][q];
  }
  FEMORAX_HD double N(int j) const {
    if (j < 4) return zeta(j) * (2 * zeta(j) - 1);
    return 4 * zeta(Tet10Shape::edge(j, 0)) * zeta(Tet10Shape::edge(j, 1));
  }

  // H[a][d] = du_a/dx_d of the nodal values u.
  FEMORAX_HD void gradient(const double u[3 * NNODE], double H[3][3]) const {
    unrolled_for<3>([&](int a) {
      double w[4];
      zeta_derivatives([&](int i) { return u[3 * i + a]; }, w);
      for (int d = 0; d < 3; ++d) H[a][d] = g[d][0] * w[0] + g[d][1] * w[1] + g[d][2] * w[2] + g[d][3] * w[3];
    });
  }

 private:
  // Corner coordinate k at the point: alpha at corner gp, beta at the others.
  FEMORAX_HD double zeta(int k) const { return k == gp ? 0.58541019662496845446 : 0.13819660112501051518; }

  // The four corner gradients add up to zero.
  FEMORAX_HD void fourth() {
    for (int d = 0; d < 3; ++d) g[d][3] = -(g[d][0] + g[d][1] + g[d][2]);
  }

  // w[k] = sum_i f(i) dN_i/dzeta_k: the corner's own value and the three edges that end at it.
  template <class Nodal>
  FEMORAX_HD void zeta_derivatives(const Nodal& f, double w[4]) const {
    const double z0 = 4 * zeta(0), z1 = 4 * zeta(1), z2 = 4 * zeta(2), z3 = 4 * zeta(3);
    const double f01 = f(4), f12 = f(5), f20 = f(6), f03 = f(7), f23 = f(8), f13 = f(9);
    w[0] = (z0 - 1) * f(0) + z1 * f01 + z2 * f20 + z3 * f03;
    w[1] = (z1 - 1) * f(1) + z0 * f01 + z2 * f12 + z3 * f13;
    w[2] = (z2 - 1) * f(2) + z1 * f12 + z0 * f20 + z3 * f23;
    w[3] = (z3 - 1) * f(3) + z0 * f03 + z2 * f23 + z1 * f13;
  }
};

template <class Mat>
using TenNodeTetrahedron = SolidElement<Tet10Shape, Mat>;

}  // namespace femorax
