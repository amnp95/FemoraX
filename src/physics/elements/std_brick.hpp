#pragma once

// stdBrick: 8-node trilinear brick, 2x2x2 Gauss integration.
//
// Port of OpenSees SRC/element/brick/Brick.cpp and shp3d.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea. Names follow the original (xl, shp, xsj,
// dvol, sg, wg, b, massType, ...) so the two can be read side by side.
//
// This file has the brick's own part: its shape functions and Gauss points (shp3d at Gauss point gp, dvol = wg * xsj),
// its row-sum lumping and its averages for recorders. The rest is SolidElement's (solid_element.hpp).
//
// Gauss points are numbered as in OpenSees: gp = 4*i + 2*j + k with natural coordinates
// (sg[i], sg[j], sg[k]), sg = {-1/sqrt(3), +1/sqrt(3)}, weights 1.

#include <cmath>

#include "physics/elements/solid_element.hpp"
#include "physics/macros.hpp"

namespace femorax {

namespace brick_detail {

// shp3d.cpp: shape functions and global derivatives at natural point ss.
//   shp[0][i] = dN_i/dx, shp[1][i] = dN_i/dy, shp[2][i] = dN_i/dz, shp[3][i] = N_i
FEMORAX_HD inline void shp3d(const double ss[3], double& xsj, double shp[4][8],
                             const double xl[3][8]) {
  double rxsj, ap1, am1, ap2, am2, ap3, am3, c1, c2, c3;
  double xs[3][3];
  double ad[3][3];

  ap1 = 1.0 + ss[0];
  am1 = 1.0 - ss[0];
  ap2 = 1.0 + ss[1];
  am2 = 1.0 - ss[1];
  ap3 = 1.0 + ss[2];
  am3 = 1.0 - ss[2];

  // ( - , - )
  c1 = 0.125 * am1 * am2;
  c2 = 0.125 * am2 * am3;
  c3 = 0.125 * am1 * am3;
  shp[0][0] = -c2;
  shp[0][1] = c2;
  shp[1][0] = -c3;
  shp[1][3] = c3;
  shp[2][0] = -c1;
  shp[2][4] = c1;
  shp[3][0] = c1 * am3;
  shp[3][4] = c1 * ap3;

  // ( + , + )
  c1 = 0.125 * ap1 * ap2;
  c2 = 0.125 * ap2 * ap3;
  c3 = 0.125 * ap1 * ap3;
  shp[0][7] = -c2;
  shp[0][6] = c2;
  shp[1][5] = -c3;
  shp[1][6] = c3;
  shp[2][2] = -c1;
  shp[2][6] = c1;
  shp[3][2] = c1 * am3;
  shp[3][6] = c1 * ap3;

  // ( - , + )
  c1 = 0.125 * am1 * ap2;
  c2 = 0.125 * am2 * ap3;
  c3 = 0.125 * am1 * ap3;
  shp[0][4] = -c2;
  shp[0][5] = c2;
  shp[1][4] = -c3;
  shp[1][7] = c3;
  shp[2][3] = -c1;
  shp[2][7] = c1;
  shp[3][3] = c1 * am3;
  shp[3][7] = c1 * ap3;

  // ( + , - )
  c1 = 0.125 * ap1 * am2;
  c2 = 0.125 * ap2 * am3;
  c3 = 0.125 * ap1 * am3;
  shp[0][3] = -c2;
  shp[0][2] = c2;
  shp[1][1] = -c3;
  shp[1][2] = c3;
  shp[2][1] = -c1;
  shp[2][5] = c1;
  shp[3][1] = c1 * am3;
  shp[3][5] = c1 * ap3;

  // Jacobian
  for (int j = 0; j < 3; j++) {
    xs[j][0] = (xl[j][1] - xl[j][0]) * shp[0][1] + (xl[j][2] - xl[j][3]) * shp[0][2] +
               (xl[j][5] - xl[j][4]) * shp[0][5] + (xl[j][6] - xl[j][7]) * shp[0][6];

    xs[j][1] = (xl[j][2] - xl[j][1]) * shp[1][2] + (xl[j][3] - xl[j][0]) * shp[1][3] +
               (xl[j][6] - xl[j][5]) * shp[1][6] + (xl[j][7] - xl[j][4]) * shp[1][7];

    xs[j][2] = (xl[j][4] - xl[j][0]) * shp[2][4] + (xl[j][5] - xl[j][1]) * shp[2][5] +
               (xl[j][6] - xl[j][2]) * shp[2][6] + (xl[j][7] - xl[j][3]) * shp[2][7];
  }

  // Adjoint
  ad[0][0] = xs[1][1] * xs[2][2] - xs[1][2] * xs[2][1];
  ad[0][1] = xs[2][1] * xs[0][2] - xs[2][2] * xs[0][1];
  ad[0][2] = xs[0][1] * xs[1][2] - xs[0][2] * xs[1][1];

  ad[1][0] = xs[1][2] * xs[2][0] - xs[1][0] * xs[2][2];
  ad[1][1] = xs[2][2] * xs[0][0] - xs[2][0] * xs[0][2];
  ad[1][2] = xs[0][2] * xs[1][0] - xs[0][0] * xs[1][2];

  ad[2][0] = xs[1][0] * xs[2][1] - xs[1][1] * xs[2][0];
  ad[2][1] = xs[2][0] * xs[0][1] - xs[2][1] * xs[0][0];
  ad[2][2] = xs[0][0] * xs[1][1] - xs[0][1] * xs[1][0];

  // Determinant and inverse
  xsj = xs[0][0] * ad[0][0] + xs[0][1] * ad[1][0] + xs[0][2] * ad[2][0];
  rxsj = 1.0 / xsj;

  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++) xs[i][j] = ad[i][j] * rxsj;

  // Global derivatives
  for (int k = 0; k < 8; k++) {
    c1 = shp[0][k] * xs[0][0] + shp[1][k] * xs[1][0] + shp[2][k] * xs[2][0];
    c2 = shp[0][k] * xs[0][1] + shp[1][k] * xs[1][1] + shp[2][k] * xs[2][1];
    c3 = shp[0][k] * xs[0][2] + shp[1][k] * xs[1][2] + shp[2][k] * xs[2][2];

    shp[0][k] = c1;
    shp[1][k] = c2;
    shp[2][k] = c3;
  }
}

}  // namespace brick_detail

// The brick's shape (SolidElement's Shape).
struct Brick8Shape {
  using Point = NodalPoint<Brick8Shape>;
  static constexpr int NNODE = 8;
  static constexpr int NGP = 8;

  // shp3d at Gauss point gp = 4*i + 2*j + k; dvol = wg[gp] * xsj with wg = 1.
  FEMORAX_HD static void point_geometry(const double xl[3][8], int gp, double shp[4][8], double& dvol) {
    const double one_over_root3 = 1.0 / std::sqrt(3.0);  // Brick::one_over_root3
    const double sg[2] = {-one_over_root3, one_over_root3};
    const double gaussPoint[3] = {sg[(gp >> 2) & 1], sg[(gp >> 1) & 1], sg[gp & 1]};
    double xsj;
    brick_detail::shp3d(gaussPoint, xsj, shp, xl);
    const double wg = 1.0;
    dvol = wg * xsj;
  }

  // shp3d's shp[3][*] at point gp, with the same arithmetic.
  FEMORAX_HD static void shape_values(int gp, double N[8]) {
    const double one_over_root3 = 1.0 / std::sqrt(3.0);
    const double sg[2] = {-one_over_root3, one_over_root3};
    const double ss[3] = {sg[(gp >> 2) & 1], sg[(gp >> 1) & 1], sg[gp & 1]};
    const double ap1 = 1.0 + ss[0], am1 = 1.0 - ss[0];
    const double ap2 = 1.0 + ss[1], am2 = 1.0 - ss[1];
    const double ap3 = 1.0 + ss[2], am3 = 1.0 - ss[2];
    double c1 = 0.125 * am1 * am2;
    N[0] = c1 * am3;
    N[4] = c1 * ap3;
    c1 = 0.125 * ap1 * ap2;
    N[2] = c1 * am3;
    N[6] = c1 * ap3;
    c1 = 0.125 * am1 * ap2;
    N[3] = c1 * am3;
    N[7] = c1 * ap3;
    c1 = 0.125 * ap1 * am2;
    N[1] = c1 * am3;
    N[5] = c1 * ap3;
  }

  static constexpr bool ROW_SUM_LUMPING = true;

  // Brick::getResponse 6 and 7 (stress3D6, strain3D6): stress as the sum of sigma * 0.125, strain as the sum divided
  // by 8.
  FEMORAX_HD static void average_stress(const double (*sig)[6], double out[6]) {
    for (int c = 0; c < 6; ++c) out[c] = 0.0;
    for (int i = 0; i < NGP; i++)
      for (int c = 0; c < 6; ++c) out[c] += sig[i][c] * 0.125;
  }
  FEMORAX_HD static void average_strain(const double (*eps)[6], double out[6]) {
    for (int c = 0; c < 6; ++c) out[c] = 0.0;
    for (int i = 0; i < NGP; i++)
      for (int c = 0; c < 6; ++c) out[c] += eps[i][c];
    for (int c = 0; c < 6; ++c) out[c] /= 8.0;
  }
};

template <class Mat>
using StdBrick = SolidElement<Brick8Shape, Mat>;

}  // namespace femorax
