#pragma once

// FourNodeTetrahedron: 4-node tetrahedron with linear shape functions and one Gauss point at its centre.
//
// Port of OpenSees SRC/element/tetrahedron/FourNodeTetrahedron.cpp (command FourNodeTetrahedron, alias SSPtet), OpenSees
// commit 7c26b36b711664930be16e585a7daa82d6a5a918. This file has the shape; the rest is SolidElement's
// (solid_element.hpp). Names follow the original's shp3d (Jdet, a1..c4: Felippa's formulas).
//
// Nodes: with (n2 - n1, n3 - n1, n4 - n1) right-handed, Jdet = 6 V > 0.
// Mass: consistent (massType 0) is OpenSees' one-point rule, rho V / 16 between every two nodes; lumped (massType 1,
// every explicit stage) rho V / 4 a node. OpenSees has no lumped form (docs/deviations.md, "Tetrahedra").
// The strain is constant in the element, so it locks where the soil deforms at constant volume (undrained clay, plastic
// flow) and in bending: TenNodeTetrahedron is the element for those.

#include "physics/elements/solid_element.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct Tet4Shape {
  using Point = NodalPoint<Tet4Shape>;
  static constexpr int NNODE = 4;
  static constexpr int NGP = 1;

  // FourNodeTetrahedron::shp3d at the Gauss point (1/4, 1/4, 1/4), weight 1/6: dvol = wg * Jdet, the volume.
  FEMORAX_HD static void point_geometry(const double xl[3][4], int gp, double shp[4][4], double& dvol) {
    const double x12 = xl[0][0] - xl[0][1], x13 = xl[0][0] - xl[0][2], x14 = xl[0][0] - xl[0][3];
    const double x23 = xl[0][1] - xl[0][2], x24 = xl[0][1] - xl[0][3], x34 = xl[0][2] - xl[0][3];
    const double x21 = -x12, x31 = -x13, x32 = -x23, x42 = -x24, x43 = -x34;

    const double y12 = xl[1][0] - xl[1][1], y13 = xl[1][0] - xl[1][2], y14 = xl[1][0] - xl[1][3];
    const double y23 = xl[1][1] - xl[1][2], y24 = xl[1][1] - xl[1][3], y34 = xl[1][2] - xl[1][3];
    const double y21 = -y12, y31 = -y13, y32 = -y23, y42 = -y24, y43 = -y34;

    const double z12 = xl[2][0] - xl[2][1], z13 = xl[2][0] - xl[2][2], z14 = xl[2][0] - xl[2][3];
    const double z23 = xl[2][1] - xl[2][2], z24 = xl[2][1] - xl[2][3], z34 = xl[2][2] - xl[2][3];
    const double z21 = -z12, z31 = -z13, z32 = -z23, z42 = -z24, z43 = -z34;

    const double Jdet = x21 * (y23 * z34 - y34 * z23) + x32 * (y34 * z12 - y12 * z34) + x43 * (y12 * z23 - y23 * z12);

    const double a1 = y42 * z32 - y32 * z42, b1 = x32 * z42 - x42 * z32, c1 = x42 * y32 - x32 * y42;
    const double a2 = y31 * z43 - y34 * z13, b2 = x43 * z31 - x13 * z34, c2 = x31 * y43 - x34 * y13;
    const double a3 = y24 * z14 - y14 * z24, b3 = x14 * z24 - x24 * z14, c3 = x24 * y14 - x14 * y24;
    const double a4 = y13 * z21 - y12 * z31, b4 = x21 * z13 - x31 * z12, c4 = x13 * y21 - x12 * y31;

    shp[0][0] = a1 / Jdet;
    shp[0][1] = a2 / Jdet;
    shp[0][2] = a3 / Jdet;
    shp[0][3] = a4 / Jdet;

    shp[1][0] = b1 / Jdet;
    shp[1][1] = b2 / Jdet;
    shp[1][2] = b3 / Jdet;
    shp[1][3] = b4 / Jdet;

    shp[2][0] = c1 / Jdet;
    shp[2][1] = c2 / Jdet;
    shp[2][2] = c3 / Jdet;
    shp[2][3] = c4 / Jdet;

    shape_values(gp, shp[3]);
    const double wg = 1.0 / 6.0;
    dvol = wg * Jdet;
  }

  FEMORAX_HD static void shape_values(int, double N[4]) { N[0] = N[1] = N[2] = N[3] = 0.25; }

  static constexpr bool ROW_SUM_LUMPING = true;

  FEMORAX_HD static void average_stress(const double (*sig)[6], double out[6]) {
    for (int c = 0; c < 6; ++c) out[c] = sig[0][c];
  }
  FEMORAX_HD static void average_strain(const double (*eps)[6], double out[6]) { average_stress(eps, out); }
};

template <class Mat>
using FourNodeTetrahedron = SolidElement<Tet4Shape, Mat>;

}  // namespace femorax
