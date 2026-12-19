// Reference driver for OpenSees PML3DVISCOUS (`element PML` in 3D): the five element matrices M, C,
// K, G, H of SRC/element/PML/pml_3d.f, one element in a real Domain.
//
//   pml_element <out_dir>
//
// For each case (geometry, reference point and normal as the General mesh type gives them, the
// stretch exponent m: 27 or 64 Gauss points, Rayleigh factors) it records the matrices that
// PML3DVISCOUS::calculateMatrices forms, in the element's DOF order (node by node: ux uy uz S11
// S22 S33 S12 S13 S23): 72 rows of M, then of C, K, G and H, 72 columns each. Output:
// <out_dir>/PML3D_<case>.txt (format: driver_common.hpp).
//
// The matrices are private static arrays of PML3DVISCOUS without an accessor (getTangentStiff gives
// K + eta dt/beta G + keisi dt^2/beta H only), so this driver includes the class with its private
// members made public; OpenSees itself is unchanged.

#include "driver_common.hpp"

#include <Domain.h>
#include <ElasticIsotropicMaterial.h>
#include <Matrix.h>
#include <Node.h>

#define private public
#include <PML3DVISCOUS.h>
#undef private

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
  std::string name;
  std::array<std::array<double, 3>, 8> x;
  std::array<double, 3> xref, normal;
  double m;
  double alphaM, betaK, betaK0, betaKc;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: pml_element <out_dir>\n");
    return 2;
  }
  const std::string out = argv[1];
  const double E = 1.2e8, nu = 0.3, rho = 2000.0, L = 3.0, R = 1.0e-8;
  // A cube of 1 m beyond the x face of a box at x = 5 (the layer is 3 m thick), and a distorted
  // hexahedron in a corner region.
  const std::array<std::array<double, 3>, 8> cube = {{{5.5, 0, -2}, {6.5, 0, -2}, {6.5, 1, -2}, {5.5, 1, -2},
                                                       {5.5, 0, -1}, {6.5, 0, -1}, {6.5, 1, -1}, {5.5, 1, -1}}};
  const std::array<std::array<double, 3>, 8> skew = {{{5.2, 4.1, -9.3}, {6.4, 4.0, -9.1}, {6.6, 5.3, -9.4},
                                                       {5.1, 5.2, -9.2}, {5.3, 4.2, -8.0}, {6.5, 3.9, -8.2},
                                                       {6.3, 5.1, -7.9}, {5.0, 5.0, -8.1}}};
  const std::vector<Case> cases = {
      {"face_x", cube, {5.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 2.0, 0.0, 0.0, 0.0, 0.0},
      {"face_x_damped", cube, {5.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 2.0, 0.12, 8.0e-4, 0.0, 0.0},
      {"corner_skew", skew, {5.0, 4.0, -7.5}, {1.0, 1.0, -1.0}, 2.0, 0.0, 0.0, 0.0, 0.0},
      {"corner_skew_damped", skew, {5.0, 4.0, -7.5}, {1.0, 1.0, -1.0}, 2.0, 0.3, 2.0e-4, 5.0e-4, 1.0e-4},
      {"edge_m3", skew, {5.0, 4.0, 0.0}, {1.0, 1.0, 0.0}, 3.0, 0.1, 1.0e-4, 0.0, 0.0},
      {"regular", cube, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 2.0, 0.05, 1.0e-3, 0.0, 0.0},
  };
  for (const Case& cs : cases) {
    Domain domain;
    for (int a = 0; a < 8; ++a) domain.addNode(new Node(a + 1, 9, cs.x[a][0], cs.x[a][1], cs.x[a][2]));
    ElasticIsotropicMaterial mat(1, E, nu, rho);
    const double Cp = std::sqrt(E * (1.0 - nu) / rho / (1.0 + nu) / (1.0 - 2.0 * nu));
    double alpha_0 = ((cs.m + 1) * L) / (2.0 * L) * std::log10(1.0 / R);
    double beta_0 = ((cs.m + 1) * Cp) / (2.0 * L) * std::log10(1.0 / R);
    int nodes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    double Xref[3] = {cs.xref[0], cs.xref[1], cs.xref[2]};
    double Normal[3] = {cs.normal[0], cs.normal[1], cs.normal[2]};
    auto* ele = new PML3DVISCOUS(1, nodes, &mat, L, Xref, Normal, alpha_0, beta_0, false, Cp, cs.m, R, 0.5, 0.25,
                                 1.0 / 12.0, 1.0 / 48.0);
    domain.addElement(ele);
    ele->setRayleighDampingFactors(cs.alphaM, cs.betaK, cs.betaK0, cs.betaKc);
    ele->calculateMatrices();
    char buf[256];
    std::vector<std::string> header;
    std::snprintf(buf, sizeof(buf), "E %.17g nu %.17g rho %.17g L %.17g m %.17g alpha0 %.17g beta0 %.17g", E, nu, rho, L,
                  cs.m, alpha_0, beta_0);
    header.push_back(buf);
    std::snprintf(buf, sizeof(buf), "xref %.17g %.17g %.17g normal %.17g %.17g %.17g", Xref[0], Xref[1], Xref[2],
                  Normal[0], Normal[1], Normal[2]);
    header.push_back(buf);
    std::snprintf(buf, sizeof(buf), "rayleigh %.17g %.17g %.17g %.17g", cs.alphaM, cs.betaK, cs.betaK0, cs.betaKc);
    header.push_back(buf);
    std::string coords = "coords";
    for (int a = 0; a < 8; ++a)
      for (int d = 0; d < 3; ++d) {
        std::snprintf(buf, sizeof(buf), " %.17g", cs.x[a][d]);
        coords += buf;
      }
    header.push_back(coords);
    std::vector<std::string> columns;
    for (int j = 0; j < 72; ++j) columns.push_back("c" + std::to_string(j));
    refdrv::Writer w(out + "/PML3D_" + cs.name + ".txt", header, columns);
    for (const double* Mx : {PML3DVISCOUS::M, PML3DVISCOUS::C, PML3DVISCOUS::K, PML3DVISCOUS::G, PML3DVISCOUS::H}) {
      // The arrays are column-major (OpenSees' Matrix wraps them as data(i + j * n)).
      for (int i = 0; i < 72; ++i) {
        std::vector<double> row(72);
        for (int j = 0; j < 72; ++j) row[static_cast<std::size_t>(j)] = Mx[i + j * 72];
        w.row(row);
      }
    }
    domain.removeElement(1);
    delete ele;
  }
  return 0;
}
