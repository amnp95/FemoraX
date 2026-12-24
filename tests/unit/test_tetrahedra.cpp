// The FourNodeTetrahedron and the TenNodeTetrahedron (docs/design.md, "Tetrahedra"): closed forms on one element, and
// OpenSees' own elements (tests/reference/drivers/tetrahedron_element.cpp, data in tests/reference/data/element, from
// OpenSees 7c26b36): force with body force, tangent, initial tangent, consistent mass and Rayleigh damping forces.
// Tolerance: the default for element tests, relative 1e-12 of the largest entry (docs/deviations.md).

#include "physics/elements/four_node_tetrahedron.hpp"
#include "physics/elements/ten_node_tetrahedron.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "reference_data.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using femorax::ElasticIsotropic;
using femorax::Rayleigh;
using namespace femorax::test;
using Tet4 = femorax::FourNodeTetrahedron<ElasticIsotropic>;
using Tet10 = femorax::TenNodeTetrahedron<ElasticIsotropic>;
static_assert(femorax::MatrixFreeElement<Tet4> && femorax::ExplicitElement<Tet4>);
static_assert(femorax::MatrixFreeElement<Tet10> && femorax::ExplicitElement<Tet10>);

const ElasticIsotropic::Params kSoil{377000.0, 0.3, 2.0};
constexpr double kCorners[4][3] = {{3.2, -1.1, -4.0}, {4.9, -0.6, -3.7}, {3.0, 0.9, -4.3}, {3.9, 0.2, -2.6}};
constexpr int kEdges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {2, 3}, {1, 3}};

double corner_volume() {
  double d[3][3];
  for (int a = 0; a < 3; ++a)
    for (int i = 0; i < 3; ++i) d[a][i] = kCorners[a + 1][i] - kCorners[0][i];
  return (d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) +
          d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0])) / 6.0;
}

// The skew element; curve moves the edge nodes off their edges.
template <class E>
struct Nodes {
  double x[E::NNODE][3];
  explicit Nodes(double curve = 0.0) {
    for (int n = 0; n < 4; ++n)
      for (int i = 0; i < 3; ++i) x[n][i] = kCorners[n][i];
    for (int n = 4; n < E::NNODE; ++n)
      for (int i = 0; i < 3; ++i)
        x[n][i] = 0.5 * (kCorners[kEdges[n - 4][0]][i] + kCorners[kEdges[n - 4][1]][i]) + curve * std::sin(3.0 * n + 2.0 * i);
  }
};

template <class E>
typename E::Params params(int mass_type = 0, std::array<double, 3> b = {0, 0, 0}) {
  return {kSoil, {b[0], b[1], b[2]}, mass_type};
}

template <class E>
std::vector<double> force(const Nodes<E>& n, const std::vector<double>& u, const typename E::Params& p) {
  std::vector<double> f(E::NDOF), v(E::NDOF, 0.0);
  E::template compute<false>(p, Rayleigh{}, n.x, u.data(), v.data(), {}, {}, f.data(), nullptr);
  return f;
}

template <class E>
class Tetrahedra : public ::testing::Test {};
using Both = ::testing::Types<Tet4, Tet10>;
TYPED_TEST_SUITE(Tetrahedra, Both);

TYPED_TEST(Tetrahedra, ALinearFieldGivesItsConstantStrainAndRigidMotionNoForce) {
  using E = TypeParam;
  const double A[3][3] = {{1e-3, 2e-4, -3e-4}, {5e-4, -7e-4, 1e-4}, {-2e-4, 3e-4, 4e-4}};
  const double exact[6] = {A[0][0], A[1][1], A[2][2], A[0][1] + A[1][0], A[1][2] + A[2][1], A[0][2] + A[2][0]};
  for (const double curve : {0.0, 0.05}) {
    if (E::NNODE == 4 && curve > 0) continue;
    const Nodes<E> n(curve);
    std::vector<double> lin(E::NDOF), rigid(E::NDOF);
    const double w[3] = {2e-3, -1e-3, 3e-3}, t[3] = {0.3, -0.2, 0.1};
    for (int a = 0; a < E::NNODE; ++a)
      for (int i = 0; i < 3; ++i) {
        lin[3 * a + i] = A[i][0] * n.x[a][0] + A[i][1] * n.x[a][1] + A[i][2] * n.x[a][2];
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        rigid[3 * a + i] = t[i] + w[j] * n.x[a][k] - w[k] * n.x[a][j];
      }
    double xl[3][E::NNODE];
    E::local_coords(n.x, xl);
    for (int gp = 0; gp < E::NGP; ++gp) {
      typename E::PointShape s;
      E::point_geometry(xl, gp, s);
      double eps[6];
      E::point_strain(s, lin.data(), eps);
      for (int c = 0; c < 6; ++c) EXPECT_NEAR(eps[c], exact[c], 1e-16 * 200) << "curve " << curve;
    }
    const auto fl = force<E>(n, lin, params<E>()), fr = force<E>(n, rigid, params<E>());
    double scale = 0;
    for (const double v : fl) scale = std::max(scale, std::abs(v));
    double sum[3] = {};
    for (int a = 0; a < E::NDOF; ++a) {
      EXPECT_NEAR(fr[a], 0.0, 1e-11 * scale);
      sum[a % 3] += fl[a];
    }
    for (const double s : sum) EXPECT_NEAR(s, 0.0, 1e-12 * scale);
  }
}

// A cube of 3 x 3 x 3 cells, each cut into six tetrahedra, its inner corners moved by up to a fifth of a cell; edges
// straight. inner: whether a node is inside the cube.
template <class E>
struct PatchMesh {
  std::vector<std::array<double, 3>> x;
  std::vector<std::array<int, E::NNODE>> elements;
  std::vector<bool> inner;

  PatchMesh() {
    constexpr int n = 3, m = n + 1;
    std::uint64_t seed = 7;
    for (int i = 0; i < m * m * m; ++i) {
      const int g[3] = {i % m, i / m % m, i / (m * m)};
      std::array<double, 3> c{};
      const bool in = g[0] % n && g[1] % n && g[2] % n;
      for (std::size_t d = 0; d < 3; ++d) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        const double r = static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        c[d] = (g[d] + (in ? 0.2 * r : 0.0)) / n;
      }
      x.push_back(c);
    }
    std::map<std::pair<int, int>, int> middle;
    const int order[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};
    for (int cell = 0; cell < n * n * n; ++cell)
      for (int t = 0; t < 6; ++t) {
        int at = cell % n + m * (cell / n % n) + m * m * (cell / (n * n));
        std::array<int, E::NNODE> e{};
        e[0] = at;
        for (std::size_t k = 0; k < 3; ++k) e[k + 1] = at += order[t][k] == 0 ? 1 : order[t][k] == 1 ? m : m * m;
        if (t >= 3) std::swap(e[1], e[2]);  // the odd orders turn the other way round
        for (std::size_t k = 4; k < E::NNODE; ++k) {
          const int a = e[static_cast<std::size_t>(kEdges[k - 4][0])], b = e[static_cast<std::size_t>(kEdges[k - 4][1])];
          const auto [it, fresh] = middle.try_emplace({std::min(a, b), std::max(a, b)}, static_cast<int>(x.size()));
          if (fresh) {
            std::array<double, 3> c{};
            for (std::size_t d = 0; d < 3; ++d) c[d] = 0.5 * (x[static_cast<std::size_t>(a)][d] + x[static_cast<std::size_t>(b)][d]);
            x.push_back(c);
          }
          e[k] = it->second;
        }
        elements.push_back(e);
      }
    for (const auto& c : x) {
      bool in = true;
      for (double v : c) in = in && v > 1e-9 && v < 1 - 1e-9;
      inner.push_back(in);
    }
  }

  // The largest force on an inner node when every node moves with the field, over the largest force on any node of one
  // element: zero when the field, which needs no body force, is a solution of the discrete model too.
  template <class Field>
  double imbalance(const Field& field) const {
    std::vector<double> total(3 * x.size(), 0.0);
    double largest = 0.0;
    for (const auto& e : elements) {
      Nodes<E> nodes;
      std::vector<double> u;
      for (std::size_t a = 0; a < E::NNODE; ++a) {
        const auto& c = x[static_cast<std::size_t>(e[a])];
        for (std::size_t d = 0; d < 3; ++d) nodes.x[a][d] = c[d];
        for (double v : field(c)) u.push_back(v);
      }
      const auto f = force<E>(nodes, u, params<E>());
      for (std::size_t k = 0; k < f.size(); ++k) {
        total[3 * static_cast<std::size_t>(e[k / 3]) + k % 3] += f[k];
        largest = std::max(largest, std::abs(f[k]));
      }
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < total.size(); ++i)
      if (inner[i / 3]) worst = std::max(worst, std::abs(total[i]));
    return worst / largest;
  }
};

// The patch test: a constant strain is a solution on any mesh.
TYPED_TEST(Tetrahedra, PatchTestOnADistortedMesh) {
  const PatchMesh<TypeParam> mesh;
  EXPECT_EQ(mesh.elements.size(), 162u);
  EXPECT_LT(mesh.imbalance([](const std::array<double, 3>& c) {
    return std::array<double, 3>{1e-3 * c[0] + 2e-3 * c[1] - 1e-3 * c[2], 5e-4 * c[0] - 1e-3 * c[1] + 3e-3 * c[2],
                                 2e-3 * c[0] + 1e-3 * c[1] + 7e-4 * c[2]};
  }), 1e-13);
}

// Pure bending: its displacement is quadratic, so the 10-node element has it exactly on any mesh with straight edges;
// the 4-node one does not (it is too stiff there).
TYPED_TEST(Tetrahedra, PureBendingOnADistortedMesh) {
  const double nu = kSoil.v;
  const double r = PatchMesh<TypeParam>().imbalance([&](const std::array<double, 3>& c) {
    const double X = c[0], Y = c[1] - 0.5, Z = c[2] - 0.5;
    return std::array<double, 3>{1e-3 * X * Z, -nu * 1e-3 * Y * Z, -0.5e-3 * (X * X + nu * (Z * Z - Y * Y))};
  });
  if (TypeParam::NNODE == 10) EXPECT_LT(r, 1e-13);
  else EXPECT_GT(r, 1e-3);
}

TYPED_TEST(Tetrahedra, VolumeMassAndWeight) {
  using E = TypeParam;
  const Nodes<E> n;
  const double V = corner_volume(), M = kSoil.rho * V;
  double m[E::NNODE], total = 0;
  E::lumped_mass(params<E>(), n.x, m);
  for (int a = 0; a < E::NNODE; ++a) {
    const double share = E::NNODE == 4 ? 1.0 / 4 : (a < 4 ? 1.0 / 36 : 4.0 / 27);
    EXPECT_NEAR(m[a], share * M, 1e-14 * M);
    total += m[a];
  }
  EXPECT_NEAR(total, M, 1e-14 * M);
  // The consistent mass: symmetric, the element's mass for a translation; lumped: the diagonal above.
  std::vector<double> Me(E::NDOF * E::NDOF), Ml(E::NDOF * E::NDOF);
  E::mass(params<E>(0), n.x, Me.data());
  E::mass(params<E>(1), n.x, Ml.data());
  double sum = 0;
  for (int a = 0; a < E::NDOF; ++a)
    for (int c = 0; c < E::NDOF; ++c) {
      EXPECT_NEAR(Me[a * E::NDOF + c], Me[c * E::NDOF + a], 1e-15 * M);
      if (a % 3 == 1 && c % 3 == 1) sum += Me[a * E::NDOF + c];
      EXPECT_NEAR(Ml[a * E::NDOF + c], a == c ? m[a / 3] : 0.0, 1e-15 * M);
    }
  EXPECT_NEAR(sum, M, 1e-13 * M);
  // The body force adds up to the weight; at the 10-node element's corners a uniform load gives -1/20 of it.
  const auto f = force<E>(n, std::vector<double>(E::NDOF, 0.0), params<E>(0, {0, 0, -19.6}));
  double weight = 0;
  for (int a = 0; a < E::NNODE; ++a) weight -= f[3 * a + 2];
  EXPECT_NEAR(weight, -19.6 * V, 1e-12 * V);
  EXPECT_NEAR(f[2], (E::NNODE == 4 ? 0.25 : -0.05) * 19.6 * V, 1e-12 * V);
}

// The mass kernels' point functions, the mass-proportional damping force and mass() are the same matrix.
TYPED_TEST(Tetrahedra, PointMassFunctionsGiveTheMassMatrix) {
  using E = TypeParam;
  const Nodes<E> n(E::NNODE == 10 ? 0.05 : 0.0);
  std::vector<double> v(E::NDOF), zero(E::NDOF, 0.0);
  for (int a = 0; a < E::NDOF; ++a) v[a] = std::sin(1.7 * a + 0.3);
  double xl[3][E::NNODE];
  E::local_coords(n.x, xl);
  for (const int type : {0, 1}) {
    const auto p = params<E>(type);
    std::vector<double> Me(E::NDOF * E::NDOF), want(E::NDOF, 0.0), got(E::NDOF, 0.0), fd(E::NDOF);
    E::mass(p, n.x, Me.data());
    for (int a = 0; a < E::NDOF; ++a)
      for (int c = 0; c < E::NDOF; ++c) want[a] += Me[a * E::NDOF + c] * v[c];
    for (int gp = 0; gp < E::NGP; ++gp) {
      typename E::PointShape s;
      E::point_geometry(xl, gp, s);
      double vp[3];
      E::point_motion(p, s, v.data(), vp);
      for (int j = 0; j < E::NNODE; ++j) {
        double out[3];
        E::point_mass_apply(p, s, v.data(), vp, j, out);
        for (int q = 0; q < 3; ++q) got[3 * j + q] += out[q];
      }
    }
    Rayleigh damp{};
    damp.alphaM = 0.7;
    E::template compute<false>(p, damp, n.x, zero.data(), v.data(), {}, {}, fd.data(), nullptr);
    const double scale = max_abs(want.data(), E::NDOF);
    for (int a = 0; a < E::NDOF; ++a) {
      EXPECT_NEAR(got[a], want[a], 1e-14 * scale) << "mass type " << type;
      EXPECT_NEAR(fd[a], 0.7 * want[a], 1e-14 * scale) << "mass type " << type;
    }
  }
}

// The stored geometry gives point_geometry's own bits.
TYPED_TEST(Tetrahedra, StoredGeometryIsTheComputedOne) {
  using E = TypeParam;
  const Nodes<E> n(E::NNODE == 10 ? 0.05 : 0.0);
  double xl[3][E::NNODE];
  E::local_coords(n.x, xl);
  for (int gp = 0; gp < E::NGP; ++gp) {
    std::vector<double> g(E::NGEOM);
    typename E::PointShape s, r;
    E::point_store_geometry(xl, gp, femorax::Strided<double>{g.data(), 1});
    E::point_geometry(xl, gp, s);
    E::point_load_geometry(gp, femorax::Strided<const double>{g.data(), 1}, r);
    for (int j = 0; j < E::NNODE; ++j) {
      for (int d = 0; d < 3; ++d) EXPECT_EQ(s.dN(d, j), r.dN(d, j));
      EXPECT_EQ(s.N(j), r.N(j));
    }
    EXPECT_EQ(s.dvol, r.dvol);
  }
}

// What GPU builds keep of a 10-node element's point gives the values at the nodes that hosts keep, on straight and on
// curved edges, and its displacement gradient theirs.
TEST(Tet10Corners, TheCornerGradientsGiveTheNodalValues) {
  using femorax::NodalPoint;
  using femorax::Tet10CornerPoint;
  using femorax::Tet10Shape;
  for (const double curve : {0.0, 0.05}) {
    const Nodes<Tet10> n(curve);
    double xl[3][10], u[30];
    Tet10::local_coords(n.x, xl);
    for (int a = 0; a < 30; ++a) u[a] = std::sin(1.3 * a + 0.4);
    for (int gp = 0; gp < 4; ++gp) {
      NodalPoint<Tet10Shape> want;
      Tet10CornerPoint got, read;
      want.form(xl, gp);
      got.form(xl, gp);
      double g[Tet10CornerPoint::NSTORED], H[3][3], Hw[3][3] = {}, largest = 0;
      got.store(femorax::Strided<double>{g, 1});
      read.load(gp, femorax::Strided<const double>{g, 1});
      got.gradient(u, H);
      EXPECT_NEAR(got.dvol, want.dvol, 1e-14 * want.dvol);
      EXPECT_EQ(got.dvol, read.dvol);
      for (int j = 0; j < 10; ++j)
        for (int d = 0; d < 3; ++d) largest = std::max(largest, std::abs(want.dN(d, j)));
      for (int j = 0; j < 10; ++j) {
        EXPECT_NEAR(got.N(j), want.N(j), 2e-16 * 2);
        for (int d = 0; d < 3; ++d) {
          EXPECT_NEAR(got.dN(d, j), want.dN(d, j), 4e-15 * largest) << "point " << gp << " node " << j;
          EXPECT_EQ(got.dN(d, j), read.dN(d, j));
          for (int a = 0; a < 3; ++a) Hw[a][d] += want.dN(d, j) * u[3 * j + a];
        }
      }
      for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 3; ++d) EXPECT_NEAR(H[a][d], Hw[a][d], 1e-14 * largest);
    }
  }
}

// A quadratic displacement is the 10-node element's own: its strain is exact at every point, and so is the strain
// energy (a quadratic function, which 4 points integrate exactly).
TEST(Tet10Exactness, AQuadraticFieldIsExact) {
  const Nodes<Tet10> n;
  std::vector<double> u(30);
  for (int a = 0; a < 10; ++a) {
    const double *x = n.x[a];
    u[3 * a] = 1e-3 * x[0] * x[1];
    u[3 * a + 1] = 2e-3 * x[2] * x[2];
    u[3 * a + 2] = -1e-3 * x[0] * x[0] + 5e-4 * x[1] * x[2];
  }
  double xl[3][10];
  Tet10::local_coords(n.x, xl);
  for (int gp = 0; gp < 4; ++gp) {
    Tet10::PointShape s;
    Tet10::point_geometry(xl, gp, s);
    double x[3] = {}, eps[6];
    for (int a = 0; a < 10; ++a)
      for (int i = 0; i < 3; ++i) x[i] += s.N(a) * n.x[a][i];
    Tet10::point_strain(s, u.data(), eps);
    const double want[6] = {1e-3 * x[1], 0.0, 5e-4 * x[1], 1e-3 * x[0], 4e-3 * x[2] + 5e-4 * x[2], -2e-3 * x[0]};
    for (int c = 0; c < 6; ++c) EXPECT_NEAR(eps[c], want[c], 1e-15 * 50) << "point " << gp << " strain " << c;
  }
}

struct Stat {
  long values = 0, bitwise = 0;
  double max_rel = 0.0;
};

void compare(const double* got, const double* want, int n, const std::string& what, std::map<std::string, Stat>& stats) {
  const double scale = max_abs(want, n);
  Stat& st = stats[what];
  for (int i = 0; i < n; ++i) {
    EXPECT_NEAR(got[i], want[i], 1e-12 * scale) << what << "[" << i << "]";
    st.bitwise += got[i] == want[i];
    ++st.values;
    if (scale > 0) st.max_rel = std::max(st.max_rel, std::abs(got[i] - want[i]) / scale);
  }
}

// OpenSees' TenNodeTetrahedronStd has its last two nodes swapped: `node` gives FemoraX's node of the file's.
template <class E>
int check_files(const std::string& element, const std::array<int, E::NNODE>& node, std::map<std::string, Stat>& stats) {
  constexpr int ND = E::NDOF;
  int files = 0;
  for (const auto& path : reference_files("element", element + "_")) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    EXPECT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    ++files;
    const auto x = ref.values("coords"), b = ref.values("body_force"), r = ref.values("rayleigh");
    double xe[E::NNODE][3];
    for (int n = 0; n < E::NNODE; ++n)
      for (int i = 0; i < 3; ++i) xe[node[n]][i] = x[3 * n + i];
    const ElasticIsotropic::Params m{ref.param("E"), ref.param("nu"), ref.param("rho")};
    const typename E::Params p{m, {b[0], b[1], b[2]}, 0}, nobody{m, {0, 0, 0}, 0};
    std::array<int, ND> dof;
    for (int a = 0; a < ND; ++a) dof[a] = 3 * node[a / 3] + a % 3;
    auto in_file_order = [&](const double* e, bool matrix) {
      std::vector<double> o(matrix ? ND * ND : ND);
      for (int a = 0; a < ND; ++a) {
        if (!matrix) o[a] = e[dof[a]];
        else
          for (int c = 0; c < ND; ++c) o[a * ND + c] = e[dof[a] * ND + dof[c]];
      }
      return o;
    };
    if (path.filename().string().find("_mass.txt") != std::string::npos) {
      std::vector<double> M(ND * ND);
      E::mass(p, xe, M.data());
      compare(in_file_order(M.data(), true).data(), &ref.rows.at(0)[ref.column("M0")], ND * ND, element + " mass", stats);
      continue;
    }
    EXPECT_EQ(ref.rows.size(), 4u);
    for (const auto& row : ref.rows) {
      std::vector<double> u(ND), v(ND), zero(ND, 0.0), fe(ND), fd(ND), Ke(ND * ND);
      for (int a = 0; a < ND; ++a) {
        u[dof[a]] = row[ref.column("u0") + a];
        v[dof[a]] = row[ref.column("v0") + a];
      }
      E::template compute<true>(p, Rayleigh{}, xe, u.data(), zero.data(), {}, {}, fe.data(),
                                reinterpret_cast<double(*)[ND]>(Ke.data()));
      compare(in_file_order(fe.data(), false).data(), &row[ref.column("f0")], ND, element + " force", stats);
      compare(in_file_order(Ke.data(), true).data(), &row[ref.column("K0")], ND * ND, element + " tangent", stats);
      compare(in_file_order(Ke.data(), true).data(), &row[ref.column("K0_0")], ND * ND, element + " initial tangent", stats);
      const Rayleigh damp{r[0], r[1], r[2], r[3]};
      E::template compute<false>(nobody, damp, xe, zero.data(), v.data(), {}, {}, fd.data(), nullptr);
      compare(in_file_order(fd.data(), false).data(), &row[ref.column("d0")], ND, element + " damping force", stats);
    }
  }
  return files;
}

TEST(TetrahedraReference, MatchOpenSees) {
  std::map<std::string, Stat> stats;
  EXPECT_EQ(check_files<Tet4>("FourNodeTetrahedron", {0, 1, 2, 3}, stats), 8);
  EXPECT_EQ(check_files<Tet10>("TenNodeTetrahedron", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, stats), 12);
  EXPECT_EQ(check_files<Tet10>("TenNodeTetrahedronStd", {0, 1, 2, 3, 4, 5, 6, 7, 9, 8}, stats), 2);
  for (const auto& [name, st] : stats)
    std::printf("  %-40s %6ld/%6ld bit-identical, max error %.2e of the largest entry\n", name.c_str(), st.bitwise,
                st.values, st.max_rel);
}

}  // namespace
