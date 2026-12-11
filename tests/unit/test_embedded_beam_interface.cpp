// OpenSees' embedded beam interface (EmbeddedBeamInterfaceP), host part: the points and the matrices A and B
// (compile/embedded_beam_interface.hpp) against OpenSees' own generator and element (reference driver
// `embedded_beam_interface`, data in tests/reference/data/interface/), and the properties the formulation
// promises: a rigid motion of soil and pile gives no gap, and the forces balance.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "compile/embedded_beam_interface.hpp"
#include "reference_data.hpp"

namespace {

using femorax::compile::EbipBeam;
using femorax::compile::EbipBrick;
using femorax::compile::EbipOptions;
using femorax::compile::EmbeddedBeamInterface;

// The driver's LCG (tests/reference/drivers/driver_common.hpp).
class Lcg {
 public:
  explicit Lcg(std::uint64_t seed) : s_(seed) {}
  double symmetric() {
    s_ = s_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s_ >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  }

 private:
  std::uint64_t s_;
};

struct Pile {
  std::array<double, 3> top, bottom;
  int elements;
};

struct Model {
  std::vector<EbipBeam> beams;
  std::vector<EbipBrick> bricks;
  std::vector<std::array<double, 3>> soil_x;  // by tag - 1
  std::vector<std::array<double, 3>> beam_x;  // node 1000 + 100 p + n -> index
  std::vector<std::int32_t> beam_tag;
};

constexpr int NX = 3, NY = 3, NZ = 4;
int soil_tag(int i, int j, int k) { return 1 + i + (NX + 1) * (j + (NY + 1) * k); }

// The driver's model: a 3 x 3 x 4 grid of 1 m bricks (interior nodes moved by up to `distortion`) and piles of
// beam elements with one Linear transformation, vecxz (1, 0, 0).
Model driver_model(double distortion, const std::vector<Pile>& piles) {
  Model m;
  Lcg rng(20261128);
  m.soil_x.resize(static_cast<std::size_t>((NX + 1) * (NY + 1) * (NZ + 1)));
  for (int k = 0; k <= NZ; ++k)
    for (int j = 0; j <= NY; ++j)
      for (int i = 0; i <= NX; ++i) {
        double x = i, y = j, z = -NZ + k;
        const bool interior = i > 0 && i < NX && j > 0 && j < NY && k > 0 && k < NZ;
        if (distortion > 0.0 && interior) {
          x += distortion * rng.symmetric();
          y += distortion * rng.symmetric();
          z += distortion * rng.symmetric();
        }
        m.soil_x[static_cast<std::size_t>(soil_tag(i, j, k) - 1)] = {x, y, z};
      }
  int etag = 1;
  for (int k = 0; k < NZ; ++k)
    for (int j = 0; j < NY; ++j)
      for (int i = 0; i < NX; ++i) {
        EbipBrick b;
        b.tag = etag++;
        b.nodes = {soil_tag(i, j, k),         soil_tag(i + 1, j, k),     soil_tag(i + 1, j + 1, k),
                   soil_tag(i, j + 1, k),     soil_tag(i, j, k + 1),     soil_tag(i + 1, j, k + 1),
                   soil_tag(i + 1, j + 1, k + 1), soil_tag(i, j + 1, k + 1)};
        for (int a = 0; a < 8; ++a) b.x[static_cast<std::size_t>(a)] = m.soil_x[static_cast<std::size_t>(b.nodes[static_cast<std::size_t>(a)] - 1)];
        m.bricks.push_back(b);
      }
  int ntag = 1000;
  for (const auto& p : piles) {
    std::vector<std::array<double, 3>> x;
    for (int n = 0; n <= p.elements; ++n) {
      const double s = static_cast<double>(n) / p.elements;
      x.push_back({p.top[0] + s * (p.bottom[0] - p.top[0]), p.top[1] + s * (p.bottom[1] - p.top[1]),
                   p.top[2] + s * (p.bottom[2] - p.top[2])});
      m.beam_tag.push_back(ntag + n);
      m.beam_x.push_back(x.back());
    }
    for (int e = 0; e < p.elements; ++e) {
      EbipBeam b;
      b.tag = ntag + e;
      b.node_i = ntag + e;
      b.node_j = ntag + e + 1;
      b.xi = x[static_cast<std::size_t>(e)];
      b.xj = x[static_cast<std::size_t>(e + 1)];
      b.transf.vecxz[0] = 1.0;
      m.beams.push_back(b);
    }
    ntag += 100;
  }
  return m;
}

EbipOptions femora_options() {
  EbipOptions o;
  o.radius = 0.3;
  o.nP = 8;
  o.nL = 10;
  return o;
}

struct Case {
  std::string name;
  double distortion;
  std::vector<Pile> piles;
};

const std::vector<Case>& cases() {
  static const std::vector<Case> c = {
      {"vertical", 0.0, {{{1.3, 1.6, 0.5}, {1.3, 1.6, -3.1}, 6}}},
      {"skew_distorted", 0.02, {{{1.2, 1.4, 0.0}, {1.7, 1.5, -3.6}, 5}}},
      {"two_piles", 0.0, {{{0.8, 0.8, 0.0}, {0.8, 0.8, -3.0}, 4}, {{2.2, 2.1, 0.0}, {2.2, 2.1, -3.0}, 4}}},
  };
  return c;
}

std::array<double, 3> node_x(const Model& m, std::int32_t tag) {
  if (tag < 1000) return m.soil_x[static_cast<std::size_t>(tag - 1)];
  const auto it = std::find(m.beam_tag.begin(), m.beam_tag.end(), tag);
  return m.beam_x[static_cast<std::size_t>(it - m.beam_tag.begin())];
}

}  // namespace

TEST(EmbeddedBeamInterface, TheTangentAndForceAreOpenSees) {
  for (const auto& c : cases()) {
    SCOPED_TRACE(c.name);
    const Model m = driver_model(c.distortion, c.piles);
    const EmbeddedBeamInterface ebi = femorax::compile::embedded_beam_interface(m.beams, m.bricks, femora_options());
    EXPECT_EQ(ebi.points_not_converged, 0);
    const auto dir = femorax::test::reference_data_dir() / "interface";
    const auto Kref = femorax::test::read_reference(dir / ("EBIP_" + c.name + "_K.txt"));
    const auto uf = femorax::test::read_reference(dir / ("EBIP_" + c.name + "_uf.txt"));
    EXPECT_EQ(Kref.header.at("opensees_commit"), femorax::test::opensees_pinned_commit);

    // The same nodes in the same order.
    std::vector<femorax::io::Tag> nodes = ebi.solid_nodes;
    nodes.insert(nodes.end(), ebi.beam_nodes.begin(), ebi.beam_nodes.end());
    const auto ref_nodes = Kref.values("nodes");
    ASSERT_EQ(nodes.size(), ref_nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) EXPECT_EQ(nodes[i], static_cast<femorax::io::Tag>(ref_nodes[i]));

    const auto K = femorax::compile::embedded_beam_interface_stiffness(ebi, 1.0);
    const auto n = static_cast<std::size_t>(ebi.num_solid_dofs() + ebi.num_beam_dofs());
    ASSERT_EQ(Kref.rows.size(), n);
    double kmax = 0.0, kdiff = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        kmax = std::max(kmax, std::fabs(Kref.rows[i][j]));
        kdiff = std::max(kdiff, std::fabs(K[i * n + j] - Kref.rows[i][j]));
      }
    EXPECT_LT(kdiff / kmax, 1e-13) << "largest difference " << kdiff << " of " << kmax;

    // The force at the driver's displacements: f = K u.
    ASSERT_EQ(uf.rows.size(), n);
    double fmax = 0.0, fdiff = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      double f = 0.0;
      for (std::size_t j = 0; j < n; ++j) f += K[i * n + j] * uf.rows[j][2];
      fmax = std::max(fmax, std::fabs(uf.rows[i][3]));
      fdiff = std::max(fdiff, std::fabs(f - uf.rows[i][3]));
    }
    EXPECT_LT(fdiff / fmax, 1e-12) << "largest difference " << fdiff << " of " << fmax;
    std::printf("[ %s ] %zu points, %zu DOFs: K within %.1e, force within %.1e of the peak\n", c.name.c_str(),
                ebi.points.size(), n, kdiff / kmax, fdiff / fmax);
  }
}

TEST(EmbeddedBeamInterface, ARigidMotionGivesNoGapAndTheForcesBalance) {
  for (const auto& c : cases()) {
    SCOPED_TRACE(c.name);
    const Model m = driver_model(c.distortion, c.piles);
    const EmbeddedBeamInterface ebi = femorax::compile::embedded_beam_interface(m.beams, m.bricks, femora_options());
    const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A(ebi.A.data(), ns, nb);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> B(ebi.B.data(), nb, nb);
    // u = c + w x x on every node, the beam's rotations w.
    const Eigen::Vector3d t(0.3, -0.7, 0.2), w(0.011, -0.004, 0.007);
    Eigen::VectorXd us(ns), ub(nb);
    for (std::size_t i = 0; i < ebi.solid_nodes.size(); ++i) {
      const auto x = node_x(m, ebi.solid_nodes[i]);
      us.segment<3>(3 * static_cast<Eigen::Index>(i)) = t + w.cross(Eigen::Vector3d(x[0], x[1], x[2]));
    }
    for (std::size_t i = 0; i < ebi.beam_nodes.size(); ++i) {
      const auto x = node_x(m, ebi.beam_nodes[i]);
      ub.segment<3>(6 * static_cast<Eigen::Index>(i)) = t + w.cross(Eigen::Vector3d(x[0], x[1], x[2]));
      ub.segment<3>(6 * static_cast<Eigen::Index>(i) + 3) = w;
    }
    const Eigen::VectorXd G = A.transpose() * us - B.transpose() * ub;
    EXPECT_LT(G.norm() / (A.transpose() * us).norm(), 1e-14);

    // Any multipliers: the soil's and the beam's forces have no resultant and no moment about the origin.
    Eigen::VectorXd lam(nb);
    for (Eigen::Index i = 0; i < nb; ++i) lam(i) = std::sin(1.7 * static_cast<double>(i) + 0.3);
    const Eigen::VectorXd fs = A * lam, fb = -B * lam;
    Eigen::Vector3d F = Eigen::Vector3d::Zero(), Mo = Eigen::Vector3d::Zero(), Fs = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < ebi.solid_nodes.size(); ++i) {
      const auto x = node_x(m, ebi.solid_nodes[i]);
      const Eigen::Vector3d f = fs.segment<3>(3 * static_cast<Eigen::Index>(i));
      F += f;
      Fs += f;
      Mo += Eigen::Vector3d(x[0], x[1], x[2]).cross(f);
    }
    for (std::size_t i = 0; i < ebi.beam_nodes.size(); ++i) {
      const auto x = node_x(m, ebi.beam_nodes[i]);
      const Eigen::Vector3d f = fb.segment<3>(6 * static_cast<Eigen::Index>(i));
      F += f;
      Mo += Eigen::Vector3d(x[0], x[1], x[2]).cross(f) + fb.segment<3>(6 * static_cast<Eigen::Index>(i) + 3);
    }
    EXPECT_LT(F.norm() / Fs.norm(), 1e-13);
    EXPECT_LT(Mo.norm() / Fs.norm(), 1e-12);
  }
}

// The finding of the reading (docs/design.md, "The pile interface"): the tie's two tilt conditions per node
// nearly repeat its force conditions, so B is nearly singular and worse as the pile is refined; without the
// tilts the tie is well posed at every refinement.
TEST(EmbeddedBeamInterface, TheTiltConditionsMakeTheTieNearlySingular) {
  auto conditions = [](int elements) {
    std::vector<EbipBeam> beams;
    for (int e = 0; e < elements; ++e) {
      EbipBeam b;
      b.tag = 1000 + e;
      b.node_i = 1000 + e;
      b.node_j = 1001 + e;
      b.xi = {1.5, 1.5, -6.0 * e / elements};
      b.xj = {1.5, 1.5, -6.0 * (e + 1) / elements};
      b.transf.vecxz[0] = 1.0;
      beams.push_back(b);
    }
    EbipBrick big;  // one brick around the whole pile: the matrix B does not depend on the soil
    big.tag = 1;
    big.nodes = {1, 2, 3, 4, 5, 6, 7, 8};
    big.x = {{{0, 0, -7}, {3, 0, -7}, {3, 3, -7}, {0, 3, -7}, {0, 0, 1}, {3, 0, 1}, {3, 3, 1}, {0, 3, 1}}};
    const auto ebi = femorax::compile::embedded_beam_interface(beams, {big}, femora_options());
    const int nb = ebi.num_beam_dofs();
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> B(ebi.B.data(), nb, nb);
    const Eigen::Vector3d axis(ebi.R[0][0], ebi.R[0][1], ebi.R[0][2]);
    Eigen::MatrixXd reduced(nb, 4 * (nb / 6));  // the three force conditions and the twist, per node
    for (int k = 0; k < nb / 6; ++k) {
      reduced.middleCols(3 * k, 3) = B.middleCols(6 * k, 3);
      reduced.col(3 * (nb / 6) + k) = B.middleCols(6 * k + 3, 3) * axis;
    }
    const Eigen::VectorXd s6 = Eigen::JacobiSVD<Eigen::MatrixXd>(B).singularValues();
    const Eigen::VectorXd s4 = Eigen::JacobiSVD<Eigen::MatrixXd>(reduced).singularValues();
    return std::array<double, 2>{s6(0) / s6(s6.size() - 1), s4(0) / s4(s4.size() - 1)};
  };
  const auto c6 = conditions(6), c24 = conditions(24);
  std::printf("[ conditions ] 6 elements: %.1e (without the tilts %.1f); 24 elements: %.1e (%.1f)\n", c6[0], c6[1],
              c24[0], c24[1]);
  EXPECT_GT(c6[0], 1e3);
  EXPECT_GT(c24[0], 10.0 * c6[0]);
  EXPECT_LT(c6[1], 10.0);
  EXPECT_LT(c24[1], 10.0);
}

// The exact form's rows u_beam = W u_soil on long, finely divided piles (the first check of the exact form,
// docs/design.md, "The pile interface"): B is nearly singular (its condition grows as the pile is refined), so W
// must still give a rigid motion of the soil to the pile exactly and satisfy the tie, to rounding.
TEST(EmbeddedBeamInterface, TheExactRowsStayAccurateOnLongPiles) {
  for (const double length : {20.0, 30.0})
    for (const double seg : {1.0, 0.5, 0.25, 0.125}) {
      const int elements = static_cast<int>(std::lround(length / seg));
      std::vector<EbipBeam> beams;
      for (int e = 0; e < elements; ++e) {
        EbipBeam b;
        b.tag = 100000 + e;
        b.node_i = 100000 + e;
        b.node_j = 100001 + e;
        b.xi = {3.3, 3.4, -seg * e};
        b.xj = {3.3, 3.4, -seg * (e + 1)};
        b.transf.vecxz[0] = 1.0;
        beams.push_back(b);
      }
      // A column of 2 m bricks around the pile, 6 m x 6 m in plan, to 2 m below its tip; nodes moved a little so
      // the bricks are not parallelepipeds.
      const double h = 2.0;
      const int nx = 3, nz = static_cast<int>(std::lround(length / h)) + 1;
      auto id = [&](int i, int j, int k) { return 1 + i + (nx + 1) * (j + (nx + 1) * k); };
      std::vector<std::array<double, 3>> X(static_cast<std::size_t>((nx + 1) * (nx + 1) * (nz + 1)));
      for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= nx; ++j)
          for (int i = 0; i <= nx; ++i) {
            const bool interior = i > 0 && i < nx && j > 0 && j < nx && k > 0 && k < nz;
            const double d = interior ? 0.02 : 0.0;
            X[static_cast<std::size_t>(id(i, j, k) - 1)] = {h * i + d * std::sin(1.3 * k + j), h * j + d * std::cos(0.7 * k + i),
                                                            -h * nz + h * k + d * std::sin(0.9 * i + 1.1 * j)};
          }
      std::vector<EbipBrick> bricks;
      for (int k = 0; k < nz; ++k)
        for (int j = 0; j < nx; ++j)
          for (int i = 0; i < nx; ++i) {
            EbipBrick b;
            b.tag = static_cast<std::int32_t>(bricks.size() + 1);
            b.nodes = {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                       id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)};
            for (int a = 0; a < 8; ++a) b.x[static_cast<std::size_t>(a)] = X[static_cast<std::size_t>(b.nodes[static_cast<std::size_t>(a)] - 1)];
            bricks.push_back(b);
          }
      const auto ebi = femorax::compile::embedded_beam_interface(beams, bricks, femora_options());
      ASSERT_EQ(ebi.points_not_converged, 0);
      const auto rows = femorax::compile::embedded_beam_interface_rows(ebi);
      const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> W(rows.W.data(), nb, ns);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A(ebi.A.data(), ns, nb),
          B(ebi.B.data(), nb, nb);
      // A rigid motion of the soil gives the pile that motion.
      const Eigen::Vector3d t(0.3, -0.7, 0.2), w(0.011, -0.004, 0.007);
      Eigen::VectorXd us(ns), ub(nb);
      for (std::size_t i = 0; i < ebi.solid_nodes.size(); ++i) {
        const auto& x = X[static_cast<std::size_t>(ebi.solid_nodes[i] - 1)];
        us.segment<3>(3 * static_cast<Eigen::Index>(i)) = t + w.cross(Eigen::Vector3d(x[0], x[1], x[2]));
      }
      for (std::size_t i = 0; i < ebi.beam_nodes.size(); ++i) {
        const double z = -seg * (ebi.beam_nodes[i] - 100000);
        ub.segment<3>(6 * static_cast<Eigen::Index>(i)) = t + w.cross(Eigen::Vector3d(3.3, 3.4, z));
        ub.segment<3>(6 * static_cast<Eigen::Index>(i) + 3) = w;
      }
      const double rigid = (W * us - ub).cwiseAbs().maxCoeff() / ub.cwiseAbs().maxCoeff();
      // A smooth bending field of the soil: the tie holds, B^T (W u) = A^T u.
      Eigen::VectorXd ug(ns);
      for (std::size_t i = 0; i < ebi.solid_nodes.size(); ++i) {
        const auto& x = X[static_cast<std::size_t>(ebi.solid_nodes[i] - 1)];
        ug.segment<3>(3 * static_cast<Eigen::Index>(i)) =
            Eigen::Vector3d(std::sin(0.3 * x[2]) + 0.1 * x[0], 0.5 * std::cos(0.2 * x[2]), 0.01 * x[0] * x[2]);
      }
      const Eigen::VectorXd g = A.transpose() * ug;
      const double tie = (B.transpose() * (W * ug) - g).norm() / g.norm();
      std::printf("[ exact rows ] pile %4.0f m, elements %5.3f m (%3d): B's condition %.1e, largest weight %.1e; rigid motion within %.1e, the tie within %.1e\n",
                  length, seg, elements, rows.condition, W.cwiseAbs().maxCoeff(), rigid, tie);
      EXPECT_LT(rigid, 1e-8);
      EXPECT_LT(tie, 1e-10);
    }
}
