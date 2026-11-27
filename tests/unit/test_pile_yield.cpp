// The pile-soil interface with yielding soil, the whole chain on the host (docs/design.md, "Embedded
// piles", steps 4 to 7): a 0.6 m pile, 3 m long with a free tip, at the centre of a 3 x 3 x 5 block of
// clay (PressureIndependMultiYield, cohesion 30 kPa; sides and bottom held), pushed sideways at its
// head. The reference: the pile's beam tied to the block refined into small bricks, the soil yielding.
// The method: the beam on the block's own 1 m bricks (yielding too) through the spring table, without
// and with the sliders fitted to the slices' softening curve. A measurement (release build).

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_slice.hpp"
#include "compile/pile_table.hpp"
#include "physics/interfaces/pile_spring.hpp"

namespace {

using namespace femorax::compile;
using femorax::PressureIndependMultiYieldInput;
using Spring = femorax::PileSpring<8>;
using Sparse = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

struct Grid {
  std::vector<std::array<double, 3>> x;
  std::vector<BrickNodes> bricks;
};
Grid grid(int nx, int ny, int nz) {
  Grid g;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) g.x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        g.bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  return g;
}

// The pile's Euler-Bernoulli stiffness in global DOFs, and each element's (for the moments).
Eigen::MatrixXd beam_stiffness(const std::vector<Point3>& pile, double EA, double EI, double GJ, std::vector<Eigen::MatrixXd>* elements) {
  double e[3][3];
  pile_frame(pile.front(), pile.back(), e);
  Eigen::MatrixXd Rm = Eigen::MatrixXd::Zero(12, 12);
  for (int blk = 0; blk < 4; ++blk)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Rm(3 * blk + i, 3 * blk + j) = e[i][j];
  const auto n = static_cast<Eigen::Index>(6 * pile.size());
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    const double h = std::abs(pile[sg + 1][2] - pile[sg][2]);
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(12, 12);
    k(0, 0) = k(6, 6) = EA / h;
    k(0, 6) = k(6, 0) = -EA / h;
    k(3, 3) = k(9, 9) = GJ / h;
    k(3, 9) = k(9, 3) = -GJ / h;
    const double b[4][4] = {{12, 6 * h, -12, 6 * h}, {6 * h, 4 * h * h, -6 * h, 2 * h * h}, {-12, -6 * h, 12, -6 * h}, {6 * h, 2 * h * h, -6 * h, 4 * h * h}};
    const int iv[4] = {1, 5, 7, 11}, iw[4] = {2, 4, 8, 10};
    const double sw[4] = {1.0, -1.0, 1.0, -1.0};
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        k(iv[i], iv[j]) += EI / (h * h * h) * b[i][j];
        k(iw[i], iw[j]) += EI / (h * h * h) * sw[i] * sw[j] * b[i][j];
      }
    if (elements) elements->push_back(k * Rm);  // local end forces from global DOFs
    K.block(static_cast<Eigen::Index>(6 * sg), static_cast<Eigen::Index>(6 * sg), 12, 12) += Rm.transpose() * k * Rm;
  }
  return K;
}

// The largest bending moment along the pile from its DOFs.
double largest_moment(const std::vector<Eigen::MatrixXd>& elements, const Eigen::VectorXd& q) {
  double m = 0.0;
  for (std::size_t sg = 0; sg < elements.size(); ++sg) {
    const Eigen::VectorXd f = elements[sg] * q.segment(static_cast<Eigen::Index>(6 * sg), 12);
    m = std::max({m, std::hypot(f(4), f(5)), std::hypot(f(10), f(11))});
  }
  return m;
}

TEST(PileYield, DISABLED_TheSlidersAgainstAFineYieldingModel) {
  const int nx = 3, ny = 3, nz = 5;
  const double R = 0.3, su = 30.0, G = 30.0e3 / 2.6, Ep = 30.0e6, h_near = 0.15;
  PressureIndependMultiYieldInput soil{};
  soil.refShearModul = G;
  soil.refBulkModul = G * 2.6 / (3.0 * 0.4);
  soil.cohesi = su;
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  const Grid m = grid(nx, ny, nz);
  std::vector<Point3> pile;
  // FEMORAX_PILE_HEAD_DEPTH (an experiment): the pile's head that far below the ground surface (0: at it).
  const double head_depth = std::getenv("FEMORAX_PILE_HEAD_DEPTH") ? std::atof(std::getenv("FEMORAX_PILE_HEAD_DEPTH")) : 0.0;
  for (int i = 0; i <= 6; ++i) pile.push_back({1.5, 1.5, 5.0 - head_depth - 0.5 * i});
  const Eigen::Index nb = 42;
  std::vector<Eigen::MatrixXd> beam_elements;
  const Eigen::MatrixXd Kb = beam_stiffness(pile, Ep * M_PI * R * R, Ep * M_PI * R * R * R * R / 4.0, Ep / 2.4 * M_PI * R * R * R * R / 2.0, &beam_elements);
  std::vector<Brick8> geo(m.bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = m.x[static_cast<std::size_t>(m.bricks[b][a])];
  auto pts = pile_surface_points(pile, R, 12, 3);
  locate_surface_points(BrickSearch(geo), pts);
  std::vector<std::int32_t> patch(m.bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const BrickSheets sheets = brick_sheets(m.bricks);
  PatchCutOptions opt;
  opt.h_near = h_near;
  opt.h_along = 0.5;
  PatchRefinement r = refine_patch(m.x, m.bricks, patch, sheets, patch_cuts(m.x, m.bricks, patch, sheets, pile, R, pts, opt));
  const auto on_side = [&](const std::array<double, 3>& p) { return p[0] < 1e-9 || p[0] > nx - 1e-9 || p[1] < 1e-9 || p[1] > ny - 1e-9 || p[2] < 1e-9; };
  for (std::size_t n = 0; n < r.x.size(); ++n) r.on_cut[n] = on_side(r.x[n]);
  const double hb = pile_small_brick(R, h_near);
  const auto tied = pile_tied_nodes(r.x, pile, R, 0.25 * hb + 1e-9);
  const PileTie tie = pile_tie(r, pile, tied);

  // The elastic table (the soil's small-strain moduli), with the same tie rule as the reference.
  const std::vector<double> E(m.bricks.size(), 30.0e3), nu(m.bricks.size(), 0.3);
  const auto shadows = pile_shadows(pile, R, pts, m.bricks);
  const auto fine_flex = pile_fine_flexibility(r, E, nu, pile, tied);
  const auto coarse_flex = pile_coarse_flexibility(m.x, m.bricks, patch, E, nu, held_mesh_nodes(r), shadows, pile.size());
  const PileSpringTable table = pile_spring_table(fine_flex, coarse_flex, pile.size(), femorax::kPileBand);
  Spring::Params spring = pile_spring_params<Spring>(table, pile);

  // The slices: a slab of the block's plan, one brick thick; the softening curve; the chains.
  {
    const Grid sm = grid(nx, ny, 1);
    const std::vector<Point3> sp{{1.5, 1.5, 1.0}, {1.5, 1.5, 0.0}};
    std::vector<Brick8> sgeo(sm.bricks.size());
    for (std::size_t b = 0; b < sgeo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) sgeo[b][a] = sm.x[static_cast<std::size_t>(sm.bricks[b][a])];
    auto spts = pile_surface_points(sp, R, 12, 3);
    locate_surface_points(BrickSearch(sgeo), spts);
    std::vector<std::int32_t> spatch(sm.bricks.size());
    for (std::size_t b = 0; b < spatch.size(); ++b) spatch[b] = static_cast<std::int32_t>(b);
    const BrickSheets ssheets = brick_sheets(sm.bricks);
    PatchCutOptions sopt;
    sopt.h_near = h_near;
    sopt.h_along = 1.0;
    const PatchRefinement sr = refine_patch(sm.x, sm.bricks, spatch, ssheets, patch_cuts(sm.x, sm.bricks, spatch, ssheets, sp, R, spts, sopt));
    std::vector<std::int32_t> section;
    for (const auto& t : pile_tied_nodes(sr.x, sp, R, 0.25 * hb + 1e-9)) section.push_back(t.node);
    const auto side2 = [&](const std::array<double, 3>& p) { return p[0] < 1e-9 || p[0] > nx - 1e-9 || p[1] < 1e-9 || p[1] > ny - 1e-9; };
    std::vector<char> held_f(sr.x.size()), held_c(sm.x.size());
    for (std::size_t n = 0; n < sr.x.size(); ++n) held_f[n] = side2(sr.x[n]);
    for (std::size_t n = 0; n < sm.x.size(); ++n) held_c[n] = side2(sm.x[n]);
    std::vector<double> steps{1e-7};
    for (int i = 1; i <= 24; ++i) steps.push_back(1e-6 + 0.04 * std::pow(i / 24.0, 2));
    const PileSlicePush fine = pile_slab_push(sr.x, sr.bricks, soil, section, held_f, 2, {1.0, 0.0, 0.0}, 1.0, steps);
    const PileSlicePush coarse = pile_slab_load(sm.x, sm.bricks, soil, pile_section_mean(spts, sm.bricks), held_c, 2, {1.0, 0.0, 0.0}, 1.0, fine.p);
    const PileSoftening curve = pile_softening(fine, coarse);
    std::printf("[pile yield] slices: fine to %.1f su D; softening %.2f at %.1f, %.2f at %.1f su D\n", fine.p.back() / (su * 2 * R), curve.factor[12], curve.p[12] / (su * 2 * R),
                curve.factor.back(), curve.p.back() / (su * 2 * R));
    // Each slider: its node's own missing flexibility along its axis, its tributary length.
    Eigen::Map<const Eigen::MatrixXd> Ff(fine_flex.data(), nb, nb), Fc(coarse_flex.data(), nb, nb);
    const Eigen::MatrixXd dF = Ff - Fc;
    for (int a = 0; a < 7; ++a) {  // one chain in the lateral plane per node: the two axes' F0 averaged
      double F0 = 0.0;
      for (int d = 1; d <= 2; ++d) {
        Eigen::Vector3d ax(spring.e[d][0], spring.e[d][1], spring.e[d][2]);
        F0 += 0.5 * ax.dot(dF.block(6 * a, 6 * a, 3, 3) * ax);
      }
      pile_slider_chain(curve, su * 2 * R, (a == 0 || a == 6) ? 0.25 : 0.5, F0, 1.0, spring.chain[2 * a]);
      spring.chain[2 * a + 1] = spring.chain[2 * a];
    }
  }

  // Loads on the head, sideways along x.
  const std::vector<double> loads{12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5, 100.0, 112.5, 125.0, 137.5, 150.0};

  // The reference: [pile DOFs; free small nodes].
  std::vector<double> head_fine, moment_fine;
  Eigen::VectorXd q_fine_last;  // the pile at the largest load
  // The moment at each pile node (the mean of its elements' end moments) and the displacement along the load.
  const auto profiles = [&](const Eigen::VectorXd& qp, std::vector<double>& u, std::vector<double>& mo) {
    const std::size_t nn = static_cast<std::size_t>(qp.size() / 6);
    u.assign(nn, 0.0);
    mo.assign(nn, 0.0);
    std::vector<int> cnt(nn, 0);
    for (std::size_t a = 0; a < nn; ++a) u[a] = qp(static_cast<Eigen::Index>(6 * a));
    for (std::size_t sg = 0; sg < beam_elements.size(); ++sg) {
      const Eigen::VectorXd fe = beam_elements[sg] * qp.segment(static_cast<Eigen::Index>(6 * sg), 12);
      mo[sg] += std::hypot(fe(4), fe(5));
      mo[sg + 1] += std::hypot(fe(10), fe(11));
      cnt[sg]++;
      cnt[sg + 1]++;
    }
    for (std::size_t a = 0; a < nn; ++a) mo[a] /= std::max(cnt[a], 1);
  };
  {
    const Eigen::Index nq = nb + 3 * tie.free_count;
    std::vector<Triplet> tt;
    for (const auto& t : tie.T) tt.emplace_back(t.row, t.col, t.value);
    Sparse T(static_cast<Eigen::Index>(3 * r.x.size()), nq);
    T.setFromTriplets(tt.begin(), tt.end());
    std::vector<Triplet> kb;
    for (Eigen::Index i = 0; i < nb; ++i)
      for (Eigen::Index j = 0; j < nb; ++j)
        if (Kb(i, j) != 0.0) kb.emplace_back(i, j, Kb(i, j));
    Sparse Kbs(nq, nq);
    Kbs.setFromTriplets(kb.begin(), kb.end());
    PileSoilBlock block(r.x, r.bricks, soil, tie.inside);
    Eigen::VectorXd q = Eigen::VectorXd::Zero(nq);
    std::vector<double> u(3 * r.x.size()), f(3 * r.x.size());
    std::vector<PileTriplet> kt;
    for (const double H : loads) {
      bool ok = false;
      for (int it = 0; it < 40; ++it) {
        const Eigen::VectorXd us = T * q;
        std::copy(us.data(), us.data() + us.size(), u.begin());
        std::fill(f.begin(), f.end(), 0.0);
        kt.clear();
        block.evaluate(u, f, &kt);
        Eigen::VectorXd res = T.transpose() * Eigen::Map<Eigen::VectorXd>(f.data(), static_cast<Eigen::Index>(f.size())) + Kbs * q;
        res(0) -= H;
        if (res.norm() <= 1e-8 * H) {
          ok = true;
          break;
        }
        std::vector<Triplet> ks;
        ks.reserve(kt.size());
        for (const auto& t : kt) ks.emplace_back(t.row, t.col, t.value);
        Sparse Ks(static_cast<Eigen::Index>(3 * r.x.size()), static_cast<Eigen::Index>(3 * r.x.size()));
        Ks.setFromTriplets(ks.begin(), ks.end());
        const Sparse K = Sparse(T.transpose() * Ks * T) + Kbs;
        Eigen::SimplicialLDLT<Sparse> ldlt(K);
        q -= ldlt.solve(res);
      }
      ASSERT_TRUE(ok) << "the fine model at " << H;
      block.commit();
      head_fine.push_back(q(0));
      moment_fine.push_back(largest_moment(beam_elements, q.head(nb)));
      q_fine_last = q.head(nb);
    }
  }

  // The coarse models: [pile DOFs; the block's free nodes], the spring between the pile and its shadows.
  std::vector<std::int32_t> eq(m.x.size(), -1);
  Eigen::Index nfree = 0;
  for (std::size_t n = 0; n < m.x.size(); ++n)
    if (!on_side(m.x[n])) eq[n] = static_cast<std::int32_t>(nfree++);
  Eigen::MatrixXd P = Eigen::MatrixXd::Zero(nb, 3 * nfree);
  for (const auto& sh : shadows)
    for (std::size_t row = 0; row < 6; ++row)
      for (const auto& t : sh.rows[row])
        if (eq[static_cast<std::size_t>(t.brick_node)] >= 0) P(6 * sh.node + static_cast<Eigen::Index>(row), 3 * eq[static_cast<std::size_t>(t.brick_node)] + t.dir) += t.weight;
  for (int sliders = 0; sliders < 2; ++sliders) {
    spring.sliders = sliders;
    const Eigen::Index nq = nb + 3 * nfree;
    PileSoilBlock block(m.x, m.bricks, soil);
    std::vector<double> committed(Spring::NSTATE, 0.0), trial(Spring::NSTATE), lambda(static_cast<std::size_t>(nb)), col(static_cast<std::size_t>(nb));
    Eigen::VectorXd q = Eigen::VectorXd::Zero(nq);
    std::vector<double> u(3 * m.x.size(), 0.0), f(3 * m.x.size());
    std::vector<PileTriplet> kt;
    std::printf("[pile yield] %s, head / moment over the fine model's:", sliders ? "the spring with sliders" : "the elastic spring     ");
    for (std::size_t step = 0; step < loads.size(); ++step) {
      const double H = loads[step];
      bool ok = false;
      for (int it = 0; it < 60; ++it) {
        for (std::size_t n = 0; n < m.x.size(); ++n)
          for (std::size_t k = 0; k < 3; ++k) u[3 * n + k] = eq[n] >= 0 ? q(nb + 3 * eq[n] + static_cast<Eigen::Index>(k)) : 0.0;
        std::fill(f.begin(), f.end(), 0.0);
        kt.clear();
        block.evaluate(u, f, &kt);
        const Eigen::VectorXd gap = q.head(nb) - P * q.tail(3 * nfree);
        Spring::compute(spring, {committed.data(), 1}, {trial.data(), 1}, gap.data(), lambda.data());
        ASSERT_TRUE(Spring::converged({trial.data(), 1}));
        const Eigen::Map<Eigen::VectorXd> lam(lambda.data(), nb);
        Eigen::VectorXd res = Eigen::VectorXd::Zero(nq);
        res.head(nb) = Kb * q.head(nb) + lam;
        res.tail(3 * nfree) = -P.transpose() * lam;
        for (std::size_t n = 0; n < m.x.size(); ++n)
          if (eq[n] >= 0)
            for (std::size_t k = 0; k < 3; ++k) res(nb + 3 * eq[n] + static_cast<Eigen::Index>(k)) += f[3 * n + k];
        res(0) -= H;
        if (res.norm() <= 1e-8 * H) {
          ok = true;
          break;
        }
        Eigen::MatrixXd Kt(nb, nb);
        for (Eigen::Index j = 0; j < nb; ++j) {
          Eigen::VectorXd d = Eigen::VectorXd::Zero(nb);
          d(j) = 1.0;
          Spring::tangent_apply(spring, {committed.data(), 1}, lambda.data(), d.data(), col.data());
          for (Eigen::Index i = 0; i < nb; ++i) Kt(i, j) = col[static_cast<std::size_t>(i)];
        }
        Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nq, nq);
        K.topLeftCorner(nb, nb) = Kb + Kt;
        K.topRightCorner(nb, 3 * nfree) = -Kt * P;
        K.bottomLeftCorner(3 * nfree, nb) = -P.transpose() * Kt;
        K.bottomRightCorner(3 * nfree, 3 * nfree) = P.transpose() * Kt * P;
        for (const auto& t : kt) {
          const auto ni = static_cast<std::size_t>(t.row / 3), nj = static_cast<std::size_t>(t.col / 3);
          if (eq[ni] >= 0 && eq[nj] >= 0) K(nb + 3 * eq[ni] + t.row % 3, nb + 3 * eq[nj] + t.col % 3) += t.value;
        }
        q -= K.ldlt().solve(res);
      }
      ASSERT_TRUE(ok) << "the coarse model at " << H;
      block.commit();
      committed = trial;
      if (step % 2 == 1) std::printf("  %.0f kN: %.3f / %.3f", H, q(0) / head_fine[step], largest_moment(beam_elements, q.head(nb)) / moment_fine[step]);
    }
    std::printf("\n");
    {  // The profiles at the largest load: the largest difference along the pile over the fine model's largest value.
      std::vector<double> uf, mf, um, mm;
      profiles(q_fine_last, uf, mf);
      profiles(Eigen::VectorXd(q.head(nb)), um, mm);
      double eu = 0.0, em = 0.0, pu = 0.0, pm = 0.0;
      for (std::size_t a = 0; a < uf.size(); ++a) {
        eu = std::max(eu, std::abs(um[a] - uf[a]));
        em = std::max(em, std::abs(mm[a] - mf[a]));
        pu = std::max(pu, std::abs(uf[a]));
        pm = std::max(pm, mf[a]);
      }
      std::printf("[pile yield] %s, the profiles at %.0f kN: displacement %.3f, moment %.3f\n", sliders ? "the spring with sliders" : "the elastic spring     ",
                  loads.back(), eu / pu, em / pm);
      if (const char* dir = std::getenv("FEMORAX_PILE_PROFILES")) {
        std::ofstream out(std::string(dir) + (sliders ? "/yield_sliders.csv" : "/yield_elastic_spring.csv"));
        out << "kind,depth,fine,method\n";
        for (std::size_t a = 0; a < uf.size(); ++a) out << "u," << 0.5 * static_cast<double>(a) << "," << uf[a] << "," << um[a] << "\n";
        for (std::size_t a = 0; a < mf.size(); ++a) out << "M," << 0.5 * static_cast<double>(a) << "," << mf[a] << "," << mm[a] << "\n";
      }
    }
    std::fflush(stdout);
  }
  std::printf("[pile yield] the fine model: head");
  for (std::size_t s2 = 1; s2 < loads.size(); s2 += 2) std::printf("  %.0f kN: %.2f mm", loads[s2], 1e3 * head_fine[s2]);
  std::printf("\n");
}


// Shared by the studies below: a block of clay (cohesion 30 kPa, 1 m bricks, nx x 3 x 5, sides and
// bottom held) and vertical piles (x0, 1.5) from z = 5 down to z = 2, pushed along x at their heads.
struct ClayBlock {
  int nx = 3;
  static constexpr int ny = 3, nz = 5;
  double R = 0.3, su = 30.0, h_near = 0.15, Es = 30.0e3;
  PressureIndependMultiYieldInput soil{};
  Grid m;
  std::vector<Brick8> geo;
  std::vector<std::int32_t> all;
  BrickSheets sheets;
  PileSoftening curve;
  // Layers (upper_su > 0): bricks above layer_z have a clay of cohesion upper_su (soil 1), the others
  // the block's clay (soil 0); the same moduli.
  double layer_z = 1e300;
  std::vector<PressureIndependMultiYieldInput> soils;
  std::vector<int> soil_of;  // [brick]
  std::vector<PileSoftening> curves;
  explicit ClayBlock(int nx_ = 3, double upper_su = 0.0, double layer_z_ = 4.0) : nx(nx_), m(grid(nx_, ny, nz)) {
    const double G = Es / 2.6;
    soil.refShearModul = G;
    soil.refBulkModul = G * 2.6 / (3.0 * 0.4);
    soil.cohesi = su;
    soil.peakShearStra = 0.1;
    soil.refPress = 100.0;
    soil.numberOfYieldSurf = 20;
    soils = {soil};
    if (upper_su > 0.0) {
      layer_z = layer_z_;
      soils.push_back(soil);
      soils.back().cohesi = upper_su;
    }
    geo.resize(m.bricks.size());
    for (std::size_t b = 0; b < geo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) geo[b][a] = m.x[static_cast<std::size_t>(m.bricks[b][a])];
    all.resize(m.bricks.size());
    for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
    sheets = brick_sheets(m.bricks);
    soil_of.assign(m.bricks.size(), 0);
    for (std::size_t b = 0; b < m.bricks.size(); ++b) {
      double zc = 0.0;
      for (const auto nd : m.bricks[b]) zc += 0.125 * m.x[static_cast<std::size_t>(nd)][2];
      soil_of[b] = zc > layer_z ? 1 : 0;
    }
    for (const auto& so : soils) curves.push_back(curve_of(so));
    curve = curves[0];
  }
  // The softening curve of a soil: a slab of 3 x 3 bricks, one brick thick (as the setup measures it).
  PileSoftening curve_of(const PressureIndependMultiYieldInput& so) const {
    const int sn = 3;
    const Grid sm = grid(sn, sn, 1);
    const std::vector<Point3> sp{{1.5, 1.5, 1.0}, {1.5, 1.5, 0.0}};
    std::vector<Brick8> sgeo(sm.bricks.size());
    for (std::size_t b = 0; b < sgeo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) sgeo[b][a] = sm.x[static_cast<std::size_t>(sm.bricks[b][a])];
    auto spts = pile_surface_points(sp, R, 12, 3);
    locate_surface_points(BrickSearch(sgeo), spts);
    std::vector<std::int32_t> spatch(sm.bricks.size());
    for (std::size_t b = 0; b < spatch.size(); ++b) spatch[b] = static_cast<std::int32_t>(b);
    const BrickSheets ssheets = brick_sheets(sm.bricks);
    PatchCutOptions sopt;
    sopt.h_near = h_near;
    sopt.h_along = 1.0;
    const PatchRefinement sr = refine_patch(sm.x, sm.bricks, spatch, ssheets, patch_cuts(sm.x, sm.bricks, spatch, ssheets, sp, R, spts, sopt));
    std::vector<std::int32_t> section;
    for (const auto& t : pile_tied_nodes(sr.x, sp, R, 0.25 * hb() + 1e-9)) section.push_back(t.node);
    const auto side2 = [&](const std::array<double, 3>& p) { return p[0] < 1e-9 || p[0] > sn - 1e-9 || p[1] < 1e-9 || p[1] > sn - 1e-9; };
    std::vector<char> held_f(sr.x.size()), held_c(sm.x.size());
    for (std::size_t n = 0; n < sr.x.size(); ++n) held_f[n] = side2(sr.x[n]);
    for (std::size_t n = 0; n < sm.x.size(); ++n) held_c[n] = side2(sm.x[n]);
    std::vector<double> steps{1e-7};
    for (int i = 1; i <= 24; ++i) steps.push_back(1e-6 + 0.04 * std::pow(i / 24.0, 2));
    const PileSlicePush fine = pile_slab_push(sr.x, sr.bricks, so, section, held_f, 2, {1.0, 0.0, 0.0}, 1.0, steps);
    const PileSlicePush coarse = pile_slab_load(sm.x, sm.bricks, so, pile_section_mean(spts, sm.bricks), held_c, 2, {1.0, 0.0, 0.0}, 1.0, fine.p);
    return pile_softening(fine, coarse);
  }
  // The soil at a pile node (as the setup's brick search takes it: a node on a layer face goes to the
  // lower brick).
  int soil_at(const Point3& x) const { return x[2] > layer_z + 1e-9 ? 1 : 0; }
  double hb() const { return pile_small_brick(R, h_near); }
  bool on_side(const std::array<double, 3>& p) const { return p[0] < 1e-9 || p[0] > nx - 1e-9 || p[1] < 1e-9 || p[1] > ny - 1e-9 || p[2] < 1e-9; }
  static std::vector<Point3> pile_of(double delta, double x0 = 1.5) {
    std::vector<Point3> pile;
    const int ns = static_cast<int>(std::lround(3.0 / delta));
    for (int i = 0; i <= ns; ++i) pile.push_back({x0, 1.5, 5.0 - 3.0 * i / ns});
    return pile;
  }
};

// The direction of the head loads in the horizontal plane (radians from x; set by a test).
double load_angle = 0.0;

struct History {
  std::vector<double> head, moment;     // the first pile's
  std::vector<std::vector<double>> heads;  // [pile][load]
  bool ok = true;
};

// The reference: the piles (nodes every delta, at x0s) tied to the block refined, the soil yielding, the
// loads on every head in turn (Newton, each converged load committed; a load step that does not
// converge cut in halves).
History fine_history(const ClayBlock& c, double delta, double EA, double EI, double GJ, const std::vector<double>& loads, std::size_t* bricks = nullptr,
                     const std::vector<double>& x0s = {1.5}) {
  History out;
  const std::size_t npile = x0s.size();
  std::vector<std::vector<Point3>> piles;
  for (const double x0 : x0s) piles.push_back(ClayBlock::pile_of(delta, x0));
  const auto nb1 = static_cast<Eigen::Index>(6 * piles[0].size());
  const Eigen::Index nb = nb1 * static_cast<Eigen::Index>(npile);
  std::vector<Eigen::MatrixXd> beam_elements;
  const Eigen::MatrixXd Kb1 = beam_stiffness(piles[0], EA, EI, GJ, &beam_elements);
  PatchCutOptions opt;
  opt.h_near = c.h_near;
  opt.h_along = delta;
  std::vector<std::vector<double>> cuts;
  for (const auto& pile : piles) {
    auto pts = pile_surface_points(pile, c.R, 12, 3);
    locate_surface_points(BrickSearch(c.geo), pts);
    const auto own = patch_cuts(c.m.x, c.m.bricks, c.all, c.sheets, pile, c.R, pts, opt);
    cuts = cuts.empty() ? own : merge_patch_cuts(cuts, own, 0.45 * c.h_near);
  }
  PatchRefinement r = refine_patch(c.m.x, c.m.bricks, c.all, c.sheets, cuts);
  for (std::size_t n = 0; n < r.x.size(); ++n) r.on_cut[n] = c.on_side(r.x[n]);
  if (bricks) *bricks = r.bricks.size();
  // The combined tie: each tied node follows its own pile; the others are free (or held).
  std::vector<int> owner(r.x.size(), -1);
  std::vector<PileTie> ties;
  for (std::size_t i = 0; i < npile; ++i) {
    const auto tied = pile_tied_nodes(r.x, piles[i], c.R, 0.25 * c.hb() + 1e-9);
    for (const auto& t : tied) owner[static_cast<std::size_t>(t.node)] = static_cast<int>(i);
    ties.push_back(pile_tie(r, piles[i], tied));
  }
  std::vector<std::int32_t> free_of(r.x.size(), -1);
  Eigen::Index nfree = 0;
  for (std::size_t n = 0; n < r.x.size(); ++n)
    if (owner[n] < 0 && !r.on_cut[n]) free_of[n] = static_cast<std::int32_t>(nfree++);
  const Eigen::Index nq = nb + 3 * nfree;
  std::vector<Triplet> tt;
  for (std::size_t n = 0; n < r.x.size(); ++n)
    if (free_of[n] >= 0)
      for (int k = 0; k < 3; ++k) tt.emplace_back(static_cast<Eigen::Index>(3 * n + k), nb + 3 * free_of[n] + k, 1.0);
  for (std::size_t i = 0; i < npile; ++i)
    for (const auto& t : ties[i].T)
      if (owner[static_cast<std::size_t>(t.row / 3)] == static_cast<int>(i) && t.col < nb1)
        tt.emplace_back(t.row, static_cast<Eigen::Index>(i) * nb1 + t.col, t.value);
  Sparse T(static_cast<Eigen::Index>(3 * r.x.size()), nq);
  T.setFromTriplets(tt.begin(), tt.end());
  std::vector<Triplet> kb;
  for (std::size_t i = 0; i < npile; ++i)
    for (Eigen::Index a = 0; a < nb1; ++a)
      for (Eigen::Index b2 = 0; b2 < nb1; ++b2)
        if (Kb1(a, b2) != 0.0) kb.emplace_back(static_cast<Eigen::Index>(i) * nb1 + a, static_cast<Eigen::Index>(i) * nb1 + b2, Kb1(a, b2));
  Sparse Kbs(nq, nq);
  Kbs.setFromTriplets(kb.begin(), kb.end());
  std::vector<char> inside(r.bricks.size(), 0);
  for (std::size_t b2 = 0; b2 < r.bricks.size(); ++b2) {
    bool same = true;
    const int o = owner[static_cast<std::size_t>(r.bricks[b2][0])];
    for (const auto nd : r.bricks[b2]) same = same && owner[static_cast<std::size_t>(nd)] == o;
    inside[b2] = same && o >= 0;
  }
  std::vector<int> small_soil(r.bricks.size());
  for (std::size_t b2 = 0; b2 < r.bricks.size(); ++b2) small_soil[b2] = c.soil_of[static_cast<std::size_t>(c.all[static_cast<std::size_t>(r.parent[b2])])];
  PileSoilBlock block(r.x, r.bricks, c.soils, small_soil, inside);
  Eigen::VectorXd q = Eigen::VectorXd::Zero(nq);
  std::vector<double> u(3 * r.x.size()), f(3 * r.x.size());
  std::vector<PileTriplet> kt;
  Eigen::VectorXd qc = q;
  const auto newton = [&](double H) {
    for (int it = 0; it < 40; ++it) {
      const Eigen::VectorXd us = T * q;
      std::copy(us.data(), us.data() + us.size(), u.begin());
      std::fill(f.begin(), f.end(), 0.0);
      kt.clear();
      block.evaluate(u, f, &kt);
      Eigen::VectorXd res = T.transpose() * Eigen::Map<Eigen::VectorXd>(f.data(), static_cast<Eigen::Index>(f.size())) + Kbs * q;
      for (std::size_t i = 0; i < npile; ++i) {
        res(static_cast<Eigen::Index>(i) * nb1) -= H * std::cos(load_angle);
        res(static_cast<Eigen::Index>(i) * nb1 + 1) -= H * std::sin(load_angle);
      }
      if (res.norm() <= 1e-8 * std::max(std::abs(H), 1.0)) return true;
      std::vector<Triplet> ks;
      ks.reserve(kt.size());
      for (const auto& t : kt) ks.emplace_back(t.row, t.col, t.value);
      Sparse Ks(static_cast<Eigen::Index>(3 * r.x.size()), static_cast<Eigen::Index>(3 * r.x.size()));
      Ks.setFromTriplets(ks.begin(), ks.end());
      const Sparse K = Sparse(T.transpose() * Ks * T) + Kbs;
      Eigen::SimplicialLDLT<Sparse> ldlt(K);
      q -= ldlt.solve(res);
    }
    return false;
  };
  std::function<bool(double, double, int)> reach = [&](double from, double to, int depth) {
    if (newton(to)) {
      block.commit();
      qc = q;
      return true;
    }
    q = qc;
    if (depth == 0) return false;
    const double mid = 0.5 * (from + to);
    return reach(from, mid, depth - 1) && reach(mid, to, depth - 1);
  };
  double previous = 0.0;
  out.heads.assign(npile, {});
  for (const double H : loads) {
    if (!reach(previous, H, 6)) {
      out.ok = false;
      return out;
    }
    previous = H;
    out.head.push_back(q(0) * std::cos(load_angle) + q(1) * std::sin(load_angle));
    out.moment.push_back(largest_moment(beam_elements, q.head(nb1)));
    for (std::size_t i = 0; i < npile; ++i) out.heads[i].push_back(q(static_cast<Eigen::Index>(i) * nb1));
  }
  return out;
}

// The method: the piles (nodes every delta, at x0s) on the block's own bricks, each through its own
// spring with sliders (its table from the whole block, its chains from the curve); with a neighbour
// table, each chain's curve softened by the other piles as the setup does it.
History method_history(const ClayBlock& c, double delta, double EA, double EI, double GJ, const std::vector<double>& loads,
                       const std::vector<double>& x0s = {1.5}, const PileNeighbourTable* neighbours = nullptr) {
  using S16 = femorax::PileSpring<16>;
  History out;
  const std::size_t npile = x0s.size();
  std::vector<std::vector<Point3>> piles;
  for (const double x0 : x0s) piles.push_back(ClayBlock::pile_of(delta, x0));
  const std::size_t np = piles[0].size();
  const auto nb1 = static_cast<Eigen::Index>(6 * np);
  const Eigen::Index nb = nb1 * static_cast<Eigen::Index>(npile);
  std::vector<Eigen::MatrixXd> beam_elements;
  const Eigen::MatrixXd Kb1 = beam_stiffness(piles[0], EA, EI, GJ, &beam_elements);
  std::vector<std::int32_t> eq(c.m.x.size(), -1);
  Eigen::Index nfree = 0;
  for (std::size_t n = 0; n < c.m.x.size(); ++n)
    if (!c.on_side(c.m.x[n])) eq[n] = static_cast<std::int32_t>(nfree++);
  const std::vector<double> E(c.m.bricks.size(), c.Es), nu(c.m.bricks.size(), 0.3);
  std::vector<S16::Params> springs(npile);
  std::vector<Eigen::MatrixXd> P(npile);
  for (std::size_t i = 0; i < npile; ++i) {
    const auto& pile = piles[i];
    auto pts = pile_surface_points(pile, c.R, 12, 3);
    locate_surface_points(BrickSearch(c.geo), pts);
    PatchCutOptions opt;
    opt.h_near = c.h_near;
    opt.h_along = delta;
    PatchRefinement r = refine_patch(c.m.x, c.m.bricks, c.all, c.sheets, patch_cuts(c.m.x, c.m.bricks, c.all, c.sheets, pile, c.R, pts, opt));
    for (std::size_t n = 0; n < r.x.size(); ++n) r.on_cut[n] = c.on_side(r.x[n]);
    const auto tied = pile_tied_nodes(r.x, pile, c.R, 0.25 * c.hb() + 1e-9);
    const auto shadows = pile_shadows(pile, c.R, pts, c.m.bricks);
    const auto fine_flex = pile_fine_flexibility(r, E, nu, pile, tied);
    const auto coarse_flex = pile_coarse_flexibility(c.m.x, c.m.bricks, c.all, E, nu, held_mesh_nodes(r), shadows, np);
    const PileSpringTable table = pile_spring_table(fine_flex, coarse_flex, np, femorax::kPileBand);
    S16::Params& spring = springs[i];
    spring = pile_spring_params<S16>(table, pile);
    Eigen::Map<const Eigen::MatrixXd> Ff(fine_flex.data(), nb1, nb1), Fc(coarse_flex.data(), nb1, nb1);
    const Eigen::MatrixXd dF = Ff - Fc;
    std::vector<double> F0q(2 * np);
    std::vector<PileSoftening> curveq(2 * np);
    for (std::size_t q = 0; q < 2 * np; ++q) {
      const auto a = static_cast<Eigen::Index>(q / 2);
      Eigen::Vector3d ax(spring.e[q % 2 + 1][0], spring.e[q % 2 + 1][1], spring.e[q % 2 + 1][2]);
      const double F0 = ax.dot(dF.block(6 * a, 6 * a, 3, 3) * ax);
      const int layer = c.soil_at(pile[q / 2]);
      const double su_here = c.soils[static_cast<std::size_t>(layer)].cohesi;
      PileSoftening curve = c.curves[static_cast<std::size_t>(layer)];
      if (neighbours)
        for (std::size_t j = 0; j < npile; ++j) {
          if (j == i) continue;
          const double dx = x0s[j] - x0s[i], dist = std::abs(dx);
          const double c2 = ax(0) * ax(0);  // the line of the piles is along x
          if (dist >= 6.0 * 2 * c.R) continue;
          for (std::size_t k = 0; k < curve.p.size(); ++k) curve.factor[k] *= pile_neighbour_factor(*neighbours, dist / (2 * c.R), curve.p[k] / (su_here * 2 * c.R), c2);
        }
      F0q[q] = F0;
      curveq[q] = std::move(curve);
    }
    for (std::size_t a = 0; a < np; ++a) {  // one chain in the lateral plane per node: the axes averaged
      PileSoftening curve = curveq[2 * a];
      for (std::size_t k = 0; k < curve.factor.size(); ++k) curve.factor[k] = 0.5 * (curveq[2 * a].factor[k] + curveq[2 * a + 1].factor[k]);
      const double su_here = c.soils[static_cast<std::size_t>(c.soil_at(pile[a]))].cohesi;
      pile_slider_chain(curve, su_here * 2 * c.R, (a == 0 || a == np - 1) ? 0.5 * delta : delta, 0.5 * (F0q[2 * a] + F0q[2 * a + 1]), 1.0,
                        spring.chain[2 * a]);
      spring.chain[2 * a + 1] = spring.chain[2 * a];
    }
    spring.sliders = 1;
    P[i] = Eigen::MatrixXd::Zero(nb1, 3 * nfree);
    for (const auto& sh : shadows)
      for (std::size_t row = 0; row < 6; ++row)
        for (const auto& t : sh.rows[row])
          if (eq[static_cast<std::size_t>(t.brick_node)] >= 0)
            P[i](6 * sh.node + static_cast<Eigen::Index>(row), 3 * eq[static_cast<std::size_t>(t.brick_node)] + t.dir) += t.weight;
  }
  const Eigen::Index nq = nb + 3 * nfree;
  PileSoilBlock block(c.m.x, c.m.bricks, c.soils, c.soil_of);
  std::vector<std::vector<double>> committed(npile, std::vector<double>(S16::NSTATE, 0.0)), trial = committed;
  std::vector<double> lambda(static_cast<std::size_t>(S16::NDOF)), col(static_cast<std::size_t>(S16::NDOF));
  std::vector<std::vector<double>> lambdas(npile);
  Eigen::VectorXd q = Eigen::VectorXd::Zero(nq);
  std::vector<double> u(3 * c.m.x.size(), 0.0), f(3 * c.m.x.size());
  std::vector<PileTriplet> kt;
  Eigen::VectorXd qc = q;
  const auto newton = [&](double H) {
    for (int it = 0; it < 60; ++it) {
      for (std::size_t n = 0; n < c.m.x.size(); ++n)
        for (std::size_t k = 0; k < 3; ++k) u[3 * n + k] = eq[n] >= 0 ? q(nb + 3 * eq[n] + static_cast<Eigen::Index>(k)) : 0.0;
      std::fill(f.begin(), f.end(), 0.0);
      kt.clear();
      block.evaluate(u, f, &kt);
      Eigen::VectorXd res = Eigen::VectorXd::Zero(nq);
      Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nq, nq);
      for (std::size_t i = 0; i < npile; ++i) {
        const Eigen::Index o = static_cast<Eigen::Index>(i) * nb1;
        const Eigen::VectorXd gap = q.segment(o, nb1) - P[i] * q.tail(3 * nfree);
        std::vector<double> gapv(static_cast<std::size_t>(S16::NDOF), 0.0);
        std::copy(gap.data(), gap.data() + nb1, gapv.begin());
        S16::compute(springs[i], {committed[i].data(), 1}, {trial[i].data(), 1}, gapv.data(), lambda.data());
        if (!S16::converged({trial[i].data(), 1})) return false;
        lambdas[i] = lambda;
        const Eigen::Map<Eigen::VectorXd> lam(lambda.data(), nb1);
        res.segment(o, nb1) = Kb1 * q.segment(o, nb1) + lam;
        res.tail(3 * nfree) -= P[i].transpose() * lam;
        res(o) -= H * std::cos(load_angle);
        res(o + 1) -= H * std::sin(load_angle);
        Eigen::MatrixXd Kt(nb1, nb1);
        for (Eigen::Index j = 0; j < nb1; ++j) {
          std::vector<double> dv(static_cast<std::size_t>(S16::NDOF), 0.0);
          dv[static_cast<std::size_t>(j)] = 1.0;
          S16::tangent_apply(springs[i], {committed[i].data(), 1}, lambdas[i].data(), dv.data(), col.data());
          for (Eigen::Index k2 = 0; k2 < nb1; ++k2) Kt(k2, j) = col[static_cast<std::size_t>(k2)];
        }
        K.block(o, o, nb1, nb1) = Kb1 + Kt;
        K.block(o, nb, nb1, 3 * nfree) = -Kt * P[i];
        K.block(nb, o, 3 * nfree, nb1) = -P[i].transpose() * Kt;
        K.bottomRightCorner(3 * nfree, 3 * nfree) += P[i].transpose() * Kt * P[i];
      }
      for (std::size_t n = 0; n < c.m.x.size(); ++n)
        if (eq[n] >= 0)
          for (std::size_t k = 0; k < 3; ++k) res(nb + 3 * eq[n] + static_cast<Eigen::Index>(k)) += f[3 * n + k];
      if (res.norm() <= 1e-8 * std::max(std::abs(H), 1.0)) return true;
      for (const auto& t : kt) {
        const auto ni = static_cast<std::size_t>(t.row / 3), nj = static_cast<std::size_t>(t.col / 3);
        if (eq[ni] >= 0 && eq[nj] >= 0) K(nb + 3 * eq[ni] + t.row % 3, nb + 3 * eq[nj] + t.col % 3) += t.value;
      }
      q -= K.ldlt().solve(res);
    }
    return false;
  };
  std::function<bool(double, double, int)> reach = [&](double from, double to, int depth) {
    if (newton(to)) {
      block.commit();
      committed = trial;
      qc = q;
      return true;
    }
    q = qc;
    if (depth == 0) return false;
    const double mid = 0.5 * (from + to);
    return reach(from, mid, depth - 1) && reach(mid, to, depth - 1);
  };
  double previous = 0.0;
  out.heads.assign(npile, {});
  for (const double H : loads) {
    if (!reach(previous, H, 6)) {
      out.ok = false;
      return out;
    }
    previous = H;
    out.head.push_back(q(0) * std::cos(load_angle) + q(1) * std::sin(load_angle));
    out.moment.push_back(largest_moment(beam_elements, q.head(nb1)));
    for (std::size_t i = 0; i < npile; ++i) out.heads[i].push_back(q(static_cast<Eigen::Index>(i) * nb1));
  }
  return out;
}

// Step 10, a pile group: two piles 2 m (3.3 D) apart in x in a 5 x 3 x 5 block of clay, both pushed
// along x (in line) to 150 kN; the method without and with the neighbour factor (the real table,
// pile_neighbour_table at 2, 3, 4, 6 D) against the reference (both piles tied to the block refined).
// A measurement (release build, a few minutes).
TEST(PileYield, DISABLED_TwoPilesInLine) {
  const ClayBlock c(5);
  const std::vector<double> loads{25.0, 50.0, 75.0, 100.0, 125.0, 150.0};
  const std::vector<double> x0s{1.5, 3.5};
  const double R = c.R, Ep = 30.0e6, EA = Ep * M_PI * R * R, EI = Ep * M_PI * R * R * R * R / 4.0, GJ = Ep / 2.4 * M_PI * R * R * R * R / 2.0;
  std::size_t nbricks = 0;
  const History ref = fine_history(c, 0.5, EA, EI, GJ, loads, &nbricks, x0s);
  ASSERT_TRUE(ref.ok) << "the reference stopped at load " << ref.head.size();
  const History alone = method_history(c, 0.5, EA, EI, GJ, loads, x0s, nullptr);
  ASSERT_TRUE(alone.ok);
  const PileNeighbourTable table = pile_neighbour_table(c.soil, {2.0, 3.0, 4.0, 6.0}, {2.0, 4.0, 6.0, 8.0, 10.0});
  const History group = method_history(c, 0.5, EA, EI, GJ, loads, x0s, &table);
  ASSERT_TRUE(group.ok);
  std::printf("[pile yield, group] the reference: %zu small bricks\n", nbricks);
  for (std::size_t i = 0; i < x0s.size(); ++i) {
    std::printf("[pile yield, group] pile %zu, head over the reference's, without / with the neighbour factor:", i);
    for (std::size_t st = 1; st < loads.size(); st += 2)
      std::printf("  %.0f kN: %.3f / %.3f (%.2f mm)", loads[st], alone.heads[i][st] / ref.heads[i][st], group.heads[i][st] / ref.heads[i][st], 1e3 * ref.heads[i][st]);
    std::printf("\n");
  }
}

// The node-spacing study with yielding clay (docs/design.md, "The node-spacing study"): the block and a
// 3 m pile pushed sideways at its head. The reference: nodes every 0.25 m tied to the block refined
// (small bricks of R / 2). The method at node spacings of 0.5, 0.75, 1.0 and 1.5 m (0.83 to 2.5 D) on
// the block's 1 m bricks. For E_pile / E_soil 1000 (to 150 kN) and 100 (to 75 kN: at 150 kN the soil at
// the softer pile's head fails). A measurement (release build, about 10 minutes).
TEST(PileYield, DISABLED_TheNodeSpacingWithYieldingClay) {
  const ClayBlock c;
  const std::vector<double> loads0{12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5, 100.0, 112.5, 125.0, 137.5, 150.0};
  for (const double Ep : {30.0e6, 3.0e6}) {
    std::vector<double> loads = loads0;
    for (auto& H : loads) H *= Ep > 1e7 ? 1.0 : 0.5;
    const double R = c.R, EA = Ep * M_PI * R * R, EI = Ep * M_PI * R * R * R * R / 4.0, GJ = Ep / 2.4 * M_PI * R * R * R * R / 2.0;
    std::size_t nbricks = 0;
    const History ref = fine_history(c, 0.25, EA, EI, GJ, loads, &nbricks);
    ASSERT_TRUE(ref.ok);
    std::printf("[spacing, yielding] E_pile / E_soil %.0f, the reference (%zu small bricks): head %.3f mm at %.0f kN, %.3f mm at %.0f kN\n", Ep / c.Es,
                nbricks, 1e3 * ref.head[3], loads[3], 1e3 * ref.head[11], loads[11]);
    for (const double delta : {0.5, 0.75, 1.0, 1.5}) {
      const History h = method_history(c, delta, EA, EI, GJ, loads);
      ASSERT_TRUE(h.ok);
      std::printf("[spacing, yielding] E_pile / E_soil %.0f, Delta / D %.2f, head / moment over the reference's:", Ep / c.Es, delta / (2 * R));
      for (const std::size_t st : {3u, 7u, 11u}) std::printf("  %.0f kN: %.3f / %.3f", loads[st], h.head[st] / ref.head[st], h.moment[st] / ref.moment[st]);
      std::printf("\n");
      std::fflush(stdout);
    }
  }
}

// One load cycle (step 10): the stiff pile pushed to +100 kN, reversed to -100 kN and back to 0, in
// steps of 12.5 kN; the method (nodes every 0.5 m) against the reference (nodes every 0.25 m) along the
// whole path: the sliders' unloading and reloading (Masing) against the yielding soil's. A measurement
// (release build).
TEST(PileYield, DISABLED_OneLoadCycle) {
  const ClayBlock c;
  std::vector<double> loads;
  for (int i = 1; i <= 8; ++i) loads.push_back(12.5 * i);
  for (int i = 7; i >= -8; --i) loads.push_back(12.5 * i);
  for (int i = -7; i <= 0; ++i) loads.push_back(12.5 * i);
  const double R = c.R, Ep = 30.0e6, EA = Ep * M_PI * R * R, EI = Ep * M_PI * R * R * R * R / 4.0, GJ = Ep / 2.4 * M_PI * R * R * R * R / 2.0;
  const History ref = fine_history(c, 0.25, EA, EI, GJ, loads);
  ASSERT_TRUE(ref.ok) << "the reference stopped at load " << ref.head.size() << " of " << loads.size();
  const History h = method_history(c, 0.5, EA, EI, GJ, loads);
  ASSERT_TRUE(h.ok) << "the method stopped at load " << h.head.size() << " of " << loads.size();
  double peak = 0.0, worst = 0.0;
  for (const double v : ref.head) peak = std::max(peak, std::abs(v));
  for (std::size_t i = 0; i < loads.size(); ++i) worst = std::max(worst, std::abs(h.head[i] - ref.head[i]));
  const std::size_t top = 7, bottom = 23, end = loads.size() - 1, zero_down = 15;
  std::printf("[pile yield, cycle] head, method / reference (mm): +100 kN %.3f / %.3f; back at 0 %.3f / %.3f; -100 kN %.3f / %.3f; "
              "the end at 0 %.3f / %.3f; the largest difference %.1f %% of the peak\n",
              1e3 * h.head[top], 1e3 * ref.head[top], 1e3 * h.head[zero_down], 1e3 * ref.head[zero_down], 1e3 * h.head[bottom], 1e3 * ref.head[bottom],
              1e3 * h.head[end], 1e3 * ref.head[end], 100.0 * worst / peak);
  EXPECT_LT(worst, 0.15 * peak);
}

// Step 10, layers: the clay block with a soft upper layer (cohesion 15 kPa from z = 4 to the surface,
// 30 kPa below; the same moduli), the stiff pile pushed to 100 kN; each pile node's chain from its own
// layer's curve (as the setup does). Against the reference with both layers. A measurement.
TEST(PileYield, DISABLED_TwoLayersOfClay) {
  const ClayBlock c(3, 15.0, 4.0);
  const std::vector<double> loads{12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5, 100.0};
  const double R = c.R, Ep = 30.0e6, EA = Ep * M_PI * R * R, EI = Ep * M_PI * R * R * R * R / 4.0, GJ = Ep / 2.4 * M_PI * R * R * R * R / 2.0;
  const History ref = fine_history(c, 0.25, EA, EI, GJ, loads);
  ASSERT_TRUE(ref.ok) << "the reference stopped at load " << ref.head.size();
  const History h = method_history(c, 0.5, EA, EI, GJ, loads);
  ASSERT_TRUE(h.ok) << "the method stopped at load " << h.head.size();
  std::printf("[pile yield, layers] head / moment over the reference's:");
  for (const std::size_t st : {1u, 3u, 5u, 7u})
    std::printf("  %.0f kN: %.3f / %.3f (%.2f mm)", loads[st], h.head[st] / ref.head[st], h.moment[st] / ref.moment[st], 1e3 * ref.head[st]);
  std::printf("\n");
}

// The two lateral directions at once: the pile pushed at 45 degrees to the block's axes (and to its
// sliders' axes, which yield one at a time) to 150 kN, against the fine model, and the same pile pushed
// along x. A measurement of the sliders' independence (docs/design.md, "Known weak spots").
TEST(PileYield, DISABLED_APushAt45Degrees) {
  const ClayBlock c;
  const std::vector<double> loads{25.0, 50.0, 75.0, 100.0, 125.0, 150.0};
  const double R = c.R, Ep = 30.0e6, EA = Ep * M_PI * R * R, EI = Ep * M_PI * R * R * R * R / 4.0, GJ = Ep / 2.4 * M_PI * R * R * R * R / 2.0;
  for (const double angle : {0.0, M_PI / 4.0}) {
    load_angle = angle;
    const History ref = fine_history(c, 0.25, EA, EI, GJ, loads);
    ASSERT_TRUE(ref.ok) << "the reference stopped at load " << ref.head.size();
    const History h = method_history(c, 0.5, EA, EI, GJ, loads);
    ASSERT_TRUE(h.ok) << "the method stopped at load " << h.head.size();
    std::printf("[pile yield, direction] %.0f degrees, head along the load / largest moment over the reference's:", angle * 180.0 / M_PI);
    for (const std::size_t st : {1u, 3u, 5u})
      std::printf("  %.0f kN: %.3f / %.3f (%.2f mm)", loads[st], h.head[st] / ref.head[st], h.moment[st] / ref.moment[st], 1e3 * ref.head[st]);
    std::printf("\n");
    std::fflush(stdout);
  }
  load_angle = 0.0;
}

}  // namespace
