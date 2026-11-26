#include "compile/pile_slice.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>

#include "io/h5.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"

namespace femorax::compile {

namespace {

using Mat = PressureIndependMultiYield<20>;

template <class Brick>
PileSlicePush slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                        const PressureIndependMultiYieldInput& soil, const std::vector<std::int32_t>& section,
                        const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                        const std::vector<double>& steps) {
  const std::size_t nn = x.size(), ne = bricks.size();
  if (held.size() != nn || axis < 0 || axis > 2 || !(thickness > 0.0)) throw io::ModelError("pile interface: a slice's input is inconsistent");
  typename Brick::Params prm{};
  if (Mat::setup(soil, prm.mat) != Mat::Ok) throw io::ModelError("pile interface: the soil of a slice is not a valid PressureIndependMultiYield material");
  prm.mat.loadStage = 1;
  std::vector<char> in_section(nn, 0);
  for (const auto n : section) in_section[static_cast<std::size_t>(n)] = 1;
  std::vector<int> eq(3 * nn, -1);
  int nf = 0;
  for (std::size_t n = 0; n < nn; ++n)
    for (int k = 0; k < 3; ++k)
      if (!held[n] && !in_section[n] && k != axis) eq[3 * n + static_cast<std::size_t>(k)] = nf++;
  std::vector<char> active(ne, 0);
  for (std::size_t e = 0; e < ne; ++e)
    for (const auto n : bricks[e]) active[e] = active[e] || !in_section[static_cast<std::size_t>(n)];
  const std::size_t ns = static_cast<std::size_t>(Mat::NSTATE), ngp = static_cast<std::size_t>(Brick::NGP), per = ngp * ns;
  std::vector<double> committed(ne * per), trial(ne * per);
  for (std::size_t e = 0; e < ne; ++e)
    for (std::size_t g = 0; g < ngp; ++g) Mat::initial_state(prm.mat, Strided<double>{committed.data() + e * per + g * ns, 1});
  trial = committed;
  std::vector<double> u(3 * nn, 0.0), f(3 * nn);
  PileSlicePush out;
  std::vector<Eigen::Triplet<double>> kt;
  // Newton from the current u (and the committed state) to the section's displacement lambda.
  const auto solve_to = [&](double lambda) {
    for (const auto n : section)
      for (std::size_t k = 0; k < 3; ++k) u[3 * static_cast<std::size_t>(n) + k] = lambda * dir[k];
    bool converged = false;
    double reference = 0.0;
    for (int it = 0; it < 40 && !converged; ++it) {
      std::fill(f.begin(), f.end(), 0.0);
      kt.clear();
      for (std::size_t e = 0; e < ne; ++e) {
        if (!active[e]) continue;
        double xe[8][3], ue[24], ve[24] = {}, fe[24], Ke[24][24];
        for (std::size_t a = 0; a < 8; ++a)
          for (std::size_t k = 0; k < 3; ++k) {
            xe[a][k] = x[static_cast<std::size_t>(bricks[e][a])][k];
            ue[3 * a + k] = u[3 * static_cast<std::size_t>(bricks[e][a]) + k];
          }
        Brick::template compute<true>(prm, Rayleigh{}, xe, ue, ve, PointArray<const double>{committed.data() + e * per, 1, static_cast<int>(ns)},
                             PointArray<double>{trial.data() + e * per, 1, static_cast<int>(ns)}, fe, Ke);
        for (std::size_t i = 0; i < 24; ++i) {
          const std::size_t gi = 3 * static_cast<std::size_t>(bricks[e][i / 3]) + i % 3;
          f[gi] += fe[i];
          if (eq[gi] < 0) continue;
          for (std::size_t j = 0; j < 24; ++j) {
            const std::size_t gj = 3 * static_cast<std::size_t>(bricks[e][j / 3]) + j % 3;
            if (eq[gj] >= 0) kt.emplace_back(eq[gi], eq[gj], Ke[i][j]);
          }
        }
      }
      Eigen::VectorXd r(nf);
      double reaction = 0.0;
      for (std::size_t g = 0; g < 3 * nn; ++g) {
        if (eq[g] >= 0) r(eq[g]) = f[g];
        else reaction += f[g] * f[g];
      }
      if (it == 0) reference = std::max(r.norm(), std::sqrt(reaction));
      if (r.norm() <= 1e-9 * std::max(reference, 1e-300)) {
        converged = true;
        break;
      }
      Eigen::SparseMatrix<double> K(nf, nf);
      K.setFromTriplets(kt.begin(), kt.end());
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(K);
      if (ldlt.info() != Eigen::Success) break;
      const Eigen::VectorXd du = ldlt.solve(-r);
      for (std::size_t g = 0; g < 3 * nn; ++g)
        if (eq[g] >= 0) u[g] += du(eq[g]);
    }
    return converged;
  };
  // A step that does not converge is cut in halves (from the last converged state), up to ten times.
  double reached = 0.0;
  std::vector<double> u_reached = u;
  for (const double target : steps) {
    double to = target;
    int cuts = 0;
    bool failed = false;
    while (true) {
      if (solve_to(to)) {
        committed = trial;
        reached = to;
        u_reached = u;
        if (to == target) break;
        to = target;
      } else {
        u = u_reached;
        if (++cuts > 10) {
          failed = true;
          break;
        }
        to = 0.5 * (reached + to);
      }
    }
    if (failed) {
      out.complete = false;
      break;
    }
    const double lambda = target;
    double force = 0.0;
    for (const auto n : section)
      for (std::size_t k = 0; k < 3; ++k) force += f[3 * static_cast<std::size_t>(n) + k] * dir[k];
    out.y.push_back(lambda);
    out.p.push_back(force / thickness);
  }
  return out;
}

}  // namespace

PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<std::int32_t>& section,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& steps, PileSoilElement element) {
  if (element == PileSoilElement::SSPbrick) return slab_push<SSPbrick<Mat>>(x, bricks, soil, section, held, axis, dir, thickness, steps);
  return slab_push<StdBrick<Mat>>(x, bricks, soil, section, held, axis, dir, thickness, steps);
}

}  // namespace femorax::compile
