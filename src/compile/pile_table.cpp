#include "compile/pile_table.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <map>

#include "io/h5.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"

namespace femorax::compile {

namespace {

using Sparse = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;
using Brick = StdBrick<ElasticIsotropic>;

// One brick's stiffness from the element's own physics, added at its nodes' rows (3 per node).
template <class Element>
void add_element(const std::vector<std::array<double, 3>>& x, const BrickNodes& b, double E, double nu,
                 std::vector<Triplet>& out) {
  typename Element::Params p{};
  p.mat.E = E;
  p.mat.v = nu;
  p.mat.rho = 0.0;
  double xe[8][3], u[24] = {}, v[24] = {}, fe[24], Ke[24][24];
  for (std::size_t a = 0; a < 8; ++a)
    for (std::size_t k = 0; k < 3; ++k) xe[a][k] = x[static_cast<std::size_t>(b[a])][k];
  Element::template compute<true>(p, Rayleigh{}, xe, u, v, {}, {}, fe, Ke);
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
      out.emplace_back(3 * b[static_cast<std::size_t>(i / 3)] + i % 3, 3 * b[static_cast<std::size_t>(j / 3)] + j % 3, Ke[i][j]);
}
void add_brick(const std::vector<std::array<double, 3>>& x, const BrickNodes& b, double E, double nu,
               std::vector<Triplet>& out, PileSoilElement element = PileSoilElement::StdBrick) {
  if (element == PileSoilElement::SSPbrick) add_element<SSPbrick<ElasticIsotropic>>(x, b, E, nu, out);
  else add_element<Brick>(x, b, E, nu, out);
}

std::vector<double> rows_of(const Eigen::MatrixXd& F) {
  std::vector<double> out(static_cast<std::size_t>(F.size()));
  for (Eigen::Index i = 0; i < F.rows(); ++i)
    for (Eigen::Index j = 0; j < F.cols(); ++j) out[static_cast<std::size_t>(i * F.cols() + j)] = 0.5 * (F(i, j) + F(j, i));
  return out;
}

void check_soil(const std::vector<double>& E, const std::vector<double>& nu, std::size_t n) {
  if (E.size() != n || nu.size() != n) throw io::ModelError("pile interface: a patch needs E and nu for each of its bricks");
  for (std::size_t i = 0; i < n; ++i)
    if (!(E[i] > 0.0) || !(nu[i] > -1.0 && nu[i] < 0.5)) throw io::ModelError("pile interface: the soil of a patch needs E > 0 and -1 < nu < 0.5");
}

}  // namespace

PileTie pile_tie(const PatchRefinement& r, const std::vector<Point3>& pile_nodes, const std::vector<PileTiedNode>& tied) {
  const std::size_t nn = r.x.size(), nb = 6 * pile_nodes.size();
  if (pile_nodes.size() < 2) throw io::ModelError("pile interface: a pile needs two nodes or more");
  double e[3][3];
  pile_frame(pile_nodes.front(), pile_nodes.back(), e);
  std::vector<std::int32_t> tie(nn, -1);
  for (std::size_t t = 0; t < tied.size(); ++t) tie[static_cast<std::size_t>(tied[t].node)] = static_cast<std::int32_t>(t);
  PileTie out;
  out.inside.assign(r.bricks.size(), 0);
  for (std::size_t b = 0; b < r.bricks.size(); ++b) {
    bool all = true;
    for (const auto n : r.bricks[b]) all = all && tie[static_cast<std::size_t>(n)] >= 0;
    out.inside[b] = all;
  }
  // u = T [pile DOFs; free DOFs].
  std::vector<std::int32_t>& free_of = out.free_of;
  free_of.assign(nn, -1);
  std::int32_t nf = 0;
  for (std::size_t n = 0; n < nn; ++n)
    if (tie[n] < 0 && !r.on_cut[n]) free_of[n] = nf++;
  for (std::size_t n = 0; n < nn; ++n) {
    if (free_of[n] >= 0) {
      for (int k = 0; k < 3; ++k) out.T.push_back(PileTriplet{3 * static_cast<int>(n) + k, static_cast<int>(nb) + 3 * free_of[n] + k, 1.0});
      continue;
    }
    if (tie[n] < 0) continue;  // held
    const PileTiedNode& t = tied[static_cast<std::size_t>(tie[n])];
    const auto sg = static_cast<std::size_t>(t.segment);
    const Point3 &a = pile_nodes[sg], &c = pile_nodes[sg + 1];
    const double h = std::sqrt((c[0] - a[0]) * (c[0] - a[0]) + (c[1] - a[1]) * (c[1] - a[1]) + (c[2] - a[2]) * (c[2] - a[2]));
    const double q = t.s, y = t.r[0] * e[1][0] + t.r[1] * e[1][1] + t.r[2] * e[1][2], z = t.r[0] * e[2][0] + t.r[1] * e[2][1] + t.r[2] * e[2][2];
    const double H[4] = {1 - 3 * q * q + 2 * q * q * q, h * (q - 2 * q * q + q * q * q), 3 * q * q - 2 * q * q * q, h * (-q * q + q * q * q)};
    const double D[4] = {(-6 * q + 6 * q * q) / h, 1 - 4 * q + 3 * q * q, (6 * q - 6 * q * q) / h, -2 * q + 3 * q * q};
    // Local DOFs of the segment: per node (axial, v, w, twist, rotation about y, rotation about z).
    double B[3][12] = {};
    static constexpr int iv[4] = {1, 5, 7, 11}, iw[4] = {2, 4, 8, 10};
    static constexpr double sw[4] = {1.0, -1.0, 1.0, -1.0};
    B[0][0] = 1 - q;
    B[0][6] = q;
    for (int k = 0; k < 4; ++k) {
      B[0][iv[k]] += -y * D[k];
      B[0][iw[k]] += -z * sw[k] * D[k];
      B[1][iv[k]] += H[k];
      B[2][iw[k]] += sw[k] * H[k];
    }
    B[1][3] += -z * (1 - q);
    B[1][9] += -z * q;
    B[2][3] += y * (1 - q);
    B[2][9] += y * q;
    // Global displacement = e^T B (e on each triple of global DOFs).
    for (int g = 0; g < 3; ++g)
      for (int blk = 0; blk < 4; ++blk)
        for (int m = 0; m < 3; ++m) {
          double w = 0.0;
          for (int i = 0; i < 3; ++i)
            for (int l = 0; l < 3; ++l) w += e[i][g] * B[i][3 * blk + l] * e[l][m];
          if (w != 0.0) out.T.push_back(PileTriplet{3 * static_cast<int>(n) + g, 6 * static_cast<int>(sg) + 3 * blk + m, w});
        }
  }
  out.free_count = nf;
  return out;
}

std::vector<double> pile_fine_flexibility(const PatchRefinement& r, const std::vector<double>& E,
                                          const std::vector<double>& nu, const std::vector<Point3>& pile_nodes,
                                          const std::vector<PileTiedNode>& tied) {
  const std::size_t nn = r.x.size(), nb = 6 * pile_nodes.size();
  std::size_t np = 0;
  for (const auto p : r.parent) np = std::max(np, static_cast<std::size_t>(p) + 1);
  check_soil(E, nu, np);
  if (pile_nodes.size() < 2) throw io::ModelError("pile interface: a pile needs two nodes or more");
  const PileTie tie = pile_tie(r, pile_nodes, tied);
  const std::int32_t nf = tie.free_count;
  // The soil's stiffness on the small nodes.
  std::vector<Triplet> ks;
  ks.reserve(576 * r.bricks.size());
  for (std::size_t b = 0; b < r.bricks.size(); ++b) {
    if (!tie.inside[b]) add_brick(r.x, r.bricks[b], E[static_cast<std::size_t>(r.parent[b])], nu[static_cast<std::size_t>(r.parent[b])], ks);
  }
  Sparse Ks(static_cast<Eigen::Index>(3 * nn), static_cast<Eigen::Index>(3 * nn));
  Ks.setFromTriplets(ks.begin(), ks.end());
  std::vector<Triplet> tt;
  tt.reserve(tie.T.size());
  for (const auto& t : tie.T) tt.emplace_back(t.row, t.col, t.value);
  Sparse T(static_cast<Eigen::Index>(3 * nn), static_cast<Eigen::Index>(nb) + 3 * nf);
  T.setFromTriplets(tt.begin(), tt.end());
  const Sparse K = (T.transpose() * Ks * T).pruned();
  const auto b = static_cast<Eigen::Index>(nb), f = static_cast<Eigen::Index>(3 * nf);
  // The blocks taken entry by entry: Eigen 3.4's iterator over a block of a sparse matrix recurses without
  // end when nvcc compiles it (the CUDA build's setup filled the memory; found on the H200, 2026-11-28).
  std::vector<Triplet> tff;
  tff.reserve(static_cast<std::size_t>(K.nonZeros()));
  Eigen::MatrixXd Kfb = Eigen::MatrixXd::Zero(f, b), Kbb = Eigen::MatrixXd::Zero(b, b);
  for (Eigen::Index c = 0; c < K.outerSize(); ++c)
    for (Sparse::InnerIterator it(K, c); it; ++it) {
      const Eigen::Index i = it.row(), j = it.col();
      if (i >= b && j >= b) tff.emplace_back(i - b, j - b, it.value());
      else if (i >= b) Kfb(i - b, j) = it.value();
      else if (j < b) Kbb(i, j) = it.value();
    }
  Sparse Kff(f, f);
  Kff.setFromTriplets(tff.begin(), tff.end());
  Eigen::SimplicialLDLT<Sparse> ldlt(Kff);
  if (ldlt.info() != Eigen::Success) throw io::ModelError("pile interface: the fine patch problem of a pile could not be factorized");
  Eigen::MatrixXd S = Kbb - Kfb.transpose() * ldlt.solve(Kfb);
  S = 0.5 * (S + S.transpose()).eval();
  // The pile nodes with soil on them (a tied node on one of their segments); the others keep zero rows.
  std::vector<char> active(pile_nodes.size(), 0);
  for (const auto& t : tied) active[static_cast<std::size_t>(t.segment)] = active[static_cast<std::size_t>(t.segment) + 1] = 1;
  std::vector<Eigen::Index> dofs;
  for (std::size_t a = 0; a < active.size(); ++a)
    if (active[a])
      for (Eigen::Index k = 0; k < 6; ++k) dofs.push_back(static_cast<Eigen::Index>(6 * a) + k);
  const auto na = static_cast<Eigen::Index>(dofs.size());
  Eigen::MatrixXd Sa(na, na);
  for (Eigen::Index i = 0; i < na; ++i)
    for (Eigen::Index j = 0; j < na; ++j) Sa(i, j) = S(dofs[static_cast<std::size_t>(i)], dofs[static_cast<std::size_t>(j)]);
  Eigen::LDLT<Eigen::MatrixXd> dense(Sa);
  if (na == 0 || dense.info() != Eigen::Success || !dense.isPositive())
    throw io::ModelError("pile interface: the soil does not hold a pile in its fine patch problem (no small node inside the pile, or a patch that is not held)");
  const Eigen::MatrixXd Fa = dense.solve(Eigen::MatrixXd::Identity(na, na));
  Eigen::MatrixXd F = Eigen::MatrixXd::Zero(b, b);
  for (Eigen::Index i = 0; i < na; ++i)
    for (Eigen::Index j = 0; j < na; ++j) F(dofs[static_cast<std::size_t>(i)], dofs[static_cast<std::size_t>(j)]) = Fa(i, j);
  return rows_of(F);
}

std::vector<double> pile_fine_flexibility(const PatchRefinement& r, const std::vector<double>& E,
                                          const std::vector<double>& nu, const std::vector<Point3>& pile_nodes,
                                          double radius, double small_brick, PileTieRule rule,
                                          const std::vector<char>* embedded_segments) {
  const auto with_margin = [&](double bricks) {
    // A node on the limit itself (the cuts put nodes at R) is inside: a small tolerance.
    return pile_fine_flexibility(r, E, nu, pile_nodes,
                                 pile_tied_nodes(r.x, pile_nodes, radius, bricks * small_brick + 1e-9 * radius, embedded_segments, 0.25 * small_brick));
  };
  switch (rule) {
    case PileTieRule::Within: return with_margin(0.0);
    case PileTieRule::QuarterBrick: return with_margin(0.25);
    case PileTieRule::HalfBrick: return with_margin(0.5);
    case PileTieRule::Mean: break;
  }
  std::vector<double> thin = with_margin(0.0);
  const std::vector<double> fat = with_margin(0.25);
  for (std::size_t i = 0; i < thin.size(); ++i) thin[i] = 0.5 * (thin[i] + fat[i]);
  return thin;
}

PileSpringTable pile_spring_table(const std::vector<double>& fine, const std::vector<double>& coarse,
                                  std::size_t pile_node_count, int band_nodes, double floor_fraction) {
  if (!(floor_fraction > 0.0)) floor_fraction = kPileFlexibilityFloor;
  const std::size_t n = 6 * pile_node_count;
  if (fine.size() != n * n || coarse.size() != n * n) throw io::ModelError("pile interface: the flexibilities of a pile do not have its size");
  const auto N = static_cast<Eigen::Index>(n);
  using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::MatrixXd Ff = Eigen::Map<const RowMatrix>(fine.data(), N, N), Fc = Eigen::Map<const RowMatrix>(coarse.data(), N, N);
  PileSpringTable out;
  out.n = n;
  out.band = band_nodes;
  out.active.assign(pile_node_count, 0);
  std::vector<Eigen::Index> dofs;
  for (std::size_t a = 0; a < pile_node_count; ++a) {
    out.active[a] = Ff(static_cast<Eigen::Index>(6 * a), static_cast<Eigen::Index>(6 * a)) > 0.0;
    if (out.active[a])
      for (Eigen::Index k = 0; k < 6; ++k) dofs.push_back(static_cast<Eigen::Index>(6 * a) + k);
  }
  const auto na = static_cast<Eigen::Index>(dofs.size());
  if (na == 0) throw io::ModelError("pile interface: a pile without soil on any of its nodes has no spring table");
  Eigen::MatrixXd dF(na, na);
  for (Eigen::Index i = 0; i < na; ++i)
    for (Eigen::Index j = 0; j < na; ++j) {
      const auto I = dofs[static_cast<std::size_t>(i)], J = dofs[static_cast<std::size_t>(j)];
      dF(i, j) = 0.5 * (Ff(I, J) - Fc(I, J) + Ff(J, I) - Fc(J, I));
    }
  const Eigen::LLT<Eigen::MatrixXd> missing(dF);
  Eigen::MatrixXd K;
  if (missing.info() == Eigen::Success) {
    K = missing.solve(Eigen::MatrixXd::Identity(na, na));
  } else {
    // In some motions the coarse bricks are already as soft as the fine soil (seen on distorted bricks
    // with two pile nodes a brick: 1 to 3 motions of 150, -1e-4 of the largest value; docs/design.md,
    // "The connections along the pile"). Little or nothing is missing there: those motions' flexibility
    // is raised to kPileFlexibilityFloor times the fine soil's smallest, instead of refusing the pile.
    Eigen::MatrixXd Fa(na, na);
    for (Eigen::Index i = 0; i < na; ++i)
      for (Eigen::Index j = 0; j < na; ++j)
        Fa(i, j) = 0.5 * (Ff(dofs[static_cast<std::size_t>(i)], dofs[static_cast<std::size_t>(j)]) + Ff(dofs[static_cast<std::size_t>(j)], dofs[static_cast<std::size_t>(i)]));
    const double fine_min = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Fa, Eigen::EigenvaluesOnly).eigenvalues()(0);
    if (!(fine_min > 0.0)) throw io::ModelError("pile interface: the fine patch's flexibility of a pile is not positive definite");
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(dF);
    const Eigen::VectorXd& ev = es.eigenvalues();
    const double floor = floor_fraction * fine_min;
    Eigen::VectorXd inv(na);
    for (Eigen::Index i = 0; i < na; ++i) {
      if (ev(i) < floor) ++out.floored;
      inv(i) = 1.0 / std::max(ev(i), floor);
    }
    K = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
  }
  K = 0.5 * (K + K.transpose()).eval();
  const Eigen::LLT<Eigen::MatrixXd> llt(K);
  if (llt.info() != Eigen::Success) throw io::ModelError("pile interface: the spring table of a pile is not positive definite");
  Eigen::MatrixXd L = llt.matrixL();
  if (band_nodes >= 0)
    for (Eigen::Index i = 0; i < na; ++i)
      for (Eigen::Index j = 0; j < i; ++j)
        if (dofs[static_cast<std::size_t>(i)] / 6 - dofs[static_cast<std::size_t>(j)] / 6 > band_nodes) L(i, j) = 0.0;
  const Eigen::MatrixXd Kb = L * L.transpose();
  out.L.assign(n * n, 0.0);
  out.K.assign(n * n, 0.0);
  for (Eigen::Index i = 0; i < na; ++i)
    for (Eigen::Index j = 0; j < na; ++j) {
      const auto at = static_cast<std::size_t>(dofs[static_cast<std::size_t>(i)] * N + dofs[static_cast<std::size_t>(j)]);
      if (j <= i) out.L[at] = L(i, j);
      out.K[at] = 0.5 * (Kb(i, j) + Kb(j, i));
    }
  return out;
}

std::vector<std::int32_t> held_mesh_nodes(const PatchRefinement& r) {
  std::vector<std::int32_t> out;
  for (std::size_t n = 0; n < r.x.size(); ++n)
    if (r.coarse_node[n] >= 0 && r.on_cut[n]) out.push_back(r.coarse_node[n]);
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<double> pile_coarse_flexibility(const std::vector<std::array<double, 3>>& mesh_x,
                                            const std::vector<BrickNodes>& mesh_bricks,
                                            const std::vector<std::int32_t>& patch, const std::vector<double>& E,
                                            const std::vector<double>& nu, const std::vector<std::int32_t>& held,
                                            const std::vector<PileShadow>& shadows, std::size_t pile_node_count,
                                            PileSoilElement element, const std::vector<PileCoarseTie>* tie) {
  check_soil(E, nu, patch.size());
  // The patch's free nodes, numbered in order of their mesh ids.
  std::map<std::int32_t, std::int32_t> local;
  for (const auto b : patch)
    for (const auto n : mesh_bricks[static_cast<std::size_t>(b)]) local.emplace(n, -1);
  for (const auto n : held) local.erase(n);
  std::int32_t nf = 0;
  for (auto& [node, id] : local) id = nf++;
  std::vector<Triplet> ks;
  for (std::size_t l = 0; l < patch.size(); ++l) {
    std::vector<Triplet> el;
    add_brick(mesh_x, mesh_bricks[static_cast<std::size_t>(patch[l])], E[l], nu[l], el, element);
    for (const auto& t : el) {
      const auto i = local.find(t.row() / 3), j = local.find(t.col() / 3);
      if (i != local.end() && j != local.end()) ks.emplace_back(3 * i->second + t.row() % 3, 3 * j->second + t.col() % 3, t.value());
    }
  }
  Sparse K(3 * nf, 3 * nf);
  K.setFromTriplets(ks.begin(), ks.end());
  const auto nb = static_cast<Eigen::Index>(6 * pile_node_count);
  Eigen::MatrixXd Pt = Eigen::MatrixXd::Zero(3 * nf, nb);
  for (const auto& sh : shadows) {
    if (sh.node < 0 || static_cast<std::size_t>(sh.node) >= pile_node_count) throw io::ModelError("pile interface: a shadow names a pile node the pile does not have");
    for (std::size_t row = 0; row < 6; ++row)
      for (const auto& t : sh.rows[row]) {
        const auto it = local.find(static_cast<std::int32_t>(t.brick_node));  // a mesh node index here
        if (it != local.end()) Pt(3 * it->second + t.dir, 6 * sh.node + static_cast<Eigen::Index>(row)) += t.weight;
      }
  }
  if (tie && !tie->empty()) {
    // u = T [free soil DOFs; pile DOFs]: a tied node's DOF is its terms on the pile's DOFs.
    std::map<std::pair<std::int32_t, int>, const PileCoarseTie*> tied;
    for (const auto& t : *tie) {
      const auto it = local.find(t.node);
      if (it != local.end()) tied[{it->second, t.dir}] = &t;
    }
    std::map<int, Eigen::Index> qcol;  // pile DOF -> its column
    std::vector<Eigen::Index> free_col(static_cast<std::size_t>(3 * nf), -1);
    Eigen::Index nc = 0;
    for (std::int32_t i = 0; i < 3 * nf; ++i)
      if (!tied.count({i / 3, i % 3})) free_col[static_cast<std::size_t>(i)] = nc++;
    for (const auto& [key, t] : tied)
      for (const auto& [c, w] : t->terms) qcol.emplace(c, 0);
    for (auto& [c, col] : qcol) col = nc++;
    std::vector<Triplet> ts;
    for (std::int32_t i = 0; i < 3 * nf; ++i) {
      const auto it = tied.find({i / 3, i % 3});
      if (it == tied.end()) ts.emplace_back(i, free_col[static_cast<std::size_t>(i)], 1.0);
      else
        for (const auto& [c, w] : it->second->terms) ts.emplace_back(i, qcol.at(c), w);
    }
    Sparse T(3 * nf, nc);
    T.setFromTriplets(ts.begin(), ts.end());
    const Sparse Kt = Sparse(T.transpose() * K * T);
    const Eigen::MatrixXd Pr = T.transpose() * Pt;
    Eigen::SimplicialLDLT<Sparse> ldlt(Kt);
    if (ldlt.info() != Eigen::Success) throw io::ModelError("pile interface: the coarse patch problem of a pile with its section tie could not be factorized");
    return rows_of(Pr.transpose() * ldlt.solve(Pr));
  }
  Eigen::SimplicialLDLT<Sparse> ldlt(K);
  if (ldlt.info() != Eigen::Success) throw io::ModelError("pile interface: the coarse patch problem of a pile could not be factorized");
  return rows_of(Pt.transpose() * ldlt.solve(Pt));
}

}  // namespace femorax::compile
