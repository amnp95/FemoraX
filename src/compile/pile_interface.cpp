#include "compile/pile_interface.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

#include "compile/linear_constraints.hpp"
#include "io/h5.hpp"

namespace femorax::compile {

namespace {

double norm(const Point3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// Gauss-Legendre points and weights on [0, 1].
void gauss01(int n, double x[5], double w[5]) {
  static constexpr double gx[5][5] = {{0.0, 0, 0, 0, 0},
                                      {-0.5773502691896257, 0.5773502691896257, 0, 0, 0},
                                      {-0.7745966692414834, 0.0, 0.7745966692414834, 0, 0},
                                      {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526, 0},
                                      {-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831,
                                       0.9061798459386640}};
  static constexpr double gw[5][5] = {{2.0, 0, 0, 0, 0},
                                      {1.0, 1.0, 0, 0, 0},
                                      {0.5555555555555556, 0.8888888888888888, 0.5555555555555556, 0, 0},
                                      {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538, 0},
                                      {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
                                       0.2369268850561891}};
  for (int i = 0; i < n; ++i) {
    x[i] = 0.5 * (gx[n - 1][i] + 1.0);
    w[i] = 0.5 * gw[n - 1][i];
  }
}

}  // namespace

void pile_frame(const Point3& a, const Point3& b, double e[3][3]) {
  const Point3 d{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  const double len = norm(d);
  if (!(len > 0.0)) throw io::ModelError("pile interface: a pile segment of zero length");
  for (int k = 0; k < 3; ++k) e[0][k] = d[static_cast<std::size_t>(k)] / len;
  int least = 0;
  for (int k = 1; k < 3; ++k)
    if (std::abs(e[0][k]) < std::abs(e[0][least])) least = k;
  double dot = e[0][least], n2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    e[1][k] = (k == least ? 1.0 : 0.0) - dot * e[0][k];
    n2 += e[1][k] * e[1][k];
  }
  n2 = std::sqrt(n2);
  for (int k = 0; k < 3; ++k) e[1][k] /= n2;
  e[2][0] = e[0][1] * e[1][2] - e[0][2] * e[1][1];
  e[2][1] = e[0][2] * e[1][0] - e[0][0] * e[1][2];
  e[2][2] = e[0][0] * e[1][1] - e[0][1] * e[1][0];
}

bool pile_is_straight(const std::vector<Point3>& nodes, double tol) {
  if (nodes.size() < 2) return false;
  double e[3][3];
  pile_frame(nodes.front(), nodes.back(), e);
  for (const auto& p : nodes) {
    const Point3 d{p[0] - nodes[0][0], p[1] - nodes[0][1], p[2] - nodes[0][2]};
    const double along = d[0] * e[0][0] + d[1] * e[0][1] + d[2] * e[0][2];
    const Point3 off{d[0] - along * e[0][0], d[1] - along * e[0][1], d[2] - along * e[0][2]};
    if (norm(off) > tol) return false;
  }
  return true;
}

std::vector<PileSurfacePoint> pile_surface_points(const std::vector<Point3>& nodes, double radius, int n_around,
                                                  int n_along) {
  if (nodes.size() < 2) throw io::ModelError("pile interface: a pile needs at least two nodes");
  if (!(radius > 0.0)) throw io::ModelError("pile interface: the pile radius must be positive");
  if (n_around < 3 || n_along < 1 || n_along > 5)
    throw io::ModelError("pile interface: the surface points need at least 3 sectors around and 1 to 5 points along");
  double gx[5], gw[5];
  gauss01(n_along, gx, gw);
  double e[3][3];
  pile_frame(nodes.front(), nodes.back(), e);  // one frame for the whole (straight) pile
  std::vector<PileSurfacePoint> out;
  out.reserve((nodes.size() - 1) * static_cast<std::size_t>(n_around * n_along));
  const double dtheta = 2.0 * std::numbers::pi / n_around;
  for (std::size_t seg = 0; seg + 1 < nodes.size(); ++seg) {
    const Point3& a = nodes[seg];
    const Point3& b = nodes[seg + 1];
    const double len = norm({b[0] - a[0], b[1] - a[1], b[2] - a[2]});
    if (!(len > 0.0)) throw io::ModelError("pile interface: a pile segment of zero length");
    for (int g = 0; g < n_along; ++g)
      for (int t = 0; t < n_around; ++t) {
        PileSurfacePoint p;
        p.segment = static_cast<std::int32_t>(seg);
        p.s = gx[g];
        p.theta = (t + 0.5) * dtheta;
        const double c = radius * std::cos(p.theta), s = radius * std::sin(p.theta);
        for (std::size_t k = 0; k < 3; ++k) {
          p.r[k] = c * e[1][k] + s * e[2][k];
          p.x[k] = a[k] + p.s * (b[k] - a[k]) + p.r[k];
        }
        p.weight = radius * dtheta * len * gw[g];
        out.push_back(p);
      }
  }
  return out;
}

BrickSearch::BrickSearch(std::vector<Brick8> bricks) : bricks_(std::move(bricks)) {
  const std::size_t nb = bricks_.size();
  lo_.resize(nb);
  hi_.resize(nb);
  if (nb == 0) {
    start_.assign(2, 0);
    return;
  }
  Point3 glo = bricks_[0][0], ghi = bricks_[0][0];
  double sum = 0.0;
  for (std::size_t b = 0; b < nb; ++b) {
    lo_[b] = hi_[b] = bricks_[b][0];
    for (const auto& x : bricks_[b])
      for (std::size_t k = 0; k < 3; ++k) {
        lo_[b][k] = std::min(lo_[b][k], x[k]);
        hi_[b][k] = std::max(hi_[b][k], x[k]);
      }
    for (std::size_t k = 0; k < 3; ++k) {
      glo[k] = std::min(glo[k], lo_[b][k]);
      ghi[k] = std::max(ghi[k], hi_[b][k]);
      sum += hi_[b][k] - lo_[b][k];
    }
  }
  origin_ = glo;
  cell_ = std::max(sum / (3.0 * static_cast<double>(nb)), 1e-300);  // the mean box size
  for (std::size_t k = 0; k < 3; ++k) n_[k] = std::max(1, static_cast<int>(std::ceil((ghi[k] - glo[k]) / cell_)));
  const auto range = [this](double lo, double hi, std::size_t k, int& i0, int& i1) {
    i0 = std::clamp(static_cast<int>(std::floor((lo - origin_[k]) / cell_)), 0, n_[k] - 1);
    i1 = std::clamp(static_cast<int>(std::floor((hi - origin_[k]) / cell_)), 0, n_[k] - 1);
  };
  const std::size_t nbins = static_cast<std::size_t>(n_[0]) * static_cast<std::size_t>(n_[1]) * static_cast<std::size_t>(n_[2]);
  start_.assign(nbins + 1, 0);
  for (int pass = 0; pass < 2; ++pass) {  // count, then fill (bricks in ascending order within a bin)
    std::vector<std::int64_t> at(start_.begin(), start_.end() - 1);
    for (std::size_t b = 0; b < nb; ++b) {
      int i0[3], i1[3];
      for (std::size_t k = 0; k < 3; ++k) range(lo_[b][k], hi_[b][k], k, i0[k], i1[k]);
      for (int i = i0[0]; i <= i1[0]; ++i)
        for (int j = i0[1]; j <= i1[1]; ++j)
          for (int k = i0[2]; k <= i1[2]; ++k) {
            const auto bin = static_cast<std::size_t>(bin_of(i, j, k));
            if (pass == 0) ++start_[bin + 1];
            else members_[static_cast<std::size_t>(at[bin]++)] = static_cast<std::int32_t>(b);
          }
    }
    if (pass == 0) {
      for (std::size_t i = 0; i < nbins; ++i) start_[i + 1] += start_[i];
      members_.resize(static_cast<std::size_t>(start_[nbins]));
    }
  }
}

std::int32_t BrickSearch::locate(const Point3& x, Point3& xi, std::array<double, 8>& N) const {
  if (bricks_.empty()) return -1;
  int ijk[3];
  for (std::size_t k = 0; k < 3; ++k) {
    const double f = (x[k] - origin_[k]) / cell_;
    if (f < -1e-9 || f > n_[k] + 1e-9) return -1;
    ijk[k] = std::clamp(static_cast<int>(std::floor(f)), 0, n_[k] - 1);
  }
  const auto bin = static_cast<std::size_t>(bin_of(ijk[0], ijk[1], ijk[2]));
  for (std::int64_t m = start_[bin]; m < start_[bin + 1]; ++m) {
    const auto b = static_cast<std::size_t>(members_[static_cast<std::size_t>(m)]);
    bool in_box = true;
    for (std::size_t k = 0; k < 3; ++k) {
      const double pad = 1e-9 * (hi_[b][k] - lo_[b][k] + cell_);
      in_box = in_box && x[k] >= lo_[b][k] - pad && x[k] <= hi_[b][k] + pad;
    }
    if (!in_box) continue;
    double xe[8][3];
    for (int a = 0; a < 8; ++a)
      for (int k = 0; k < 3; ++k) xe[a][k] = bricks_[b][static_cast<std::size_t>(a)][static_cast<std::size_t>(k)];
    if (!hex8_natural_coordinates(xe, x, xi)) continue;
    double Nn[8], dN[8][3];
    hex8_shape(xi, Nn, dN);
    for (std::size_t a = 0; a < 8; ++a) N[a] = Nn[a];
    return static_cast<std::int32_t>(b);
  }
  return -1;
}

void locate_surface_points(const BrickSearch& search, std::vector<PileSurfacePoint>& points) {
  for (auto& p : points) p.brick = search.locate(p.x, p.xi, p.N);
}

std::vector<char> pile_embedded_segments(std::size_t pile_node_count, const std::vector<PileSurfacePoint>& points) {
  const std::size_t nseg = pile_node_count > 0 ? pile_node_count - 1 : 0;
  std::vector<int> count(nseg, 0), found(nseg, 0);
  for (const auto& p : points) {
    const auto sg = static_cast<std::size_t>(p.segment);
    if (sg >= nseg) throw io::ModelError("pile interface: a surface point names a segment the pile does not have");
    ++count[sg];
    if (p.brick >= 0) ++found[sg];
  }
  std::vector<char> embedded(nseg, 0);
  for (std::size_t sg = 0; sg < nseg; ++sg) embedded[sg] = count[sg] > 0 && found[sg] == count[sg];
  return embedded;
}

namespace {

// pile_shadows for either id type: the ids only key the merge of a node's terms (sorted by id).
template <class Id>
std::vector<PileShadow> pile_shadows_of(const std::vector<Point3>& nodes, double radius,
                                        const std::vector<PileSurfacePoint>& points,
                                        const std::vector<std::array<Id, 8>>& brick_nodes,
                                        std::vector<std::int32_t>* left_out, bool dual) {
  const std::size_t nn = nodes.size(), nseg = nn - 1;
  double e[3][3];
  pile_frame(nodes.front(), nodes.back(), e);
  // A segment is embedded when all its points are in a brick.
  std::vector<int> count(nseg, 0), found(nseg, 0);
  for (const auto& p : points) {
    const auto sg = static_cast<std::size_t>(p.segment);
    if (sg >= nseg) throw io::ModelError("pile interface: a surface point names a segment the pile does not have");
    ++count[sg];
    if (p.brick >= 0) {
      if (static_cast<std::size_t>(p.brick) >= brick_nodes.size())
        throw io::ModelError("pile interface: a surface point names a brick that is not in the list");
      ++found[sg];
    }
  }
  std::vector<char> embedded(nseg, 0);
  for (std::size_t sg = 0; sg < nseg; ++sg) {
    embedded[sg] = count[sg] > 0 && found[sg] == count[sg];
    if (!embedded[sg] && left_out) left_out->push_back(static_cast<std::int32_t>(sg));
  }
  // Accumulate, per node: D, and the sums of w psi N (translations) and w psi (r x .) N (rotations),
  // keyed by brick node.
  struct Acc {
    double D = 0.0;
    std::vector<std::pair<Id, std::array<double, 4>>> terms;  // brick node -> (w psi N, then its r_x, r_y, r_z multiples)
  };
  std::vector<Acc> acc(nn);
  for (const auto& p : points) {
    const auto sg = static_cast<std::size_t>(p.segment);
    if (!embedded[sg]) continue;
    const double N1 = 1.0 - p.s, N2 = p.s;
    const double phi[2] = {N1, N2}, psi[2] = {dual ? 2.0 * N1 - N2 : N1, dual ? 2.0 * N2 - N1 : N2};
    for (std::size_t end = 0; end < 2; ++end) {
      Acc& a = acc[sg + end];
      a.D += p.weight * phi[end];
      const double f = p.weight * psi[end];
      for (std::size_t c = 0; c < 8; ++c)
        a.terms.push_back({brick_nodes[static_cast<std::size_t>(p.brick)][c], {f * p.N[c], f * p.N[c] * p.r[0], f * p.N[c] * p.r[1], f * p.N[c] * p.r[2]}});
    }
  }
  // omega = Jinv m, Jinv = (2 / R^2) (I - e e^T / 2), m = sum w psi (r x u) / D.
  double Jinv[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Jinv[i][j] = 2.0 / (radius * radius) * ((i == j ? 1.0 : 0.0) - 0.5 * e[0][i] * e[0][j]);
  std::vector<PileShadow> out;
  for (std::size_t n = 0; n < nn; ++n) {
    Acc& a = acc[n];
    if (!(a.D > 0.0)) continue;
    std::sort(a.terms.begin(), a.terms.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    PileShadow sh;
    sh.node = static_cast<std::int32_t>(n);
    for (std::size_t i = 0; i < a.terms.size();) {
      std::array<double, 4> sum{};
      std::size_t j = i;
      for (; j < a.terms.size() && a.terms[j].first == a.terms[i].first; ++j)
        for (std::size_t k = 0; k < 4; ++k) sum[k] += a.terms[j].second[k];  // merged in a fixed (sorted) order
      const std::int64_t node = a.terms[i].first;
      for (std::int8_t d = 0; d < 3; ++d) sh.rows[static_cast<std::size_t>(d)].push_back({node, d, sum[0] / a.D});
      // (r x u)_i = eps_ijk r_j u_k: the multiple of u_k in component i is eps_ijk r_j; then Jinv.
      const double rx[3] = {sum[1] / a.D, sum[2] / a.D, sum[3] / a.D};
      const double cross[3][3] = {{0.0, -rx[2], rx[1]}, {rx[2], 0.0, -rx[0]}, {-rx[1], rx[0], 0.0}};  // cross[i][k]
      for (std::size_t i2 = 0; i2 < 3; ++i2)
        for (std::int8_t k = 0; k < 3; ++k) {
          const double wgt = Jinv[i2][0] * cross[0][k] + Jinv[i2][1] * cross[1][k] + Jinv[i2][2] * cross[2][k];
          if (wgt != 0.0) sh.rows[3 + i2].push_back({node, k, wgt});
        }
      i = j;
    }
    out.push_back(std::move(sh));
  }
  return out;
}

}  // namespace

std::vector<PileShadow> pile_shadows(const std::vector<Point3>& nodes, double radius,
                                     const std::vector<PileSurfacePoint>& points,
                                     const std::vector<std::array<std::int32_t, 8>>& brick_nodes,
                                     std::vector<std::int32_t>* left_out, bool dual) {
  return pile_shadows_of(nodes, radius, points, brick_nodes, left_out, dual);
}

std::vector<PileShadow> pile_shadows(const std::vector<Point3>& nodes, double radius,
                                     const std::vector<PileSurfacePoint>& points,
                                     const std::vector<std::array<std::int64_t, 8>>& brick_nodes,
                                     std::vector<std::int32_t>* left_out, bool dual) {
  return pile_shadows_of(nodes, radius, points, brick_nodes, left_out, dual);
}

}  // namespace femorax::compile
