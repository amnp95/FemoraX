#include "exec/relax_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "exec/runtime.hpp"
#include "solvers/vector_ops.hpp"

namespace femorax::exec {

namespace {

using Index = std::int32_t;
using Space = RelaxBlocks::Space;
using Vec = RelaxBlocks::Vec;
using IVec = Kokkos::View<std::int32_t*, Space>;
using Team = Kokkos::TeamPolicy<Space>::member_type;
constexpr int kRowsPerTeamLanes = 256;  // threads a team: rows x lanes

// For every block row: out(eq(row)) = sum over the row's columns j in [lo, hi) of entry(j) x in(eq(s0 + j)), with
// lo, hi, entry from row(k, i, nb, o). One thread a row (lanes 1) or a warp a row.
template <class Row>
void block_rows(int lanes, Index nrow, const Row& row) {
  if (lanes <= 1) {
    Kokkos::parallel_for(
        "relax_blocks_rows", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, nrow),
        KOKKOS_LAMBDA(const Index r) { row.store(r, row.serial(r)); });
    return;
  }
  int T = std::max(1, kRowsPerTeamLanes / lanes);
  // Host backends (the lane layout in tests) allow no more rows a team than threads.
  if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename Space::memory_space>::accessible)
    T = std::max(1, std::min(T, Space().concurrency()));
  Kokkos::parallel_for(
      "relax_blocks_rows_lanes", Kokkos::TeamPolicy<Space>((nrow + T - 1) / T, T, lanes),
      KOKKOS_LAMBDA(const Team& team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T), [&](const int t) {
          const Index r = team.league_rank() * T + t;
          if (r >= nrow) return;
          double s = 0.0;
          row.lanes(team, r, s);
          Kokkos::single(Kokkos::PerThread(team), [&]() { row.store(r, s); });
        });
      });
}

// out = L^-1 in on the block rows (the lower inverse factor's rows), or L^-T in (its columns).
template <bool Lower>
struct BlockRow {
  Vec in, out, linv;
  IVec st, eq, rb;
  Kokkos::View<std::int64_t*, Space> off;
  KOKKOS_INLINE_FUNCTION double entry(std::int64_t o, Index nb, Index i, Index j) const {
    return Lower ? linv(o + static_cast<std::int64_t>(i) * nb + j) : linv(o + static_cast<std::int64_t>(j) * nb + i);
  }
  KOKKOS_INLINE_FUNCTION double serial(Index row) const {
    const Index k = rb(row), s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
    const std::int64_t o = off(k);
    const Index lo = Lower ? 0 : i, hi = Lower ? i + 1 : nb;
    double s = 0.0;
    for (Index j = lo; j < hi; ++j) s += entry(o, nb, i, j) * in(eq(s0 + j));
    return s;
  }
  KOKKOS_INLINE_FUNCTION void lanes(const Team& team, Index row, double& s) const {
    const Index k = rb(row), s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
    const std::int64_t o = off(k);
    const Index lo = Lower ? 0 : i, hi = Lower ? i + 1 : nb;
    Kokkos::parallel_reduce(
        Kokkos::ThreadVectorRange(team, hi - lo),
        [&](const Index jj, double& a) { a += entry(o, nb, i, lo + jj) * in(eq(s0 + lo + jj)); }, s);
  }
  KOKKOS_INLINE_FUNCTION void store(Index row, double s) const { out(eq(row)) = s; }
};

template <class T>
Kokkos::View<T*, Space> upload(const char* label, const std::vector<T>& h) {
  Kokkos::View<T*, Space> d(label, h.size());
  Kokkos::deep_copy(d, Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h.data(), h.size()));
  return d;
}

// The inverse of the Cholesky factor of a symmetric matrix A (nb x nb, row major), lower triangular, row major in
// linv; false when A is not positive definite.
bool inverse_cholesky_factor(int nb, const std::vector<double>& A, double* linv) {
  const auto n = static_cast<std::size_t>(nb);
  std::vector<double> L(n * n, 0.0);
  auto at = [n](std::vector<double>& m, int i, int j) -> double& {
    return m[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)];
  };
  for (int j = 0; j < nb; ++j) {
    double dj = A[static_cast<std::size_t>(j) * n + static_cast<std::size_t>(j)];
    for (int k = 0; k < j; ++k) dj -= at(L, j, k) * at(L, j, k);
    if (!(dj > 0.0)) return false;
    at(L, j, j) = std::sqrt(dj);
    for (int i = j + 1; i < nb; ++i) {
      double v = A[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)];
      for (int k = 0; k < j; ++k) v -= at(L, i, k) * at(L, j, k);
      at(L, i, j) = v / at(L, j, j);
    }
  }
  std::fill(linv, linv + n * n, 0.0);
  for (int col = 0; col < nb; ++col)  // L x = e_col, forward
    for (int i = col; i < nb; ++i) {
      double r = i == col ? 1.0 : 0.0;
      for (int k = col; k < i; ++k) r -= at(L, i, k) * linv[static_cast<std::size_t>(k) * n + static_cast<std::size_t>(col)];
      linv[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(col)] = r / at(L, i, i);
    }
  return true;
}

}  // namespace

RelaxBlocks::Summary RelaxBlocks::build(const compile::Compiled& c, const Vec& d, const Apply& apply,
                                        const PieceHooks* hooks) {
  Summary sum;
  const auto& dn = c.dofs;
  const std::int32_t n = dn.num_equations;
  count_ = 0;
  hstart_.assign(1, 0);
  heq_.clear();
  d_ = d;

  // Groups: a union-find over the equations of every active row, numbered in order of first appearance.
  std::vector<std::int32_t> parent(static_cast<std::size_t>(n));
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](std::int32_t i) {
    while (parent[static_cast<std::size_t>(i)] != i)
      i = parent[static_cast<std::size_t>(i)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(i)])];
    return i;
  };
  const std::int32_t rows = dn.num_constrained();
  auto active = [&](std::int32_t k) { return c.slot_active.empty() || c.slot_active[static_cast<std::size_t>(k)]; };
  for (std::int32_t k = 0; k < rows; ++k) {
    if (!active(k)) continue;
    const auto b = dn.con_start[static_cast<std::size_t>(k)], e = dn.con_start[static_cast<std::size_t>(k) + 1];
    for (auto t = b + 1; t < e; ++t)
      parent[static_cast<std::size_t>(root(dn.con_eq[static_cast<std::size_t>(t)]))] =
          root(dn.con_eq[static_cast<std::size_t>(b)]);
  }
  std::vector<std::int32_t> group_of_root(static_cast<std::size_t>(n), -1);
  std::vector<std::vector<std::int32_t>> groups;
  for (std::int32_t k = 0; k < rows; ++k) {
    if (!active(k)) continue;
    for (auto t = dn.con_start[static_cast<std::size_t>(k)]; t < dn.con_start[static_cast<std::size_t>(k) + 1]; ++t) {
      const auto q = dn.con_eq[static_cast<std::size_t>(t)];
      auto& g = group_of_root[static_cast<std::size_t>(root(q))];
      if (g < 0) {
        g = static_cast<std::int32_t>(groups.size());
        groups.emplace_back();
      }
      groups[static_cast<std::size_t>(g)].push_back(q);
    }
  }
  // A developer switch: FEMORAX_RELAX_BLOCK_LIMIT, a smaller limit than kMaxBlock (0: no blocks).
  int limit = kMaxBlock;
  if (const char* e = std::getenv("FEMORAX_RELAX_BLOCK_LIMIT"); e && *e) limit = std::min(kMaxBlock, std::max(0, std::atoi(e)));
  std::vector<std::vector<std::int32_t>> blocks;
  for (auto& g : groups) {
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());
    if (g.size() < 2) continue;
    if (static_cast<int>(g.size()) > limit) {
      ++sum.too_large;
      continue;
    }
    if (hooks && !hooks->shared.empty() &&
        std::any_of(g.begin(), g.end(), [&](std::int32_t q) { return hooks->shared[static_cast<std::size_t>(q)] != 0; })) {
      ++sum.shared;
      continue;
    }
    blocks.push_back(std::move(g));
  }
  if (blocks.empty() && !hooks) return sum;
  std::vector<std::int32_t> block_of(static_cast<std::size_t>(n), -1);
  for (std::size_t b = 0; b < blocks.size(); ++b)
    for (const auto q : blocks[b]) block_of[static_cast<std::size_t>(q)] = static_cast<std::int32_t>(b);

  // Colours: groups that share an element (through its equations or its constrained DOFs' rows) differ, so a probe
  // with one column of every group of a colour reads each group's column alone.
  std::vector<std::vector<std::int32_t>> neighbours(blocks.size());
  std::vector<std::int32_t> touched;
  for (const auto& bt : c.batches) {
    for (std::int32_t e = 0; e < bt.count; ++e) {
      touched.clear();
      for (int k = 0; k < bt.ndof; ++k) {
        const auto q = bt.eq[static_cast<std::size_t>(k) * static_cast<std::size_t>(bt.padded) + static_cast<std::size_t>(e)];
        if (q < 0) continue;
        if (q < n) {
          if (block_of[static_cast<std::size_t>(q)] >= 0) touched.push_back(block_of[static_cast<std::size_t>(q)]);
          continue;
        }
        const auto s = static_cast<std::size_t>(q - n);
        for (auto t = dn.con_start[s]; t < dn.con_start[s + 1]; ++t) {
          const auto b = block_of[static_cast<std::size_t>(dn.con_eq[static_cast<std::size_t>(t)])];
          if (b >= 0) touched.push_back(b);
        }
      }
      std::sort(touched.begin(), touched.end());
      touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
      for (std::size_t i = 0; i < touched.size(); ++i)
        for (std::size_t j = 0; j < touched.size(); ++j)
          if (i != j) neighbours[static_cast<std::size_t>(touched[i])].push_back(touched[j]);
    }
  }
  std::vector<std::int32_t> colour(blocks.size(), -1);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    auto& nb = neighbours[b];
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    std::vector<char> used;
    for (const auto o : nb)
      if (colour[static_cast<std::size_t>(o)] >= 0) {
        const auto co = static_cast<std::size_t>(colour[static_cast<std::size_t>(o)]);
        if (used.size() <= co) used.resize(co + 1, 0);
        used[co] = 1;
      }
    std::int32_t cb = 0;
    while (static_cast<std::size_t>(cb) < used.size() && used[static_cast<std::size_t>(cb)]) ++cb;
    colour[b] = cb;
    sum.colours = std::max(sum.colours, cb + 1);
  }

  // Probes: per colour, column j of each of its groups at once; the products read back at the groups' equations.
  if (x_.extent(0) != static_cast<std::size_t>(n)) {
    x_ = Vec("relax_blocks_x", static_cast<std::size_t>(n));
    y_ = Vec("relax_blocks_y", static_cast<std::size_t>(n));
    f_ = Vec("relax_blocks_f", static_cast<std::size_t>(n));
    w_ = Vec("relax_blocks_w", static_cast<std::size_t>(n));
  }
  Kokkos::deep_copy(x_, 0.0);
  // Several processes: every process applies the operator (a collective call) as often as the busiest one, agreed
  // before the first application; the others' extra applications have zero probes.
  std::int64_t busiest = 0;
  if (hooks) {
    std::int64_t mine = 0;
    for (std::int32_t co = 0; co < sum.colours; ++co) {
      std::size_t widest = 0;
      for (std::size_t b = 0; b < blocks.size(); ++b)
        if (colour[b] == co) widest = std::max(widest, blocks[b].size());
      mine += static_cast<std::int64_t>(widest);
    }
    busiest = static_cast<std::int64_t>(hooks->max(static_cast<double>(mine)));
  }
  std::vector<std::vector<double>> A(blocks.size());
  for (std::size_t b = 0; b < blocks.size(); ++b) A[b].assign(blocks[b].size() * blocks[b].size(), 0.0);
  for (std::int32_t co = 0; co < sum.colours; ++co) {
    std::vector<std::int32_t> members, read;
    std::size_t widest = 0;
    for (std::size_t b = 0; b < blocks.size(); ++b)
      if (colour[b] == co) {
        members.push_back(static_cast<std::int32_t>(b));
        read.insert(read.end(), blocks[b].begin(), blocks[b].end());
        widest = std::max(widest, blocks[b].size());
      }
    const IVec dread = upload("relax_blocks_read", read);
    Vec dvals("relax_blocks_values", read.size());
    auto hvals = Kokkos::create_mirror_view(dvals);
    const auto x = x_, y = y_;
    for (std::size_t j = 0; j < widest; ++j) {
      std::vector<std::int32_t> col;
      for (const auto b : members)
        if (j < blocks[static_cast<std::size_t>(b)].size()) col.push_back(blocks[static_cast<std::size_t>(b)][j]);
      const IVec dcol = upload("relax_blocks_column", col);
      const auto ncol = static_cast<Index>(col.size());
      Kokkos::parallel_for(
          "relax_blocks_probe_set", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, ncol),
          KOKKOS_LAMBDA(const Index i) { x(dcol(i)) = 1.0; });
      apply(x, y);
      Kokkos::parallel_for(
          "relax_blocks_probe_read", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(read.size())),
          KOKKOS_LAMBDA(const Index i) { dvals(i) = y(dread(i)); });
      Kokkos::parallel_for(
          "relax_blocks_probe_clear", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, ncol),
          KOKKOS_LAMBDA(const Index i) { x(dcol(i)) = 0.0; });
      Kokkos::deep_copy(hvals, dvals);
      ++sum.probes;
      std::size_t at = 0;
      for (const auto b : members) {
        const auto& g = blocks[static_cast<std::size_t>(b)];
        const auto m = g.size();
        if (j < m)
          for (std::size_t i = 0; i < m; ++i) A[static_cast<std::size_t>(b)][i * m + j] = hvals(at + i);
        at += m;
      }
    }
  }

  for (std::int64_t k = sum.probes; k < busiest; ++k) apply(x_, y_);  // several processes: the busiest one's count

  // Each block's symmetric part factorized; a block that is not positive definite keeps the diagonal.
  std::vector<std::int32_t> start{0}, eqs, row_block;
  std::vector<std::int64_t> offset{0};
  std::vector<double> linv;
  std::vector<std::int8_t> in_block(static_cast<std::size_t>(n), 0);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const auto& g = blocks[b];
    const auto m = g.size();
    auto& a = A[b];
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = i + 1; j < m; ++j) a[i * m + j] = a[j * m + i] = 0.5 * (a[i * m + j] + a[j * m + i]);
    const auto o = linv.size();
    linv.resize(o + m * m);
    if (!inverse_cholesky_factor(static_cast<int>(m), a, linv.data() + o)) {
      linv.resize(o);
      ++sum.not_positive;
      continue;
    }
    for (const auto q : g) {
      eqs.push_back(q);
      row_block.push_back(count_);
      in_block[static_cast<std::size_t>(q)] = 1;
    }
    start.push_back(static_cast<std::int32_t>(eqs.size()));
    offset.push_back(static_cast<std::int64_t>(linv.size()));
    ++count_;
    sum.largest = std::max(sum.largest, static_cast<int>(m));
  }
  sum.blocks = count_;
  sum.bytes = static_cast<double>(linv.size()) * sizeof(double);
  lanes_ = simd_width() > 1 && static_cast<double>(eqs.size()) >= 32.0 * static_cast<double>(std::max(count_, 1))
               ? simd_width()
               : 1;
  hstart_ = start;
  heq_ = eqs;
  in_block_ = upload("relax_blocks_in_block", in_block);  // also without a block: the diagonal update reads it
  if (count_ == 0) return sum;
  start_ = upload("relax_blocks_start", start);
  eq_ = upload("relax_blocks_eq", eqs);
  row_block_ = upload("relax_blocks_row_block", row_block);
  offset_ = upload("relax_blocks_offset", offset);
  linv_ = upload("relax_blocks_linv", linv);
  return sum;
}

void RelaxBlocks::lower(const Vec& in, const Vec& out) const {
  const auto d = d_;
  const auto inb = in_block_;
  Kokkos::parallel_for(
      "relax_blocks_lower_diagonal", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(in.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        if (!inb(q)) out(q) = in(q) / Kokkos::sqrt(d(q));
      });
  if (count_ > 0) block_rows(lanes_, static_cast<Index>(eq_.extent(0)), BlockRow<true>{in, out, linv_, start_, eq_, row_block_, offset_});
}

void RelaxBlocks::upper(const Vec& in, const Vec& out) const {
  const auto d = d_;
  const auto inb = in_block_;
  Kokkos::parallel_for(
      "relax_blocks_upper_diagonal", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(in.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        if (!inb(q)) out(q) = in(q) / Kokkos::sqrt(d(q));
      });
  if (count_ > 0) block_rows(lanes_, static_cast<Index>(eq_.extent(0)), BlockRow<false>{in, out, linv_, start_, eq_, row_block_, offset_});
}

void RelaxBlocks::update(const Vec& r, const Vec& v, const Vec& u, double scale, double alpha) const {
  const auto f = f_, w = w_;
  lower(r, f);
  Kokkos::parallel_for(
      "relax_blocks_velocity", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(v.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        const double fq = f(q), vq = v(q);
        const double sgn = vq > 0.0 ? 1.0 : vq < 0.0 ? -1.0 : 0.0;
        v(q) = vq + (fq - alpha * (fq < 0.0 ? -fq : fq) * sgn) / scale;
      });
  upper(v, w);
  Kokkos::parallel_for(
      "relax_blocks_displacement", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(u.extent(0))),
      KOKKOS_LAMBDA(const Index q) { u(q) += w(q); });
}

double RelaxBlocks::estimate(const Apply& apply, int lanes, const solvers::Pieces* pieces) {
  const auto n = static_cast<std::int64_t>(x_.extent(0));
  solvers::VectorOps ops(n, lanes, pieces);
  const auto x = x_, y = y_, z = f_;
  if (pieces) {
    const auto g = pieces->global;
    Kokkos::parallel_for(
        "relax_blocks_estimate_start", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(n)),
        KOKKOS_LAMBDA(const Index q) { x(q) = 1.0 + 0.5 * Kokkos::sin(0.618 * static_cast<double>(g(q))); });
  } else {
    Kokkos::parallel_for(
        "relax_blocks_estimate_start", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(n)),
        KOKKOS_LAMBDA(const Index q) { x(q) = 1.0 + 0.5 * Kokkos::sin(0.618 * static_cast<double>(q)); });
  }
  double lambda = 0.0;
  for (int k = 0; k < 50; ++k) {
    const double nx = ops.norm2(x);
    if (!(nx > 0.0)) break;
    solvers::VectorOps::axpy(1.0 / nx - 1.0, x, x);  // x /= |x|
    upper(x, y);
    apply(y, z);
    lower(z, x);
    lambda = ops.norm2(x);
  }
  Kokkos::deep_copy(x_, 0.0);  // the probes' vector starts at zero
  return 1.25 * lambda;
}

}  // namespace femorax::exec
