#include "compile/shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <unordered_map>

namespace femorax::compile {

namespace {

// Numbers for the values of one axis: two values within `tol` of the same first value share its number.
class Values {
 public:
  explicit Values(double tol) : tol_(tol) {}
  std::int32_t number(double v) {
    const auto bin = static_cast<std::int64_t>(std::floor(v / tol_));  // bins of width tol: one first value each
    for (const std::int64_t b : {bin, bin - 1, bin + 1})
      if (const auto it = first_.find(b); it != first_.end() && std::abs(it->second.value - v) <= tol_) return it->second.number;
    const auto n = static_cast<std::int32_t>(first_.size());
    first_.emplace(bin, Entry{v, n});
    return n;
  }

 private:
  struct Entry {
    double value;
    std::int32_t number;
  };
  double tol_;
  std::unordered_map<std::int64_t, Entry> first_;
};

struct Hash {
  std::size_t operator()(const std::vector<std::int32_t>& k) const {
    std::uint64_t h = 1469598103934665603ull;
    for (const std::int32_t v : k) h = (h ^ static_cast<std::uint32_t>(v)) * 1099511628211ull;
    return static_cast<std::size_t>(h ^ (h >> 32));
  }
};

}  // namespace

Shapes distinct_shapes(int nnode, std::int32_t count, std::int32_t padded, const std::vector<std::int32_t>& node,
                       const std::vector<double>& coords, std::int32_t num_nodes, const std::vector<std::int32_t>& kind) {
  constexpr int NDM = 3;
  constexpr std::int32_t kSample = 1 << 16;  // a mesh without repeated shapes is given up after so many elements
  constexpr int kRecent = 4;                 // the shapes compared before the tables are asked
  Shapes s;
  if (count < 2 * kShapeShare) return s;
  double tol[NDM];
  for (int d = 0; d < NDM; ++d) {
    double largest = 0.0;
    for (std::int32_t n = 0; n < num_nodes; ++n)
      largest = std::max(largest, std::abs(coords[static_cast<std::size_t>(d) * static_cast<std::size_t>(num_nodes) + static_cast<std::size_t>(n)]));
    tol[d] = std::max(kShapeUlps * std::numeric_limits<double>::epsilon() * largest, std::numeric_limits<double>::min());
  }
  const std::size_t m = static_cast<std::size_t>(nnode - 1) * NDM;
  std::vector<double> own(m), stored;  // stored: [shapes * m], the offsets of each shape's first element
  std::vector<std::int32_t> key(m + 1);
  Values values[NDM] = {Values(tol[0]), Values(tol[1]), Values(tol[2])};
  std::unordered_map<std::vector<std::int32_t>, std::int32_t, Hash> shape_of;
  std::int32_t recent[kRecent];
  std::fill(recent, recent + kRecent, -1);
  s.of.resize(static_cast<std::size_t>(count));
  auto kind_of = [&](std::int32_t e) { return kind.empty() ? 0 : kind[static_cast<std::size_t>(e)]; };
  for (std::int32_t e = 0; e < count; ++e) {
    auto at = [&](int a, int d) {
      const auto n = static_cast<std::size_t>(node[static_cast<std::size_t>(a) * static_cast<std::size_t>(padded) + static_cast<std::size_t>(e)]);
      return coords[static_cast<std::size_t>(d) * static_cast<std::size_t>(num_nodes) + n];
    };
    for (int a = 1; a < nnode; ++a)
      for (int d = 0; d < NDM; ++d) own[static_cast<std::size_t>(a - 1) * NDM + static_cast<std::size_t>(d)] = at(a, d) - at(0, d);
    std::int32_t found = -1;
    for (int r = 0; r < kRecent && found < 0; ++r) {
      if (recent[r] < 0 || kind_of(s.element[static_cast<std::size_t>(recent[r])]) != kind_of(e)) continue;
      const double* first = stored.data() + static_cast<std::size_t>(recent[r]) * m;
      bool same = true;
      for (std::size_t i = 0; i < m && same; ++i) same = std::abs(first[i] - own[i]) <= tol[i % NDM];
      if (same) found = recent[r];
    }
    if (found < 0) {
      for (std::size_t i = 0; i < m; ++i) key[i] = values[i % NDM].number(own[i]);
      key[m] = kind_of(e);
      const auto [it, fresh] = shape_of.emplace(key, static_cast<std::int32_t>(s.element.size()));
      found = it->second;
      if (fresh) {
        s.element.push_back(e);
        stored.insert(stored.end(), own.begin(), own.end());
        const auto shapes = static_cast<std::int64_t>(s.element.size());
        if (shapes * kShapeShare > count || (e + 1 >= kSample && shapes * 4 > 3 * static_cast<std::int64_t>(e + 1))) return {};
      }
    }
    s.of[static_cast<std::size_t>(e)] = found;
    if (recent[0] != found) {
      int r = 1;
      while (r < kRecent - 1 && recent[r] != found) ++r;
      for (; r > 0; --r) recent[r] = recent[r - 1];
      recent[0] = found;
    }
  }
  return s;
}

}  // namespace femorax::compile
