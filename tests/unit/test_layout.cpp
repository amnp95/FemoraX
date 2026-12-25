// The order of a batch's arrays (exec/layout.hpp): in both forms every value has a place of its own inside the
// allocation, and a device block's threads find theirs side by side.

#include <gtest/gtest.h>

#include <set>
#include <vector>

#include "exec/layout.hpp"

namespace {

namespace k = femorax::exec::kernels;

template <bool Blocked>
void every_value_has_its_own_place(k::Index padded) {
  constexpr int NGP = 8, N = 5;
  const k::Index rows = k::batch_rows<Blocked>(padded);
  ASSERT_GE(rows, padded);
  std::vector<int> points(static_cast<std::size_t>(NGP * N) * static_cast<std::size_t>(rows), 0), values(static_cast<std::size_t>(N) * static_cast<std::size_t>(rows), 0);
  std::set<const int*> seen;
  for (k::Index e = 0; e < rows; ++e) {
    const auto pts = k::element_points<NGP, N, int, Blocked>(points.data(), e, rows);
    for (int gp = 0; gp < NGP; ++gp)
      for (int i = 0; i < N; ++i) {
        const int* at = &pts.point(gp)[i];
        ASSERT_GE(at, points.data());
        ASSERT_LT(at, points.data() + points.size());
        EXPECT_TRUE(seen.insert(at).second) << "element " << e << " point " << gp << " value " << i;
      }
    const auto v = k::element_values<N, int, Blocked>(values.data(), e, rows);
    for (int i = 0; i < N; ++i) {
      ++v[i];
      EXPECT_EQ(&v[i] - values.data(), (k::value_at<std::ptrdiff_t, Blocked>(N, i, e, rows)));
    }
  }
  EXPECT_EQ(seen.size(), points.size());
  for (const int n : values) EXPECT_EQ(n, 1);
}

TEST(Layout, EveryValueHasItsOwnPlace) {
  for (const k::Index padded : {1, 5, 31, 32, 33, 96, 101}) {
    SCOPED_TRACE(padded);
    every_value_has_its_own_place<false>(padded);
    every_value_has_its_own_place<true>(padded);
  }
}

TEST(Layout, ABlocksThreadsReadNeighbours) {
  for (k::Index e = 0; e + 1 < k::kBlock; ++e)
    EXPECT_EQ((k::value_at<k::Index, true>(24, 7, e + 1, 96)), (k::value_at<k::Index, true>(24, 7, e, 96)) + 1);
  EXPECT_EQ((k::value_at<k::Index, true>(24, 0, k::kBlock, 96)), 24 * k::kBlock);
}

}  // namespace
