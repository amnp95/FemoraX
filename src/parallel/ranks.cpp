#include "parallel/ranks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace femorax::parallel {

std::int64_t distinct_ranks(const Comm& comm, const std::vector<std::int64_t>& values, std::vector<std::int64_t>& rank,
                            std::vector<char>& first) {
  const int P = comm.size(), R = comm.rank();
  // This process's distinct values, sorted.
  std::vector<std::int64_t> mine = values;
  std::sort(mine.begin(), mine.end());
  mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
  // The range of every value (as doubles: the bucket of a value need only be monotone and the same everywhere).
  std::vector<double> lo{mine.empty() ? std::numeric_limits<double>::infinity() : static_cast<double>(mine.front())};
  std::vector<double> hi{mine.empty() ? -std::numeric_limits<double>::infinity() : static_cast<double>(mine.back())};
  comm.min(lo);
  comm.max(hi);
  const double width = (hi[0] - lo[0] + 1.0) / P;
  const auto bucket = [&](std::int64_t v) {
    const double b = std::floor((static_cast<double>(v) - lo[0]) / width);
    return static_cast<int>(std::clamp(b, 0.0, static_cast<double>(P - 1)));
  };
  std::vector<std::vector<std::int64_t>> send(static_cast<std::size_t>(P)), got;
  for (const auto v : mine) send[static_cast<std::size_t>(bucket(v))].push_back(v);  // ascending within each bucket
  comm.all_to_all(send, got);
  // This bucket's values with their senders, sorted; each distinct value's rank within the bucket and lowest sender.
  std::vector<std::pair<std::int64_t, int>> here;
  for (int r = 0; r < P; ++r)
    for (const auto v : got[static_cast<std::size_t>(r)]) here.emplace_back(v, r);
  std::sort(here.begin(), here.end());
  std::int64_t distinct = 0;
  for (std::size_t i = 0; i < here.size(); ++i)
    if (i == 0 || here[i].first != here[i - 1].first) ++distinct;
  const auto counts = comm.gather_all(static_cast<double>(distinct));
  std::int64_t offset = 0, total = 0;
  for (int r = 0; r < P; ++r) {
    if (r < R) offset += static_cast<std::int64_t>(counts[static_cast<std::size_t>(r)]);
    total += static_cast<std::int64_t>(counts[static_cast<std::size_t>(r)]);
  }
  // Replies in each sender's order: rank * 2 + (whether the sender is the lowest holder).
  std::vector<std::vector<std::int64_t>> reply(static_cast<std::size_t>(P)), back;
  for (int r = 0; r < P; ++r) reply[static_cast<std::size_t>(r)].reserve(got[static_cast<std::size_t>(r)].size());
  std::int64_t k = -1;
  int lowest = -1;
  for (std::size_t i = 0; i < here.size(); ++i) {
    if (i == 0 || here[i].first != here[i - 1].first) ++k, lowest = here[i].second;
    // Each sender's values are ascending, so the replies come out in its order.
    reply[static_cast<std::size_t>(here[i].second)].push_back(2 * (offset + k) + (here[i].second == lowest ? 1 : 0));
  }
  comm.all_to_all(reply, back);
  // This process's distinct values, in the order they were sent (bucket by bucket, ascending), then its values.
  std::vector<std::int64_t> mine_rank(mine.size());
  std::vector<char> mine_first(mine.size());
  {
    std::vector<std::size_t> at(static_cast<std::size_t>(P), 0);
    for (std::size_t i = 0; i < mine.size(); ++i) {
      const int b = bucket(mine[i]);
      const std::int64_t x = back[static_cast<std::size_t>(b)][at[static_cast<std::size_t>(b)]++];
      mine_rank[i] = x / 2;
      mine_first[i] = static_cast<char>(x % 2);
    }
  }
  rank.resize(values.size());
  first.resize(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto j = static_cast<std::size_t>(std::lower_bound(mine.begin(), mine.end(), values[i]) - mine.begin());
    rank[i] = mine_rank[j];
    first[i] = mine_first[j];
  }
  return total;
}

}  // namespace femorax::parallel
