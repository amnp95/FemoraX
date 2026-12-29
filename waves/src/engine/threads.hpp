// Work on the host in plain threads (the NVIDIA compiler knows no OpenMP).
#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace fwaves {

// f(0), ..., f(n - 1) in any order, by at most `most` threads. f must not throw.
template <class F>
void in_threads(int n, int most, const F& f) {
  std::atomic<int> next{0};
  auto work = [&] {
    for (int i; (i = next++) < n;) f(i);
  };
  std::vector<std::thread> t(std::max(1, std::min({n, most, int(std::max(1u, std::thread::hardware_concurrency()))})) - 1);
  for (auto& x : t) x = std::thread(work);
  work();
  for (auto& x : t) x.join();
}

}  // namespace fwaves
