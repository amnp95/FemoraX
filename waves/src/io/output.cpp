#include "io/output.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>

#include "engine/threads.hpp"
#include "io/h5.hpp"

namespace fwaves {
namespace {

int samples_of(const Job& job) { return int(std::floor(job.duration / job.dt + 1e-6)) + 1; }

// Names of the groups: a block's file is an H5DRM file.
struct Names {
  bool block;
  std::string at, meta, qa = "/DRM_QA_Data";
  explicit Names(const Job& job) : block(!job.internal.empty()), at(block ? "/DRM_Data" : "/Stations"), meta(block ? "/DRM_Metadata" : "/Metadata") {}
};
constexpr const char* kField[3] = {"/displacement", "/velocity", "/acceleration"};

struct Out {
  int fd = -1;
  int points = 0;  // of the block or the stations; the check station follows
  haddr_t place[3] = {}, check[3] = {};  // where the motions begin in the file
  ~Out() {
    if (fd >= 0) close(fd);
  }
  void write(const char* x, size_t bytes, off_t to) const {
    constexpr size_t kPiece = size_t(1) << 25;
    const int pieces = int((bytes + kPiece - 1) / kPiece);
    std::atomic<bool> failed{false};
    in_threads(pieces, 16, [&](int i) {
      size_t done = i * kPiece;
      const size_t end = std::min(bytes, done + kPiece);
      while (done < end && !failed) {
        const ssize_t n = pwrite(fd, x + done, end - done, to + off_t(done));
        if (n <= 0 && errno != EINTR) failed = true;
        if (n > 0) done += size_t(n);
      }
    });
    if (failed) throw std::runtime_error("writing the motions failed (is the disk full?)");
  }
};

}  // namespace

void create_output(const Job& job, const Plan& plan, const std::string& path) {
  const h5::Id file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, path);
  const int nt = samples_of(job), nr = job.receivers() - job.check_station;
  const auto [block, at, meta, qa] = Names(job);

  // The places along the axes of the results.
  std::vector<double> x(job.receiver.size());
  for (size_t i = 0; i < x.size() / 3; ++i)
    for (int a = 0; a < 3; ++a) {
      double v = 0;
      for (int b = 0; b < 3; ++b) v += job.axes[3 * a + b] * (job.receiver[3 * i + b] - job.origin[b]);
      x[3 * i + a] = std::fabs(v) < 1e-9 ? 0.0 : v;
    }
  h5::write(file, at + "/xyz", x.data(), {hsize_t(nr), 3});
  std::vector<int> where(nr);
  for (int i = 0; i < nr; ++i) where[i] = 3 * i;
  h5::write(file, at + "/data_location", where.data(), {hsize_t(nr)});
  if (block) h5::write(file, at + "/internal", job.internal.data(), {hsize_t(nr)});
  if (job.check_station) h5::write(file, qa + "/xyz", &x[3 * size_t(nr)], {1, 3});

  auto number = [&](const std::string& name, double v) { h5::write(file, meta + "/" + name, &v, {}); };
  // A block's file starts at 0, so that the local model does too; stations keep the time since the rupture began.
  const double start = block ? 0.0 : plan.origin;
  number("dt", job.dt), number("tstart", start), number("tend", start + (nt - 1) * job.dt), number("start_after_rupture", plan.origin);
  h5::write(file, meta + "/axes", job.axes, {3, 3});
  h5::write(file, meta + "/origin", job.origin, {3});
  if (block) {
    const double zero[3] = {0, 0, 0};
    h5::write(file, meta + "/h", job.spacing, {3});
    h5::write(file, meta + "/drmbox_x0", zero, {3});
    for (int a = 0; a < 3; ++a) {
      double lo = 1e300, hi = -1e300;
      for (int i = 0; i < nr; ++i) lo = std::min(lo, x[3 * size_t(i) + a]), hi = std::max(hi, x[3 * size_t(i) + a]);
      number(std::string("drmbox_") + "xyz"[a] + "min", lo), number(std::string("drmbox_") + "xyz"[a] + "max", hi);
    }
  }
  const h5::Id empty(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, path);
  H5Pset_alloc_time(empty, H5D_ALLOC_TIME_EARLY), H5Pset_fill_time(empty, H5D_FILL_TIME_NEVER);
  for (int f = 0; f < 3; ++f) {
    if (f == 1 && !job.velocity) continue;
    for (int check = 0; check <= int(job.check_station); ++check) {
      const std::string name = (check ? qa : at) + kField[f];
      const hsize_t n[2] = {3 * hsize_t(check ? 1 : nr), hsize_t(nt)};
      const h5::Id s(H5Screate_simple(2, n, nullptr), H5Sclose, name), d(H5Dcreate2(file, name.c_str(), H5T_NATIVE_FLOAT, s, H5P_DEFAULT, empty, H5P_DEFAULT), H5Dclose, name);
    }
  }
}

Sink open_output(const Job& job, const std::string& path) {
  auto out = std::make_shared<Out>();
  out->points = job.receivers() - job.check_station;
  {
    const Names names(job);
    const h5::Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, path);
    auto begin = [&](const std::string& name, int points) {
      const h5::Id d(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose, name);
      if (H5Dget_storage_size(d) != 12ull * points * samples_of(job) || H5Dget_offset(d) == HADDR_UNDEF) throw std::runtime_error(path + " was not made for this job");
      return H5Dget_offset(d);
    };
    for (int f = 0; f < 3; ++f) {
      if (f == 1 && !job.velocity) continue;
      out->place[f] = begin(names.at + kField[f], out->points);
      if (job.check_station) out->check[f] = begin(names.qa + kField[f], 1);
    }
  }
  out->fd = open(path.c_str(), O_WRONLY);
  if (out->fd < 0) throw std::runtime_error("cannot write to " + path);
  return [out](int field, int first, int count, int samples, const float* v) {
    const size_t row = 12 * size_t(samples);  // bytes of a point
    const int inside = std::max(0, std::min(count, out->points - first));
    if (inside) out->write(reinterpret_cast<const char*>(v), row * inside, off_t(out->place[field] + row * first));
    if (inside < count) out->write(reinterpret_cast<const char*>(v) + row * inside, row, off_t(out->check[field]));
  };
}

}  // namespace fwaves
