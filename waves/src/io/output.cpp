#include "io/output.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <vector>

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

constexpr hsize_t kTile = 1 << 18;  // bytes of a tile, about

// Where the motions of a field lie in the file: rows x, y, z of each point, one after the other, each a whole record; or in
// tiles of some rows and `samples` time steps, so that a reader gets a short time of all points in few pieces.
struct Place {
  hsize_t rows = 0, samples = 0;  // of a tile; the whole field is one tile without tiles
  hsize_t along = 1;              // tiles in time
  std::vector<haddr_t> tile;      // where each begins: [tile of rows][tile of time]
};

Place place_of(hid_t file, const std::string& name, hsize_t rows, hsize_t samples) {
  const h5::Id d(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose, name), s(H5Dget_space(d), H5Sclose, name), p(H5Dget_create_plist(d), H5Pclose, name);
  hsize_t n[2] = {0, 0};
  if (H5Sget_simple_extent_ndims(s) == 2) H5Sget_simple_extent_dims(s, n, nullptr);
  if (n[0] != rows || n[1] != samples) throw std::runtime_error(name + " was not made for this job");
  Place at{rows, samples, 1, {}};
  if (H5Pget_layout(p) == H5D_CHUNKED) {
    H5Pget_chunk(p, 2, n), at.rows = n[0], at.samples = n[1];
    const hsize_t along = at.along = (samples + at.samples - 1) / at.samples;
    at.tile.assign((rows + at.rows - 1) / at.rows * along, HADDR_UNDEF);
#if H5_VERSION_GE(1, 14, 0)
    auto found = [](const hsize_t* corner, unsigned, haddr_t where, hsize_t, void* to) {
      Place& q = *static_cast<Place*>(to);
      const hsize_t across = q.tile.size() / q.along;
      const hsize_t i = corner[0] / q.rows, j = corner[1] / q.samples;
      if (i < across && j < q.along) q.tile[i * q.along + j] = where;
      return 0;
    };
    H5Dchunk_iter(d, H5P_DEFAULT, found, &at);
#else  // slow for many tiles
    for (hsize_t i = 0; i < at.tile.size(); ++i) {
      const hsize_t corner[2] = {i / along * at.rows, i % along * at.samples};
      unsigned filters = 0;
      hsize_t size = 0;
      H5Dget_chunk_info_by_coord(d, corner, &filters, &at.tile[i], &size);
    }
#endif
  } else {
    at.tile.push_back(H5Dget_offset(d));
  }
  if (std::count(at.tile.begin(), at.tile.end(), HADDR_UNDEF)) throw std::runtime_error(name + " has no place in the file");
  return at;
}

struct Out {
  int fd = -1;
  int points = 0;  // of the block or the stations; the check station follows
  Place place[3], check[3];
  ~Out() {
    if (fd >= 0) close(fd);
  }

  bool put(const char* x, size_t bytes, off_t to) const {
    while (bytes > 0) {
      const ssize_t n = pwrite(fd, x, bytes, to);
      if (n <= 0 && errno != EINTR) return false;
      if (n > 0) x += n, to += n, bytes -= size_t(n);
    }
    return true;
  }

  // Rows [first, first + rows) of a field, each with all its samples.
  void write(const Place& at, hsize_t first, hsize_t rows, hsize_t samples, const float* x) const {
    std::atomic<bool> failed{false};
    if (at.tile.size() == 1 && at.samples == samples) {
      const char* from = reinterpret_cast<const char*>(x);
      const size_t bytes = rows * samples * 4, piece = size_t(1) << 25;
      in_threads(int((bytes + piece - 1) / piece), 16, [&](int i) {
        if (!put(from + i * piece, std::min(piece, bytes - i * piece), off_t(at.tile[0] + first * samples * 4 + i * piece))) failed = true;
      });
    } else {
      const hsize_t r0 = first / at.rows, r1 = (first + rows - 1) / at.rows + 1, along = at.along;
      in_threads(int(r1 - r0), 32, [&](int i) {
        const hsize_t tile = r0 + i, a = std::max(first, tile * at.rows), b = std::min(first + rows, (tile + 1) * at.rows);
        std::vector<float> y((b - a) * at.samples, 0.0f);
        for (hsize_t t = 0; t < along; ++t) {
          const hsize_t n = std::min(at.samples, samples - t * at.samples);
          for (hsize_t r = a; r < b; ++r) std::copy_n(x + (r - first) * samples + t * at.samples, n, y.data() + (r - a) * at.samples);
          if (!put(reinterpret_cast<const char*>(y.data()), y.size() * 4, off_t(at.tile[tile * along + t] + (a - tile * at.rows) * at.samples * 4))) failed = true;
        }
      });
    }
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
  const h5::Id tiles(H5Pcopy(empty), H5Pclose, path);
  if (job.tile > 0) {
    const hsize_t samples = std::min(job.tile, nt), n[2] = {std::min(3 * hsize_t(nr), std::max<hsize_t>(1, kTile / 12 / samples) * 3), samples};
    H5Pset_chunk(tiles, 2, n);
  }
  for (int f = 0; f < 3; ++f) {
    if (f == 1 && !job.velocity) continue;
    for (int check = 0; check <= int(job.check_station); ++check) {
      const std::string name = (check ? qa : at) + kField[f];
      const hsize_t n[2] = {3 * hsize_t(check ? 1 : nr), hsize_t(nt)};
      const h5::Id s(H5Screate_simple(2, n, nullptr), H5Sclose, name), d(H5Dcreate2(file, name.c_str(), H5T_NATIVE_FLOAT, s, H5P_DEFAULT, !check && job.tile > 0 ? tiles : empty, H5P_DEFAULT), H5Dclose, name);
    }
  }
}

Sink open_output(const Job& job, const std::string& path) {
  auto out = std::make_shared<Out>();
  out->points = job.receivers() - job.check_station;
  {
    const Names names(job);
    const h5::Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, path);
    for (int f = 0; f < 3; ++f) {
      if (f == 1 && !job.velocity) continue;
      out->place[f] = place_of(file, names.at + kField[f], 3 * hsize_t(out->points), samples_of(job));
      if (job.check_station) out->check[f] = place_of(file, names.qa + kField[f], 3, samples_of(job));
    }
  }
  out->fd = open(path.c_str(), O_WRONLY);
  if (out->fd < 0) throw std::runtime_error("cannot write to " + path);
  return [out](int field, int first, int count, int samples, const float* v) {
    const int inside = std::max(0, std::min(count, out->points - first));
    if (inside) out->write(out->place[field], 3 * hsize_t(first), 3 * hsize_t(inside), samples, v);
    if (inside < count) out->write(out->check[field], 0, 3, samples, v + 3 * size_t(inside) * samples);
  };
}

}  // namespace fwaves
