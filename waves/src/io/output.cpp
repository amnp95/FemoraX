#include "io/output.hpp"

#include <algorithm>
#include <cmath>

#include "io/h5.hpp"

namespace fwaves {
namespace {

struct Out {
  h5::Id file, set[3], check[3];
  int points = 0;  // rows / 3 of the motions; the check station follows

  void write(hid_t to, int first, int count, int samples, const float* x) const {
    const hsize_t from[2] = {3 * hsize_t(first), 0}, n[2] = {3 * hsize_t(count), hsize_t(samples)};
    h5::Id s(H5Dget_space(to), H5Sclose, "output"), m(H5Screate_simple(2, n, nullptr), H5Sclose, "output");
    H5Sselect_hyperslab(s, H5S_SELECT_SET, from, nullptr, n, nullptr);
    if (H5Dwrite(to, H5T_NATIVE_FLOAT, m, s, H5P_DEFAULT, x) < 0) throw std::runtime_error("HDF5: writing the motions failed (is the disk full?)");
  }
};

}  // namespace

Sink open_output(const Job& job, const Plan& plan, const std::string& path) {
  auto out = std::make_shared<Out>();
  out->file = h5::Id(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, path);
  const int nt = int(std::floor(job.duration / job.dt + 1e-6)) + 1, nr = out->points = job.receivers() - job.check_station;
  const bool block = !job.internal.empty();
  const std::string at = block ? "/DRM_Data" : "/Stations", meta = block ? "/DRM_Metadata" : "/Metadata", qa = "/DRM_QA_Data";

  // The places along the axes of the results.
  std::vector<double> x(job.receiver.size());
  for (size_t i = 0; i < x.size() / 3; ++i)
    for (int a = 0; a < 3; ++a) {
      double v = 0;
      for (int b = 0; b < 3; ++b) v += job.axes[3 * a + b] * (job.receiver[3 * i + b] - job.origin[b]);
      x[3 * i + a] = std::fabs(v) < 1e-9 ? 0.0 : v;
    }
  h5::write(out->file, at + "/xyz", x.data(), {hsize_t(nr), 3});
  std::vector<int> where(nr);
  for (int i = 0; i < nr; ++i) where[i] = 3 * i;
  h5::write(out->file, at + "/data_location", where.data(), {hsize_t(nr)});
  if (block) h5::write(out->file, at + "/internal", job.internal.data(), {hsize_t(nr)});
  if (job.check_station) h5::write(out->file, qa + "/xyz", &x[3 * size_t(nr)], {1, 3});

  auto number = [&](const std::string& name, double v) { h5::write(out->file, meta + "/" + name, &v, {}); };
  // A block's file starts at 0, so that the local model does too; stations keep the time since the rupture began.
  const double start = block ? 0.0 : plan.origin;
  number("dt", job.dt), number("tstart", start), number("tend", start + (nt - 1) * job.dt), number("start_after_rupture", plan.origin);
  h5::write(out->file, meta + "/axes", job.axes, {3, 3});
  h5::write(out->file, meta + "/origin", job.origin, {3});
  if (block) {
    const double zero[3] = {0, 0, 0};
    h5::write(out->file, meta + "/h", job.spacing, {3});
    h5::write(out->file, meta + "/drmbox_x0", zero, {3});
    for (int a = 0; a < 3; ++a) {
      double lo = 1e300, hi = -1e300;
      for (int i = 0; i < nr; ++i) lo = std::min(lo, x[3 * size_t(i) + a]), hi = std::max(hi, x[3 * size_t(i) + a]);
      number(std::string("drmbox_") + "xyz"[a] + "min", lo), number(std::string("drmbox_") + "xyz"[a] + "max", hi);
    }
  }
  const char* name[3] = {"displacement", "velocity", "acceleration"};
  auto create = [&](const std::string& where_to, int points) {
    const hsize_t n[2] = {3 * hsize_t(points), hsize_t(nt)};
    h5::Id s(H5Screate_simple(2, n, nullptr), H5Sclose, where_to);
    return h5::Id(H5Dcreate2(out->file, where_to.c_str(), H5T_NATIVE_FLOAT, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, where_to);
  };
  for (int f = 0; f < 3; ++f) {
    if (f == 1 && !job.velocity) continue;
    out->set[f] = create(at + "/" + name[f], nr);
    if (job.check_station) out->check[f] = create(qa + "/" + name[f], 1);
  }
  return [out](int field, int first, int count, int samples, const float* v) {
    const int inside = std::min(count, out->points - first);
    if (inside > 0) out->write(out->set[field], first, inside, samples, v);
    if (inside < count) out->write(out->check[field], 0, 1, samples, v + size_t(3) * inside * samples);
  };
}

}  // namespace fwaves
