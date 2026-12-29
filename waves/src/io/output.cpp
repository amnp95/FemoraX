#include "io/output.hpp"

#include <cmath>

#include "io/h5.hpp"

namespace fwaves {

Sink open_output(const Job& job, const Plan& plan, const std::string& path) {
  struct Out {
    h5::Id file, set[3];
  };
  auto out = std::make_shared<Out>();
  out->file = h5::Id(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, path);
  const int nr = job.receivers(), nt = int(std::floor(job.duration / job.dt + 1e-6)) + 1;
  const std::string at = job.internal.empty() ? "/Stations" : "/DRM_Data";
  h5::write(out->file, at + "/xyz", job.receiver.data(), {hsize_t(nr), 3});
  std::vector<int> where(nr);
  for (int i = 0; i < nr; ++i) where[i] = 3 * i;
  h5::write(out->file, at + "/data_location", where.data(), {hsize_t(nr)});
  if (!job.internal.empty()) h5::write(out->file, at + "/internal", job.internal.data(), {hsize_t(nr)}, H5T_NATIVE_HBOOL);
  const std::string meta = job.internal.empty() ? "/Metadata" : "/DRM_Metadata";
  const double end = plan.origin + (nt - 1) * job.dt;
  auto number = [&](const char* name, double v) { h5::write(out->file, meta + "/" + name, &v, {}); };
  number("dt", job.dt), number("tstart", plan.origin), number("tend", end);
  if (!job.internal.empty()) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = 0; i < nr; ++i)
      for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], job.receiver[3 * i + a]), hi[a] = std::max(hi[a], job.receiver[3 * i + a]);
    h5::write(out->file, meta + "/h", job.spacing, {3});
    h5::write(out->file, meta + "/drmbox_x0", job.centre.data(), {3});
    number("drmbox_xmin", lo[0]), number("drmbox_xmax", hi[0]), number("drmbox_ymin", lo[1]), number("drmbox_ymax", hi[1]), number("drmbox_zmin", lo[2]), number("drmbox_zmax", hi[2]);
  }
  const char* name[3] = {"displacement", "velocity", "acceleration"};
  for (int f = 0; f < 3; ++f) {
    const hsize_t n[2] = {3 * hsize_t(nr), hsize_t(nt)};
    h5::Id s(H5Screate_simple(2, n, nullptr), H5Sclose, name[f]);
    out->set[f] = h5::Id(H5Dcreate2(out->file, (at + "/" + name[f]).c_str(), H5T_NATIVE_FLOAT, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, name[f]);
  }
  return [out](int field, int first, int count, int samples, const float* x) {
    const hsize_t from[2] = {3 * hsize_t(first), 0}, n[2] = {3 * hsize_t(count), hsize_t(samples)};
    h5::Id s(H5Dget_space(out->set[field]), H5Sclose, "output"), m(H5Screate_simple(2, n, nullptr), H5Sclose, "output");
    H5Sselect_hyperslab(s, H5S_SELECT_SET, from, nullptr, n, nullptr);
    if (H5Dwrite(out->set[field], H5T_NATIVE_FLOAT, m, s, H5P_DEFAULT, x) < 0) throw std::runtime_error("HDF5: writing the motions failed");
  };
}

}  // namespace fwaves
