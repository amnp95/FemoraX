#include "io/job.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

#include "io/h5.hpp"

namespace fwaves {
namespace {
void need(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("job file: " + what);
}
}  // namespace

Job read_job(const std::string& path) {
  Job j;
  h5::Id f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, path);
  std::vector<hsize_t> n;
  const auto layers = h5::read<double>(f, "/crust/layers", &n);
  need(n.size() == 2 && n[1] == 6 && n[0] >= 1, "/crust/layers needs rows of thickness, vp, vs, density, qp, qs");
  for (size_t i = 0; i < n[0]; ++i) {
    const double* v = &layers[6 * i];
    need(v[1] > 0 && v[2] > 0 && v[3] > 0 && v[4] > 0 && v[5] > 0, "layer " + std::to_string(i + 1) + ": speeds, density and Q must be positive");
    need(v[1] * v[1] > 4.0 / 3.0 * v[2] * v[2], "layer " + std::to_string(i + 1) + ": vp must be larger than 1.155 vs");
    need(i + 1 == n[0] || v[0] > 0, "layer " + std::to_string(i + 1) + ": the thickness must be positive");
    if (i + 1 < n[0]) j.thickness.push_back(v[0]);
    j.material.push_back({v[1], v[2], v[3], v[4], v[5]});
  }
  j.reference_frequency = h5::attribute(f, "/crust", "reference_frequency", 1.0);

  j.source = h5::read<double>(f, "/sources/xyz", &n);
  need(n.size() == 2 && n[1] == 3 && n[0] >= 1, "/sources/xyz needs rows of north, east, down");
  const size_t ns = n[0];
  j.moment = h5::read<double>(f, "/sources/moment", &n);
  need(n.size() == 2 && n[0] == ns && n[1] == 6, "/sources/moment needs six numbers per source");
  j.source_time = h5::read<double>(f, "/sources/time");
  need(j.source_time.size() == ns, "/sources/time needs one number per source");
  j.rate = h5::read<double>(f, "/sources/rate", &n);
  need(n.size() == 2 && n[0] >= 1 && n[1] >= 1, "/sources/rate needs one row per curve");
  j.rate_samples = int(n[1]);
  j.rate_dt = h5::attribute(f, "/sources", "rate_dt", 0, true);
  need(j.rate_dt > 0, "rate_dt must be positive");
  j.rate_row = h5::read<int>(f, "/sources/rate_row");
  need(j.rate_row.size() == ns, "/sources/rate_row needs one number per source");
  for (int r : j.rate_row) need(r >= 0 && r < int(n[0]), "/sources/rate_row names a curve that does not exist");

  j.receiver = h5::read<double>(f, "/receivers/xyz", &n);
  need(n.size() == 2 && n[1] == 3 && n[0] >= 1, "/receivers/xyz needs rows of north, east, down");
  auto numbers = [&](const char* name, double* to, size_t count) {
    if (!h5::exists(f, name)) return;
    const auto v = h5::read<double>(f, name);
    need(v.size() == count, std::string(name) + " needs " + std::to_string(count) + " numbers");
    std::copy(v.begin(), v.end(), to);
  };
  numbers("/receivers/axes", j.axes, 9);
  numbers("/receivers/origin", j.origin, 3);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      const double *u = j.axes + 3 * a, *v = j.axes + 3 * b, d = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
      need(std::fabs(d - (a == b)) < 1e-9, "/receivers/axes needs three directions at right angles, each of length 1");
    }
  if (h5::exists(f, "/receivers/internal")) {
    j.internal = h5::read<int>(f, "/receivers/internal");
    j.check_station = j.internal.size() + 1 == n[0];
    need(j.internal.size() == n[0] || j.check_station, "/receivers/internal needs one number per point of the block (one more receiver is the check station)");
    numbers("/receivers/spacing", j.spacing, 3);
  }

  auto run = [&](const char* name, double fallback, bool required = false) { return h5::attribute(f, "/run", name, fallback, required); };
  j.fmax = run("fmax", 0, true);
  j.fstop = run("fstop", 1.25 * j.fmax);
  j.dt = run("dt", 0, true);
  j.tstart = run("tstart", 0);
  j.duration = run("duration", 0, true);
  j.accuracy = run("accuracy", 1e-5);
  j.velocity = run("velocity", 1) != 0;
  j.opensees = run("opensees", 0) != 0;
  j.tile = int(run("tile", 0));
  need(j.fmax > 0 && j.fstop >= j.fmax, "fmax must be positive and fstop not below it");
  need(j.dt > 0 && j.duration > j.dt, "dt must be positive and shorter than the duration");
  need(0.5 / j.dt >= j.fmax, "dt is too long for fmax: it must be at most 1 / (2 fmax)");
  need(j.accuracy > 0 && j.accuracy <= 0.01, "accuracy must lie between 0 and 0.01");
  return j;
}

}  // namespace fwaves
