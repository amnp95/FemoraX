#include "io/drm_file.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "io/h5.hpp"

namespace femorax::io {

namespace {

[[noreturn]] void fail(const std::string& path, const std::string& what) {
  throw ModelError("DRM file " + path + ": " + what);
}

struct Id {
  hid_t id = -1;
  herr_t (*close)(hid_t) = nullptr;
  Id(hid_t i, herr_t (*c)(hid_t)) : id(i), close(c) {}
  ~Id() {
    if (id >= 0 && close) close(id);
  }
  Id(const Id&) = delete;
  Id& operator=(const Id&) = delete;
};

std::vector<hsize_t> dims_of(hid_t dset) {
  Id space(H5Dget_space(dset), H5Sclose);
  const int rank = H5Sget_simple_extent_ndims(space.id);
  std::vector<hsize_t> d(static_cast<std::size_t>(rank > 0 ? rank : 0));
  if (rank > 0) H5Sget_simple_extent_dims(space.id, d.data(), nullptr);
  return d;
}

template <class T>
std::vector<T> read_all(hid_t file, const std::string& path, const std::string& name, hid_t type,
                        std::vector<hsize_t>& dims) {
  if (H5Lexists(file, name.c_str(), H5P_DEFAULT) <= 0) fail(path, "missing dataset " + name);
  Id d(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose);
  if (d.id < 0) fail(path, "cannot open " + name);
  dims = dims_of(d.id);
  std::size_t n = 1;
  for (auto v : dims) n *= static_cast<std::size_t>(v);
  std::vector<T> out(n);
  if (n > 0 && H5Dread(d.id, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) fail(path, "cannot read " + name);
  return out;
}

double scalar(hid_t file, const std::string& path, const std::string& name) {
  std::vector<hsize_t> dims;
  const auto v = read_all<double>(file, path, name, H5T_NATIVE_DOUBLE, dims);
  if (v.size() != 1) fail(path, name + " must be a scalar");
  return v[0];
}

}  // namespace

DrmFile read_drm_header(const std::string& path) {
  H5E_auto2_t old_func = nullptr;
  void* old_data = nullptr;
  H5Eget_auto2(H5E_DEFAULT, &old_func, &old_data);
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  struct Restore {
    H5E_auto2_t f;
    void* d;
    ~Restore() { H5Eset_auto2(H5E_DEFAULT, f, d); }
  } restore{old_func, old_data};

  Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  if (file.id < 0) fail(path, "cannot open as an HDF5 file");
  DrmFile f;
  f.path = path;
  std::vector<hsize_t> dims;
  f.xyz = read_all<double>(file.id, path, "DRM_Data/xyz", H5T_NATIVE_DOUBLE, dims);
  if (dims.size() != 2 || dims[1] != 3) fail(path, "DRM_Data/xyz must be [stations, 3]");
  const auto S = static_cast<std::size_t>(dims[0]);
  f.internal = read_all<std::int32_t>(file.id, path, "DRM_Data/internal", H5T_NATIVE_INT32, dims);
  if (f.internal.size() != S) fail(path, "DRM_Data/internal must have one value per station");
  if (H5Lexists(file.id, "DRM_Data/mix", H5P_DEFAULT) > 0) {
    f.mix_start = read_all<std::int64_t>(file.id, path, "DRM_Data/mix/start", H5T_NATIVE_INT64, dims);
    f.mix_row = read_all<std::int32_t>(file.id, path, "DRM_Data/mix/row", H5T_NATIVE_INT32, dims);
    f.mix_weight = read_all<double>(file.id, path, "DRM_Data/mix/weight", H5T_NATIVE_DOUBLE, dims);
    const auto K = static_cast<std::int64_t>(f.mix_row.size());
    if (f.mix_start.size() != S + 1 || f.mix_start.front() != 0 || f.mix_start.back() != K || f.mix_weight.size() != f.mix_row.size())
      fail(path, "DRM_Data/mix: start must have one value per station and one more, from 0 to the number of terms, and "
                 "row and weight one value per term");
    for (std::size_t s = 0; s < S; ++s)
      if (f.mix_start[s + 1] <= f.mix_start[s])
        fail(path, "DRM_Data/mix: station " + std::to_string(s) + " has no term");
    for (const double w : f.mix_weight)
      if (!std::isfinite(w)) fail(path, "DRM_Data/mix/weight must be finite");
  } else {
    f.data_location = read_all<std::int32_t>(file.id, path, "DRM_Data/data_location", H5T_NATIVE_INT32, dims);
    if (f.data_location.size() != S) fail(path, "DRM_Data/data_location must have one value per station");
  }
  for (const auto v : f.internal)
    if (v != 0 && v != 1) fail(path, "DRM_Data/internal must be 0 or 1");
  f.dt = scalar(file.id, path, "DRM_Metadata/dt");
  f.tstart = scalar(file.id, path, "DRM_Metadata/tstart");
  f.tend = scalar(file.id, path, "DRM_Metadata/tend");
  if (!(f.dt > 0.0)) fail(path, "DRM_Metadata/dt must be positive");
  if (!(f.tend >= f.tstart)) fail(path, "DRM_Metadata/tend must not be before tstart");
  // The box description is optional (a file written in one frame needs none): the
  // transformation's reference point drmbox_x0 defaults to the origin, and the box to the
  // stations' bounding box.
  auto exists = [&](const char* name) { return H5Lexists(file.id, name, H5P_DEFAULT) > 0; };
  if (exists("DRM_Metadata/drmbox_x0")) {
    const auto x0 = read_all<double>(file.id, path, "DRM_Metadata/drmbox_x0", H5T_NATIVE_DOUBLE, dims);
    if (x0.size() != 3) fail(path, "DRM_Metadata/drmbox_x0 must have 3 values");
    for (int i = 0; i < 3; ++i) f.x0[i] = x0[static_cast<std::size_t>(i)];
  }
  const char* axis[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    f.box_min[i] = std::numeric_limits<double>::infinity();
    f.box_max[i] = -std::numeric_limits<double>::infinity();
    for (std::size_t s = 0; s < S; ++s) {
      f.box_min[i] = std::min(f.box_min[i], f.xyz[3 * s + static_cast<std::size_t>(i)]);
      f.box_max[i] = std::max(f.box_max[i], f.xyz[3 * s + static_cast<std::size_t>(i)]);
    }
    const std::string lo = std::string("DRM_Metadata/drmbox_") + axis[i] + "min",
                      hi = std::string("DRM_Metadata/drmbox_") + axis[i] + "max";
    if (exists(lo.c_str())) f.box_min[i] = scalar(file.id, path, lo);
    if (exists(hi.c_str())) f.box_max[i] = scalar(file.id, path, hi);
  }
  std::vector<hsize_t> dd, da;
  for (const char* name : {"DRM_Data/displacement", "DRM_Data/acceleration"}) {
    if (H5Lexists(file.id, name, H5P_DEFAULT) <= 0) fail(path, std::string("missing dataset ") + name);
    Id d(H5Dopen2(file.id, name, H5P_DEFAULT), H5Dclose);
    (std::string(name).find("displacement") != std::string::npos ? dd : da) = dims_of(d.id);
  }
  if (dd.size() != 2) fail(path, "DRM_Data/displacement must be [rows, samples]");
  if (dd != da) fail(path, "DRM_Data/displacement and DRM_Data/acceleration must have the same shape");
  f.rows = static_cast<std::int64_t>(dd[0]);
  f.samples = static_cast<std::int64_t>(dd[1]);
  for (std::size_t k = 0; k < f.mix_row.size(); ++k)
    if (f.mix_row[k] < 0 || static_cast<std::int64_t>(f.mix_row[k]) + 3 > f.rows)
      fail(path, "DRM_Data/mix: the row " + std::to_string(f.mix_row[k]) + " of term " + std::to_string(k) +
                     " is outside the histories' " + std::to_string(f.rows) + " rows");
  for (std::size_t s = 0; s < f.data_location.size(); ++s) {
    const auto r = f.data_location[s];
    if (r < 0 || static_cast<std::int64_t>(r) + 3 > f.rows) {
      fail(path, "station " + std::to_string(s) + "'s data_location " + std::to_string(r) +
                     " is outside the histories' " + std::to_string(f.rows) + " rows");
    }
  }
  return f;
}

struct DrmReader::Impl {
  std::string path;
  Id file;
  Id displacement{-1, H5Dclose}, acceleration{-1, H5Dclose};
  explicit Impl(const std::string& p) : path(p), file(H5Fopen(p.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose) {}
};

DrmReader::DrmReader(const std::string& path) : impl_(std::make_unique<Impl>(path)) {
  if (impl_->file.id < 0) fail(path, "cannot open as an HDF5 file");
  impl_->displacement.id = H5Dopen2(impl_->file.id, "DRM_Data/displacement", H5P_DEFAULT);
  if (impl_->displacement.id < 0) fail(path, "cannot open DRM_Data/displacement");
  impl_->acceleration.id = H5Dopen2(impl_->file.id, "DRM_Data/acceleration", H5P_DEFAULT);
  if (impl_->acceleration.id < 0) fail(path, "cannot open DRM_Data/acceleration");
}

DrmReader::~DrmReader() = default;

bool hdf5_thread_safe() {
  hbool_t ts = 0;
  return H5is_library_threadsafe(&ts) >= 0 && ts;
}

void read_drm_block(const std::string& path, const std::string& name, std::int64_t row_begin, std::int64_t row_count,
                    std::int64_t sample_begin, std::int64_t sample_count, std::vector<double>& out) {
  DrmReader(path).read(name, row_begin, row_count, sample_begin, sample_count, out);
}

void DrmReader::read(const std::string& name, std::int64_t row_begin, std::int64_t row_count,
                     std::int64_t sample_begin, std::int64_t sample_count, std::vector<double>& out) const {
  const std::string& path = impl_->path;
  const std::string ds = "DRM_Data/" + name;
  hid_t did = -1;
  if (name == "displacement") did = impl_->displacement.id;
  else if (name == "acceleration") did = impl_->acceleration.id;
  else fail(path, "no history " + ds);
  Id space(H5Dget_space(did), H5Sclose);
  const hsize_t start[2] = {static_cast<hsize_t>(row_begin), static_cast<hsize_t>(sample_begin)};
  const hsize_t count[2] = {static_cast<hsize_t>(row_count), static_cast<hsize_t>(sample_count)};
  if (H5Sselect_hyperslab(space.id, H5S_SELECT_SET, start, nullptr, count, nullptr) < 0) {
    fail(path, "bad block of " + ds);
  }
  Id mem(H5Screate_simple(2, count, nullptr), H5Sclose);
  out.resize(static_cast<std::size_t>(row_count * sample_count));
  if (H5Dread(did, H5T_NATIVE_DOUBLE, mem.id, space.id, H5P_DEFAULT, out.data()) < 0) {
    fail(path, "cannot read a block of " + ds);
  }
}

}  // namespace femorax::io
