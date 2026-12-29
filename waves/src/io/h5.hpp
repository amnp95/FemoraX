// A few helpers over the HDF5 C library.
#pragma once
#include <hdf5.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace fwaves::h5 {

struct Id {  // closes itself
  hid_t id = -1;
  herr_t (*close)(hid_t) = nullptr;
  Id() = default;
  Id(hid_t i, herr_t (*c)(hid_t), const std::string& what) : id(i), close(c) {
    if (i < 0) throw std::runtime_error("HDF5: cannot open or create " + what);
  }
  Id(Id&& o) noexcept : id(o.id), close(o.close) { o.id = -1; }
  Id& operator=(Id&& o) noexcept {
    std::swap(id, o.id);
    std::swap(close, o.close);
    return *this;
  }
  Id(const Id&) = delete;
  Id& operator=(const Id&) = delete;
  ~Id() {
    if (id >= 0 && close) close(id);
  }
  operator hid_t() const { return id; }
};

inline bool exists(hid_t f, const std::string& path) {
  std::string p;
  size_t i = path[0] == '/' ? 1 : 0;
  while (i <= path.size()) {
    const size_t j = std::min(path.find('/', i), path.size());
    p += "/" + path.substr(i, j - i);
    if (H5Lexists(f, p.c_str(), H5P_DEFAULT) <= 0) return false;
    i = j + 1;
  }
  return true;
}

template <class T>
hid_t type_of();
template <>
inline hid_t type_of<double>() { return H5T_NATIVE_DOUBLE; }
template <>
inline hid_t type_of<float>() { return H5T_NATIVE_FLOAT; }
template <>
inline hid_t type_of<int>() { return H5T_NATIVE_INT; }

template <class T>
std::vector<T> read(hid_t f, const std::string& path, std::vector<hsize_t>* shape = nullptr) {
  Id d(H5Dopen2(f, path.c_str(), H5P_DEFAULT), H5Dclose, path);
  Id s(H5Dget_space(d), H5Sclose, path);
  std::vector<hsize_t> n(H5Sget_simple_extent_ndims(s));
  H5Sget_simple_extent_dims(s, n.data(), nullptr);
  size_t total = 1;
  for (hsize_t v : n) total *= v;
  std::vector<T> x(total);
  if (total && H5Dread(d, type_of<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, x.data()) < 0) throw std::runtime_error("HDF5: cannot read " + path);
  if (shape) *shape = n;
  return x;
}

inline double attribute(hid_t f, const std::string& path, const std::string& name, double fallback, bool required = false) {
  if (!exists(f, path) || H5Aexists_by_name(f, path.c_str(), name.c_str(), H5P_DEFAULT) <= 0) {
    if (required) throw std::runtime_error("the job file has no '" + name + "' in " + path);
    return fallback;
  }
  Id a(H5Aopen_by_name(f, path.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose, name);
  double v = 0;
  H5Aread(a, H5T_NATIVE_DOUBLE, &v);
  return v;
}

template <class T>
void write(hid_t f, const std::string& path, const T* x, const std::vector<hsize_t>& n, hid_t as = -1) {
  Id s(n.empty() ? H5Screate(H5S_SCALAR) : H5Screate_simple(int(n.size()), n.data(), nullptr), H5Sclose, path);
  Id p(H5Pcreate(H5P_LINK_CREATE), H5Pclose, path);
  H5Pset_create_intermediate_group(p, 1);
  Id d(H5Dcreate2(f, path.c_str(), as < 0 ? type_of<T>() : as, s, p, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, path);
  if (H5Dwrite(d, type_of<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, x) < 0) throw std::runtime_error("HDF5: cannot write " + path);
}

}  // namespace fwaves::h5
