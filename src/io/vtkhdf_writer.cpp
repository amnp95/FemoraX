// Port of the file layout of OpenSees' VTKHDF recorder: SRC/recorder/VTKHDF_Recorder.cpp,
// OpenSees commit 955ceb0 (constructor, writeMesh, writeStep, writeDisp/Vel/Accel,
// createDataset, createOffsetDataset, extendDataset, extendOffsetDataset). Dataset names,
// element types, chunk shapes and the order of the per-step entries follow that file.

#include "io/vtkhdf_writer.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cstring>
#include <limits>

#include "io/h5.hpp"

namespace femorax::io {

namespace {

[[noreturn]] void fail(const std::string& what) { throw ModelError("VTKHDF writer: " + what); }

void check(herr_t rc, const std::string& what) {
  if (rc < 0) fail(what);
}

hid_t checked(hid_t id, const std::string& what) {
  if (id < 0) fail(what);
  return id;
}

// createDataset / createOffsetDataset: empty, unlimited rows, chunked.
void create(hid_t group, const char* name, hid_t type, hsize_t ncols, hsize_t chunk_rows) {
  const int ndims = ncols == 0 ? 1 : 2;
  hsize_t dims[2] = {0, ncols}, maxdims[2] = {H5S_UNLIMITED, ncols}, chunk[2] = {chunk_rows, ncols};
  const hid_t space = checked(H5Screate_simple(ndims, dims, maxdims), std::string("dataspace ") + name);
  const hid_t plist = H5Pcreate(H5P_DATASET_CREATE);
  H5Pset_chunk(plist, ndims, chunk);
  const hid_t d = H5Dcreate2(group, name, type, space, H5P_DEFAULT, plist, H5P_DEFAULT);
  H5Pclose(plist);
  H5Sclose(space);
  if (d < 0) fail(std::string("cannot create dataset ") + name);
  H5Dclose(d);
}

// Append `rows` rows (of the dataset's column count) at the end of a dataset.
void append(hid_t group, const char* name, hid_t mem_type, const void* data, hsize_t rows) {
  const hid_t d = checked(H5Dopen2(group, name, H5P_DEFAULT), std::string("cannot open dataset ") + name);
  hid_t space = H5Dget_space(d);
  const int ndims = H5Sget_simple_extent_ndims(space);
  hsize_t cur[2] = {0, 0};
  H5Sget_simple_extent_dims(space, cur, nullptr);
  H5Sclose(space);
  hsize_t next[2] = {cur[0] + rows, cur[1]};
  check(H5Dset_extent(d, next), std::string("cannot extend ") + name);
  space = H5Dget_space(d);
  hsize_t start[2] = {cur[0], 0}, count[2] = {rows, cur[1]};
  H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count, nullptr);
  const hid_t mem = H5Screate_simple(ndims, count, nullptr);
  const herr_t rc = H5Dwrite(d, mem_type, mem, space, H5P_DEFAULT, data);
  H5Sclose(mem);
  H5Sclose(space);
  H5Dclose(d);
  check(rc, std::string("cannot write ") + name);
}

// Block mode: the dataset grows to `total` rows (every process, the same total) and this process writes `count` rows
// from row `start` (none: its selection is empty, as a collective write needs every process).
void write_rows(hid_t group, const char* name, hid_t mem_type, const void* data, hsize_t total, hsize_t start,
                hsize_t count, hid_t dxpl) {
  const hid_t d = checked(H5Dopen2(group, name, H5P_DEFAULT), std::string("cannot open dataset ") + name);
  hid_t space = H5Dget_space(d);
  const int ndims = H5Sget_simple_extent_ndims(space);
  hsize_t cur[2] = {0, 0};
  H5Sget_simple_extent_dims(space, cur, nullptr);
  H5Sclose(space);
  hsize_t next[2] = {total, cur[1]};
  if (total != cur[0]) check(H5Dset_extent(d, next), std::string("cannot extend ") + name);
  space = H5Dget_space(d);
  hsize_t one[2] = {1, cur[1]};
  hid_t mem = -1;
  if (count > 0) {
    hsize_t first[2] = {start, 0}, rows[2] = {count, cur[1]};
    H5Sselect_hyperslab(space, H5S_SELECT_SET, first, nullptr, rows, nullptr);
    mem = H5Screate_simple(ndims, rows, nullptr);
  } else {
    H5Sselect_none(space);
    mem = H5Screate_simple(ndims, one, nullptr);
    H5Sselect_none(mem);
  }
  static const double dummy[12] = {};
  const herr_t rc = H5Dwrite(d, mem_type, mem, space, dxpl, count > 0 ? data : dummy);
  H5Sclose(mem);
  H5Sclose(space);
  H5Dclose(d);
  check(rc, std::string("cannot write ") + name);
}

void int_attr(hid_t obj, const char* name, const int* values, hsize_t n) {
  const hid_t space = H5Screate_simple(1, &n, nullptr);  // 1-D even for one value, as OpenSees
  const hid_t a = checked(H5Acreate2(obj, name, H5T_NATIVE_INT, space, H5P_DEFAULT, H5P_DEFAULT), name);
  H5Awrite(a, H5T_NATIVE_INT, values);
  H5Aclose(a);
  H5Sclose(space);
}

}  // namespace

struct VtkhdfWriter::Impl {
  hid_t file = -1, root = -1, point_data = -1, cell_data = -1, steps = -1, point_offsets = -1,
        cell_offsets = -1;
  std::vector<std::string> fields, cell_fields;
  std::vector<int> field_offset;  // CurrentDispOffset, CurrentVelOffset, ...
  std::vector<int> cell_offset;   // current_Stress3D6Offset, current_Strain3D6Offset
  int num_steps = 0;
  int num_node = 0, num_element = 0, num_conn = 0;
  bool mesh = false;
  // Block mode: the blocks, the collective transfer, the offsets of each step's rows (int64).
  bool block = false;
  VtkhdfBlocks b;
  bool int64_tags = false;  // nodeTags, eleTags as int64
  hid_t dxpl = H5P_DEFAULT;
  std::vector<std::int64_t> field_offset64, cell_offset64;
};

namespace {
// The chunk rows of a block-mode dataset of `rows` rows: the same on every process (a collective create), at least 1
// and at most 2^20 rows (24 MB of points), far below HDF5's 4 GB.
hsize_t block_chunk(std::int64_t rows) {
  return static_cast<hsize_t>(std::clamp<std::int64_t>(rows, 1, std::int64_t{1} << 20));
}
}  // namespace

bool vtkhdf_tags_need_int64(const std::vector<std::int64_t>& node_tags, const std::vector<std::int64_t>& ele_tags) {
  const auto out = [](std::int64_t t) {
    return t > std::numeric_limits<std::int32_t>::max() || t < std::numeric_limits<std::int32_t>::min();
  };
  return std::any_of(node_tags.begin(), node_tags.end(), out) || std::any_of(ele_tags.begin(), ele_tags.end(), out);
}

VtkhdfWriter::VtkhdfWriter(const std::string& path, const std::vector<std::string>& fields,
                           const std::vector<std::string>& cell_fields, bool single_precision, bool int64_tags)
    : VtkhdfWriter(path, fields, cell_fields, single_precision, VtkhdfBlocks{}, int64_tags) {}

VtkhdfWriter::VtkhdfWriter(const std::string& path, const std::vector<std::string>& fields,
                           const std::vector<std::string>& cell_fields, bool single_precision,
                           const VtkhdfBlocks& blocks, bool int64_tags)
    : impl_(new Impl) {
  const hid_t response_type = single_precision ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;
  auto& s = *impl_;
  s.block = static_cast<bool>(blocks.access);
  s.b = blocks;
  s.int64_tags = int64_tags;
  s.fields = fields;
  s.field_offset.assign(fields.size(), 0);
  s.field_offset64.assign(fields.size(), 0);
  s.cell_fields = cell_fields;
  s.cell_offset.assign(cell_fields.size(), 0);
  s.cell_offset64.assign(cell_fields.size(), 0);
  // OpenSees: H5F_LIBVER_LATEST for both bounds (SWMR-compatible format).
  const hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_libver_bounds(fapl, H5F_LIBVER_LATEST, H5F_LIBVER_LATEST);
  if (s.block) {
    s.b.access(static_cast<std::int64_t>(fapl));
    s.dxpl = H5Pcreate(H5P_DATASET_XFER);
    s.b.transfer(static_cast<std::int64_t>(s.dxpl));
  }
  s.file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
  H5Pclose(fapl);
  if (s.file < 0) {
    if (s.dxpl != H5P_DEFAULT) H5Pclose(s.dxpl);
    delete impl_;
    impl_ = nullptr;
    fail("cannot create " + path);
  }
  // Block mode: int64 index datasets, larger chunks.
  const hid_t index = s.block ? H5T_NATIVE_INT64 : H5T_NATIVE_INT;
  const hsize_t point_chunk = s.block ? block_chunk(blocks.points) : 100;
  const hsize_t conn_chunk = s.block ? block_chunk(blocks.conn) : 100;
  const hsize_t cell_chunk = s.block ? block_chunk(blocks.cells) : 100;
  const hsize_t tag_point_chunk = s.block ? point_chunk : 500, tag_cell_chunk = s.block ? cell_chunk : 500;
  const hsize_t step_chunk = s.block ? 1024 : 1;
  s.root = checked(H5Gcreate2(s.file, "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "/VTKHDF");
  const int version[2] = {2, 3};
  int_attr(s.root, "Version", version, 2);
  {
    // Fixed-length string of strlen("UnstructuredGrid") bytes, NULLTERM pad, as OpenSees.
    const char* type = "UnstructuredGrid";
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t st = H5Tcopy(H5T_C_S1);
    H5Tset_size(st, std::strlen(type));
    H5Tset_strpad(st, H5T_STR_NULLTERM);
    const hid_t a = checked(H5Acreate2(s.root, "Type", st, space, H5P_DEFAULT, H5P_DEFAULT), "Type");
    H5Awrite(a, st, type);
    H5Aclose(a);
    H5Tclose(st);
    H5Sclose(space);
  }
  s.point_data = checked(H5Gcreate2(s.root, "/VTKHDF/PointData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "PointData");
  s.cell_data = checked(H5Gcreate2(s.root, "/VTKHDF/CellData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "CellData");
  create(s.root, "Points", H5T_NATIVE_DOUBLE, 3, point_chunk);
  create(s.root, "Connectivity", index, 0, conn_chunk);
  create(s.root, "Offsets", index, 0, cell_chunk);
  create(s.root, "Types", H5T_NATIVE_UCHAR, 0, cell_chunk);

  s.steps = checked(H5Gcreate2(s.root, "/VTKHDF/Steps", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "Steps");
  const int zero = 0;
  int_attr(s.steps, "NSteps", &zero, 1);
  create(s.root, "NumberOfPoints", index, 0, step_chunk);
  create(s.root, "NumberOfCells", index, 0, step_chunk);
  create(s.root, "NumberOfConnectivityIds", index, 0, step_chunk);
  create(s.steps, "PointOffsets", index, 0, step_chunk);
  create(s.steps, "Values", H5T_NATIVE_DOUBLE, 0, step_chunk);
  create(s.steps, "PartOffsets", index, 0, step_chunk);
  create(s.steps, "NumberOfParts", index, 0, s.block ? step_chunk : 100);
  create(s.steps, "CellOffsets", index, 1, step_chunk);
  create(s.steps, "ConnectivityIdOffsets", index, 1, step_chunk);
  s.point_offsets = checked(H5Gcreate2(s.steps, "PointDataOffsets", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "PointDataOffsets");
  s.cell_offsets = checked(H5Gcreate2(s.steps, "CellDataOffsets", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "CellDataOffsets");
  H5Gclose(checked(H5Gcreate2(s.steps, "FieldDataOffsets", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "FieldDataOffsets"));
  H5Gclose(checked(H5Gcreate2(s.steps, "FieldDataSizes", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), "FieldDataSizes"));

  for (const auto& f : fields) {
    create(s.point_offsets, f.c_str(), index, 0, s.block ? step_chunk : 100);
    create(s.point_data, f.c_str(), response_type, 3, s.block ? point_chunk : 100);
  }
  // stress3D6, strain3D6: [rows, 6]; force3D, localForce3D: [rows, 12]; chunks of 500 rows
  for (const auto& f : cell_fields) {
    create(s.cell_data, f.c_str(), response_type, (f == "force3D" || f == "localForce3D") ? 12 : 6,
           s.block ? cell_chunk : 500);
    create(s.cell_offsets, f.c_str(), index, 0, s.block ? step_chunk : 500);
  }
  const hid_t tag_type = int64_tags ? H5T_NATIVE_INT64 : H5T_NATIVE_INT;
  create(s.point_data, "nodeTags", tag_type, 0, tag_point_chunk);
  create(s.point_offsets, "nodeTags", index, 0, s.block ? step_chunk : 500);
  create(s.cell_data, "eleTags", tag_type, 0, tag_cell_chunk);
  create(s.cell_offsets, "eleTags", index, 0, s.block ? step_chunk : 500);
  H5Fflush(s.file, H5F_SCOPE_GLOBAL);
}

VtkhdfWriter::~VtkhdfWriter() {
  close();
  delete impl_;
}

void VtkhdfWriter::write_mesh(const VtkhdfMesh& m) {
  auto& s = *impl_;
  s.num_node = static_cast<int>(m.node_tags.size());
  s.num_element = static_cast<int>(m.ele_tags.size());
  s.num_conn = static_cast<int>(m.connectivity.size());
  s.mesh = true;
  if (s.num_node == 0 && s.num_element == 0) return;  // OpenSees writes nothing then
  append(s.root, "Points", H5T_NATIVE_DOUBLE, m.points.data(), static_cast<hsize_t>(s.num_node));
  append(s.root, "Connectivity", H5T_NATIVE_INT, m.connectivity.data(), static_cast<hsize_t>(s.num_conn));
  append(s.root, "Offsets", H5T_NATIVE_INT, m.offsets.data(), static_cast<hsize_t>(m.offsets.size()));
  append(s.root, "Types", H5T_NATIVE_UCHAR, m.types.data(), static_cast<hsize_t>(s.num_element));
  // The tags are int64 in memory; HDF5 converts them to the file's type (int32 unless a tag passes it).
  append(s.point_data, "nodeTags", H5T_NATIVE_INT64, m.node_tags.data(), static_cast<hsize_t>(s.num_node));
  append(s.cell_data, "eleTags", H5T_NATIVE_INT64, m.ele_tags.data(), static_cast<hsize_t>(s.num_element));
  H5Fflush(s.file, H5F_SCOPE_GLOBAL);
}

void VtkhdfWriter::write_step(double time, const std::vector<const double*>& values) {
  auto& s = *impl_;
  // writeStep
  ++s.num_steps;
  {
    const hid_t a = H5Aopen(s.steps, "NSteps", H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_INT, &s.num_steps);
    H5Aclose(a);
  }
  // The mesh never changes, so every step points at offset 0 (current_*Offset).
  const int one = 1, zero = 0;
  append(s.steps, "NumberOfParts", H5T_NATIVE_INT, &one, 1);
  append(s.steps, "PointOffsets", H5T_NATIVE_INT, &zero, 1);
  append(s.steps, "PartOffsets", H5T_NATIVE_INT, &zero, 1);
  append(s.steps, "Values", H5T_NATIVE_DOUBLE, &time, 1);
  append(s.root, "NumberOfPoints", H5T_NATIVE_INT, &s.num_node, 1);
  append(s.root, "NumberOfCells", H5T_NATIVE_INT, &s.num_element, 1);
  append(s.root, "NumberOfConnectivityIds", H5T_NATIVE_INT, &s.num_conn, 1);
  append(s.steps, "CellOffsets", H5T_NATIVE_INT, &zero, 1);
  append(s.steps, "ConnectivityIdOffsets", H5T_NATIVE_INT, &zero, 1);
  append(s.point_offsets, "nodeTags", H5T_NATIVE_INT, &zero, 1);
  append(s.cell_offsets, "eleTags", H5T_NATIVE_INT, &zero, 1);
  // writeDisp, writeVel, writeAccel
  for (std::size_t f = 0; f < s.fields.size(); ++f) {
    append(s.point_data, s.fields[f].c_str(), H5T_NATIVE_DOUBLE, values[f], static_cast<hsize_t>(s.num_node));
    append(s.point_offsets, s.fields[f].c_str(), H5T_NATIVE_INT, &s.field_offset[f], 1);
    s.field_offset[f] += s.num_node;
  }
  // writeStrees3D6, writeStrain3D6
  for (std::size_t f = 0; f < s.cell_fields.size(); ++f) {
    append(s.cell_data, s.cell_fields[f].c_str(), H5T_NATIVE_DOUBLE, values[s.fields.size() + f],
           static_cast<hsize_t>(s.num_element));
    append(s.cell_offsets, s.cell_fields[f].c_str(), H5T_NATIVE_INT, &s.cell_offset[f], 1);
    s.cell_offset[f] += s.num_element;
  }
  H5Fflush(s.file, H5F_SCOPE_GLOBAL);
}

void VtkhdfWriter::write_mesh(const VtkhdfMeshBlock& m) {
  auto& s = *impl_;
  const auto& b = s.b;
  s.mesh = true;
  if (b.points == 0 && b.cells == 0) return;  // OpenSees writes nothing then
  const auto H = [](std::int64_t x) { return static_cast<hsize_t>(x); };
  write_rows(s.root, "Points", H5T_NATIVE_DOUBLE, m.points.data(), H(b.points), H(b.point_begin), H(b.point_count), s.dxpl);
  write_rows(s.root, "Connectivity", H5T_NATIVE_INT64, m.connectivity.data(), H(b.conn), H(b.conn_begin),
             H(b.conn_count), s.dxpl);
  write_rows(s.root, "Offsets", H5T_NATIVE_INT64, m.offsets.data(), H(b.cells + 1), H(b.cell_begin), m.offsets.size(),
             s.dxpl);
  write_rows(s.root, "Types", H5T_NATIVE_UCHAR, m.types.data(), H(b.cells), H(b.cell_begin), H(b.cell_count), s.dxpl);
  write_rows(s.point_data, "nodeTags", H5T_NATIVE_INT64, m.node_tags.data(), H(b.points), H(b.point_begin),
             H(b.point_count), s.dxpl);
  write_rows(s.cell_data, "eleTags", H5T_NATIVE_INT64, m.ele_tags.data(), H(b.cells), H(b.cell_begin), H(b.cell_count),
             s.dxpl);
  H5Fflush(s.file, H5F_SCOPE_GLOBAL);
}

void VtkhdfWriter::write_step_block(double time, const std::vector<const double*>& values) {
  auto& s = *impl_;
  const auto& b = s.b;
  ++s.num_steps;
  {
    const hid_t a = H5Aopen(s.steps, "NSteps", H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_INT, &s.num_steps);
    H5Aclose(a);
  }
  const auto n = static_cast<hsize_t>(s.num_steps), last = n - 1;
  const hsize_t mine = b.first ? 1 : 0;
  // Each step's counts and offsets, one row, by the first process (as write_step).
  const std::int64_t one = 1, zero = 0;
  const auto row = [&](hid_t g, const char* name, hid_t type, const void* v) { write_rows(g, name, type, v, n, last, mine, s.dxpl); };
  row(s.steps, "NumberOfParts", H5T_NATIVE_INT64, &one);
  row(s.steps, "PointOffsets", H5T_NATIVE_INT64, &zero);
  row(s.steps, "PartOffsets", H5T_NATIVE_INT64, &zero);
  row(s.steps, "Values", H5T_NATIVE_DOUBLE, &time);
  row(s.root, "NumberOfPoints", H5T_NATIVE_INT64, &b.points);
  row(s.root, "NumberOfCells", H5T_NATIVE_INT64, &b.cells);
  row(s.root, "NumberOfConnectivityIds", H5T_NATIVE_INT64, &b.conn);
  row(s.steps, "CellOffsets", H5T_NATIVE_INT64, &zero);
  row(s.steps, "ConnectivityIdOffsets", H5T_NATIVE_INT64, &zero);
  row(s.point_offsets, "nodeTags", H5T_NATIVE_INT64, &zero);
  row(s.cell_offsets, "eleTags", H5T_NATIVE_INT64, &zero);
  const auto P = static_cast<hsize_t>(b.points), C = static_cast<hsize_t>(b.cells);
  for (std::size_t f = 0; f < s.fields.size(); ++f) {
    write_rows(s.point_data, s.fields[f].c_str(), H5T_NATIVE_DOUBLE, values[f], n * P, last * P + static_cast<hsize_t>(b.point_begin),
               static_cast<hsize_t>(b.point_count), s.dxpl);
    row(s.point_offsets, s.fields[f].c_str(), H5T_NATIVE_INT64, &s.field_offset64[f]);
    s.field_offset64[f] += b.points;
  }
  for (std::size_t f = 0; f < s.cell_fields.size(); ++f) {
    write_rows(s.cell_data, s.cell_fields[f].c_str(), H5T_NATIVE_DOUBLE, values[s.fields.size() + f], n * C,
               last * C + static_cast<hsize_t>(b.cell_begin), static_cast<hsize_t>(b.cell_count), s.dxpl);
    row(s.cell_offsets, s.cell_fields[f].c_str(), H5T_NATIVE_INT64, &s.cell_offset64[f]);
    s.cell_offset64[f] += b.cells;
  }
  H5Fflush(s.file, H5F_SCOPE_GLOBAL);
}

void VtkhdfWriter::close() {
  if (!impl_ || impl_->file < 0) return;
  auto& s = *impl_;
  for (hid_t g : {s.point_offsets, s.cell_offsets, s.steps, s.point_data, s.cell_data, s.root})
    if (g >= 0) H5Gclose(g);
  if (s.dxpl != H5P_DEFAULT) H5Pclose(s.dxpl);
  s.dxpl = H5P_DEFAULT;
  H5Fclose(s.file);
  s.file = -1;
}

}  // namespace femorax::io
