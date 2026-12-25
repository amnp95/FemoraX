#pragma once

// Writer for OpenSees' VTKHDF recorder layout (SRC/recorder/VTKHDF_Recorder.cpp, OpenSees
// commit 955ceb0), so that femora.results and ParaView read FemoraX output unchanged.
//
// The file is a VTK HDF "UnstructuredGrid" (Version 2.3) with a static mesh and one entry per
// recorded step in /VTKHDF/Steps:
//
//   /VTKHDF                 attrs Version = [2, 3] (int32), Type = "UnstructuredGrid"
//     Points [n, 3] f64, Connectivity [c] i32, Offsets [m + 1] i32, Types [m] u8
//     NumberOfPoints, NumberOfCells, NumberOfConnectivityIds [steps] i32 (one per step)
//     PointData/  nodeTags [n] i32 (i64 when a tag passes int32), displacement / velocity / acceleration [steps * n, 3] f64
//     CellData/   eleTags [m] i32 (i64 likewise) and what is recorded, [steps * m, w] f64: stress3D6, strain3D6 (w = 6),
//                 force3D, localForce3D (12), shellForce8 (8)
//     Steps/      attr NSteps; Values [steps] f64 (the times); NumberOfParts, PartOffsets,
//                 PointOffsets [steps] i32; CellOffsets, ConnectivityIdOffsets [steps, 1] i32;
//                 PointDataOffsets/<field> [steps] i32 (row of each step's block; nodeTags: 0);
//                 CellDataOffsets/eleTags [steps] i32 (0), CellDataOffsets/<field> [steps]
//                 i32 (row of each step's block); FieldDataOffsets/, FieldDataSizes/
//
// Datasets are created empty with the same element types, chunk shapes and unlimited first
// dimension as OpenSees, and grow as OpenSees grows them. With single precision (a FemoraX
// option, not in OpenSees) the response datasets (PointData displacement / velocity /
// acceleration, CellData stress3D6 / strain3D6) are float32, each value the FP64 result
// rounded to nearest by HDF5's conversion; the mesh, the times and everything else stay as
// above. Computation is FP64 either way. The mesh is written by
// write_mesh() (OpenSees: on the recorder's first record() call), each recorded step by
// write_step(). Host code; not thread-safe: one thread owns a writer.
//
// Block mode (a run on several processes with parallel HDF5; docs/design.md, "Scale-out: each process its part"): one
// file written by every process at once, the same datasets in the same order as one process's file, each process
// writing its block of the rows of the points, the cells and the connectivity, and the first process the rows of each
// step's counts and offsets. The index datasets (Connectivity, Offsets, the steps' counts and offsets) are int64 (a
// whole model of a billion elements passes int32) and the chunks are a block's rows; the values are those of one
// process's file. Every call of a writer in block mode is collective.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace femorax::io {

struct VtkhdfMesh {
  std::vector<double> points;               // [n * 3]
  std::vector<std::int32_t> connectivity;   // point indices, element by element
  std::vector<std::int32_t> offsets;        // [m + 1], cumulative, starting at 0
  std::vector<std::uint8_t> types;          // [m], VTK cell types
  std::vector<std::int64_t> node_tags;      // [n]
  std::vector<std::int64_t> ele_tags;       // [m]
};

// The blocks of a file written by every process (block mode): the file's sizes and this process's rows.
struct VtkhdfBlocks {
  std::int64_t points = 0, point_begin = 0, point_count = 0;  // the points; this process's rows of them
  std::int64_t cells = 0, cell_begin = 0, cell_count = 0;     // the cells
  std::int64_t conn = 0, conn_begin = 0, conn_count = 0;      // the connectivity ids
  bool first = false;                                         // this process writes each step's counts and offsets
  // Set MPI-IO on the file access property list and collective transfers on a transfer property list
  // (parallel::hdf5_access, parallel::hdf5_collective): HDF5 identifiers, as int64.
  std::function<void(std::int64_t)> access, transfer;
};

// This process's rows of the mesh in block mode.
struct VtkhdfMeshBlock {
  std::vector<double> points;              // [point_count * 3]
  std::vector<std::int64_t> node_tags;     // [point_count]
  std::vector<std::int64_t> connectivity;  // [conn_count]: rows of the file's points
  std::vector<std::int64_t> offsets;       // [cell_count, and one more on the process of the last cell]: the file's
  std::vector<std::uint8_t> types;         // [cell_count]
  std::vector<std::int64_t> ele_tags;      // [cell_count]
};

// Whether any of the tags passes int32 (the file's nodeTags and eleTags are then int64).
bool vtkhdf_tags_need_int64(const std::vector<std::int64_t>& node_tags, const std::vector<std::int64_t>& ele_tags);

// VTK cell type of an 8-node hexahedron (VTK_HEXAHEDRON).
inline constexpr std::uint8_t kVtkHexahedron = 12;
// VTK cell types of the 4-node and the 10-node tetrahedron (VTK_TETRA, VTK_QUADRATIC_TETRA).
inline constexpr std::uint8_t kVtkTetra = 10;
inline constexpr std::uint8_t kVtkQuadraticTetra = 24;
// VTK cell type of a 2-node line (VTK_LINE): beams and trusses.
inline constexpr std::uint8_t kVtkLine = 3;
inline constexpr std::uint8_t kVtkTriangle = 5;
inline constexpr std::uint8_t kVtkQuad = 9;
// VTK cell type of a single point (VTK_VERTEX): a station of a recorder of nodes (schema 1.18).
inline constexpr std::uint8_t kVtkVertex = 1;

// The values per cell of an element response.
inline int cell_field_width(const std::string& name) {
  return name == "shellForce8" ? 8 : name == "force3D" || name == "localForce3D" ? 12 : 6;
}

class VtkhdfWriter {
 public:
  // Create (truncate) `file` with the empty layout. `fields` are the PointData names, in
  // the order write_step() receives them: any of "displacement", "velocity",
  // "acceleration"; `cell_fields` the CellData names (6 values per element): any of
  // "stress3D6", "strain3D6". Throws ModelError if the file cannot be created. `int64_tags`: the nodeTags and eleTags
  // datasets int64, for tags past int32 (schema 1.18; vtkhdf_tags_need_int64); otherwise int32, as OpenSees.
  VtkhdfWriter(const std::string& file, const std::vector<std::string>& fields,
               const std::vector<std::string>& cell_fields = {}, bool single_precision = false, bool int64_tags = false);
  // Block mode: every process creates the file with the same arguments.
  VtkhdfWriter(const std::string& file, const std::vector<std::string>& fields, const std::vector<std::string>& cell_fields,
               bool single_precision, const VtkhdfBlocks& blocks, bool int64_tags = false);
  ~VtkhdfWriter();
  VtkhdfWriter(const VtkhdfWriter&) = delete;
  VtkhdfWriter& operator=(const VtkhdfWriter&) = delete;

  void write_mesh(const VtkhdfMesh& mesh);
  // One recorded step: values[f] holds n * 3 doubles of field f (point-major), then one
  // pointer per cell field with m * cell_field_width doubles (cell-major).
  void write_step(double time, const std::vector<const double*>& values);
  // Block mode: this process's rows of the mesh; of each step (point fields: point_count * 3 values, then cell fields:
  // cell_count * cell_field_width).
  void write_mesh(const VtkhdfMeshBlock& mesh);
  void write_step_block(double time, const std::vector<const double*>& values);
  void close();

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace femorax::io
