#pragma once
// A VTKHDF recorder of a run on several processes (docs/design.md, "Scale-out: each process its part"): one file, in
// the order of one process's file (points in ascending node tag, cells in ascending element tag or in the order of the
// recorder's element list), made without any process holding the whole model.
//
// Each piece gives its own cells and their nodes; their rows in the file are their ranks over every piece
// (parallel::distinct_ranks). The rows are split into contiguous blocks, one per writing process: every process when a
// record is large and HDF5 parallel (io::VtkhdfWriter's block mode), else the first, which writes one process's layout. At each record each
// piece sends the values it owns (its owned equations' components, its cells' output) to the process writing their
// rows; the lowest piece holding a node sends its coordinates once, with the mesh. Every call is collective.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "io/vtkhdf_writer.hpp"
#include "parallel/comm.hpp"

namespace femorax::exec {

class PieceVtkhdf {
 public:
  // This piece's part, known without the other processes: its point candidates (node tags, their coordinates: the
  // nodes of its cells, and for a whole-model recorder every node it holds), the components it owns (node tag, component
  // 0..2: every owned component of its nodes, in the caller's column order; setup() keeps those of the file's points),
  // its cells (keys: the element tag, or the position in the recorder's element list; tags, VTK types, nodes).
  struct Local {
    std::vector<std::int64_t> point_tags;
    std::vector<double> point_xyz;  // [points * 3]
    std::vector<std::int64_t> owned_tag;
    std::vector<std::int32_t> owned_comp;
    std::vector<std::int64_t> cell_keys;
    std::vector<std::int64_t> cell_tags;
    std::vector<std::uint8_t> cell_types;
    std::vector<std::int32_t> cell_start;      // [cells + 1] into cell_nodes
    std::vector<std::int64_t> cell_nodes;      // node tags, cell by cell
  };

  PieceVtkhdf(Local local, std::vector<int> cell_widths) : local_(std::move(local)), widths_(std::move(cell_widths)) {}

  // The collective part of the setup: ranks, blocks, the exchange plan and each writer's rows of the mesh.
  void setup(const parallel::Comm& comm);
  // After setup: the owned components kept (indices into Local::owned_tag as given), the columns a record passes.
  const std::vector<std::int32_t>& kept() const { return kept_; }
  // Create the file (every process; the writers open it).
  void open(const std::string& file, const std::vector<std::string>& fields, const std::vector<std::string>& cell_fields,
            bool single_precision);
  // A record: this piece's values (node responses: one value per owned component each; then each cell response: cells
  // x width), in the caller's order. The first call writes the mesh first. Returns whether this process wrote.
  bool record(double time, std::size_t node_responses, const std::vector<double>& values);
  void close();

 private:
  const parallel::Comm* comm_ = nullptr;
  Local local_;
  std::vector<int> widths_;
  int writers_ = 1;
  bool block_mode_ = false;  // every process writes (parallel HDF5, large records)
  std::int64_t points_ = 0, cells_ = 0;
  io::VtkhdfBlocks blocks_;  // this process's rows (when it writes)
  bool writes_ = false;
  bool int64_tags_ = false;  // a tag of the file passes int32: its nodeTags and eleTags are int64
  // The exchange: per destination, this piece's owned components and cells in sending order; per source, the positions
  // in this process's block (point rows * 3 + component; cell rows).
  std::vector<std::int32_t> kept_;
  std::vector<std::vector<std::int32_t>> send_comp_, send_cell_;
  std::vector<std::vector<std::int64_t>> recv_comp_pos_, recv_cell_row_;
  io::VtkhdfMeshBlock mesh_block_;  // block mode
  io::VtkhdfMesh mesh_;             // one writer
  std::unique_ptr<io::VtkhdfWriter> writer_;
  bool mesh_written_ = false;
  std::vector<std::vector<double>> fields_;  // this process's block of each field, per record
};

}  // namespace femorax::exec
