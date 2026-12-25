#pragma once

// Recorders: Node (text) and VTKHDF, with OpenSees' recording rules and file layouts.
//
// Node (`recorder Node -file ... -time -dT ... -node ... -dof ... disp|vel|accel`;
// NodeRecorder.cpp, DataFileStream.cpp, commit 955ceb0):
//   record when dT == 0 or time - next >= -dT * 1e-5, then next = time + dT;
//   one line per record: [time] then every node's DOFs, `setprecision(precision)` values
//   separated by one space.
// VTKHDF (`recorder vtkhdf file -dT ... -rTolDt ... disp vel accel`; VTKHDF_Recorder.cpp):
//   the file is created when the recorder starts; the mesh (all nodes in tag order, all
//   elements in tag order, or the listed elements and their nodes) is written on the first
//   committed step; a step is recorded when dT == 0 or time - next >= -dT * rTolDt, then
//   next = time + dT. Layout: io/vtkhdf_writer.hpp.
//
// All data stays on the device. At a recording time one small kernel per due recorder
// gathers just the recorded values into a staging array, and only those ranges are copied
// asynchronously into pinned host memory (double-buffered). A separate host thread formats
// and writes every file (it also owns all HDF5 calls), so the device never waits for the
// disk. The host waits for the device only at recording times.

#include <Kokkos_Core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "compile/batches.hpp"
#include "exec/internal_force.hpp"
#include "io/model.hpp"
#include "io/vtkhdf_writer.hpp"
#include "exec/vtkhdf_blocks.hpp"
#include "parallel/comm.hpp"

namespace femorax::exec {

// The VTKHDF element (cell) responses: their index in InternalForce::element_output, their
// values per element and their dataset names. -1 for a node response.
inline int cell_response_index(const std::string& name) {
  if (name == "stress3D6") return 0;
  if (name == "strain3D6") return 1;
  if (name == "force3D") return 2;
  if (name == "localForce3D") return 3;
  if (name == "shellForce8") return 4;
  return -1;
}
inline const char* cell_response_name(int which) {
  constexpr const char* names[5] = {"stress3D6", "strain3D6", "force3D", "localForce3D", "shellForce8"};
  return names[which];
}
inline int cell_response_width(int which) { return io::cell_field_width(cell_response_name(which)); }

class Recorders {
 public:
  using Space = Kokkos::DefaultExecutionSpace;
  using Vec = Kokkos::View<double*, Space>;

  // single_precision: VTKHDF responses written as float32 (io/vtkhdf_writer.hpp).
  Recorders(const io::Model& model, const compile::Compiled& c, bool single_precision = false);
  // Bytes the constructor will allocate in the default memory space (the staging buffer and
  // the equation maps, and on host backends the two pinned buffers), without allocating.
  static std::int64_t device_bytes_estimate(const io::Model& model, const compile::Compiled& c);
  ~Recorders();
  Recorders(const Recorders&) = delete;
  Recorders& operator=(const Recorders&) = delete;

  // The source of element output (VTKHDF stress3D6 / strain3D6): its current u and
  // committed material state at each record. Needed before the first record if any
  // recorder has element output.
  void attach(InternalForce& force);

  // Start recording `name` (a process step). Returns false if there is no such recorder.
  bool activate(const std::string& name);
  // After a committed step at `time`: record every active recorder that is due.
  void record(double time, const Vec& disp, const Vec& vel, const Vec& accel);
  // Whether record(time, ...) would record anything (the same test, nothing changed): the time loops
  // fill the constrained nodes' values for the recorders only then.
  bool due(double time) const;
  // Write everything still pending and close the files. Rethrows a writer error.
  void finish();

  std::int64_t records_written() const { return records_; }
  // Doubles staged on the device per record, every recorder together (the pinned host buffers hold as many).
  std::int64_t staged_values() const { return static_cast<std::int64_t>(stage_.extent(0)); }
  // Several processes (docs/design.md, "Multi-node: the plan"): every process keeps the recorders' schedule (due()), one
  // writes the files.
  void set_writes(bool writes) { writes_ = writes; }
  // A multi-node run's pieces: each process gives the values it owns (its owned equations' columns, its elements'
  // output), gathered to the first process at each record; no process holds the whole model's vectors. Before attach().
  void set_pieces(const parallel::Comm* comm) { comm_ = comm; }

 private:
  enum class Kind { Node, Vtkhdf };
  struct Recorder {
    Kind kind = Kind::Node;
    std::string name, file;
    std::vector<io::NodeResponse> responses;  // Node: one; VTKHDF: in file order
    bool echo_time = false;
    double dT = 0.0, rtol = 1e-5, next = 0.0;
    int precision = 6;
    bool active = false, mesh_sent = false;
    std::int64_t columns = 0;               // values per response
    Kokkos::View<std::int32_t*, Space> eq;  // per column, -1 = fixed (value 0)
    std::int64_t stage_offset = 0;          // responses.size() * columns values
    std::shared_ptr<io::VtkhdfMesh> mesh;   // VTKHDF only
    std::vector<int> cell_responses;        // VTKHDF element output (cell_response_index)
    std::int64_t cells = 0;                 // elements of the mesh
    int selection = -1;                     // InternalForce::select_elements
    // A multi-node run: the columns this piece owns, the positions in the record it fills (from the recorder's first
    // value: its columns of each node response, its elements' rows of each cell response), and on the first process
    // every piece's positions, in rank order.
    std::vector<std::int64_t> piece_columns, piece_positions, first_positions;
    // A VTKHDF recorder of a multi-node run: its piece's own points and cells, the file written by every process
    // (exec/vtkhdf_blocks.hpp); its columns are this piece's owned components, its cells this piece's.
    std::shared_ptr<PieceVtkhdf> blocks;
    std::vector<io::Tag> local_cell_tags;
  };
  struct Job {
    enum class Type { Open, Mesh, Frame } type = Type::Frame;
    int recorder = 0;
    double time = 0.0;
    std::vector<double> values;
  };
  struct Pending {
    int slot;
    std::vector<std::pair<int, double>> due;  // (recorder, time)
  };

  // Where cell response k of a recorder starts after its node responses (in values), and the
  // recorder's whole size.
  static std::int64_t cell_offset(const Recorder& r, std::size_t k) {
    std::int64_t off = static_cast<std::int64_t>(r.responses.size()) * r.columns;
    for (std::size_t j = 0; j < k; ++j) off += r.cells * cell_response_width(r.cell_responses[j]);
    return off;
  }
  std::int64_t size_of(const Recorder& r) const { return cell_offset(r, r.cell_responses.size()); }
  void enqueue(std::vector<Job> jobs);
  void flush_pending();
  void writer_loop();
  // Each recorder's place in the staging (stage_offset) and the staging buffers, for the recorders' sizes now.
  void allocate_stage();
  void write(Job& job);

  std::vector<Recorder> recorders_;
  bool writes_ = true;
  const parallel::Comm* comm_ = nullptr;
  std::vector<double> piece_values_, first_values_;  // the element output on its way to the first process
  InternalForce* force_ = nullptr;
  Vec stage_;
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pinned_[2];
  int next_slot_ = 0;
  std::vector<Pending> pending_;
  std::atomic<std::int64_t> records_{0};

  // Owned by the writer thread once it runs.
  std::vector<std::unique_ptr<std::ofstream>> files_;
  std::vector<std::unique_ptr<io::VtkhdfWriter>> vtkhdf_;
  bool single_precision_ = false;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;
  bool stop_ = false;
  std::string error_;  // first writer error, reported by finish()
  std::thread writer_;
};

}  // namespace femorax::exec
