#include "exec/vtkhdf_blocks.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "io/h5.hpp"
#include "parallel/hdf5.hpp"
#include "parallel/ranks.hpp"

namespace femorax::exec {

namespace {
using Rows = std::vector<std::vector<std::int64_t>>;
using DRows = std::vector<std::vector<double>>;

// The largest record that one process writes, in MB. Writing together costs a round of collective calls for every small dataset
// of a record: 0.2 to 0.9 s a record of 1 MB on Vista's /scratch (NFS), whatever its size. FEMORAX_ONE_WRITER_MB sets
// another limit (0: always together, as the tests of the block mode ask).
double one_writer_mb() {
  const char* e = std::getenv("FEMORAX_ONE_WRITER_MB");
  return e ? std::atof(e) : 256.0;
}
}  // namespace

void PieceVtkhdf::setup(const parallel::Comm& comm) {
  comm_ = &comm;
  const int P = comm.size(), R = comm.rank();
  // The rows: ranks over every piece.
  std::vector<std::int64_t> point_row, cell_row;
  std::vector<char> point_first, cell_first;
  points_ = parallel::distinct_ranks(comm, local_.point_tags, point_row, point_first);
  cells_ = parallel::distinct_ranks(comm, local_.cell_keys, cell_row, cell_first);
  // Every process writes its rows when a record is large; a small one goes to the first process, which writes it alone (the same
  // on every process: the counts are the whole file's).
  double record_mb = 8.0e-6 * 9.0 * static_cast<double>(points_);  // up to three vectors a point
  for (const int w : widths_) record_mb += 8.0e-6 * w * static_cast<double>(cells_);
  block_mode_ = parallel::parallel_hdf5() && record_mb > one_writer_mb();
  writers_ = block_mode_ ? P : 1;
  writes_ = block_mode_ || R == 0;
  const int me = block_mode_ ? R : 0;  // this process's block (when it writes)

  std::unordered_map<std::int64_t, std::int64_t> row_of;
  for (std::size_t i = 0; i < local_.point_tags.size(); ++i) row_of[local_.point_tags[i]] = point_row[i];

  // The rows of the nodes whose components this piece owns. A node of a listed cell may be owned by a piece holding
  // none of the listed cells: such rows are looked up where the lowest piece holding the point published it (the
  // directory process of its tag); the components of nodes not in the file are dropped.
  const auto home = [P](std::int64_t tag) { return static_cast<std::size_t>(((tag % P) + P) % P); };
  std::unordered_map<std::int64_t, std::int64_t> looked_up;
  for (const auto t : local_.owned_tag)
    if (!row_of.count(t)) looked_up.emplace(t, -1);
  if (comm.max(looked_up.empty() ? 0.0 : 1.0) > 0.0) {
    Rows pub(static_cast<std::size_t>(P)), ask(static_cast<std::size_t>(P)), got_pub, got_ask, answer(static_cast<std::size_t>(P)), got_answer;
    for (std::size_t i = 0; i < local_.point_tags.size(); ++i)
      if (point_first[i]) pub[home(local_.point_tags[i])].insert(pub[home(local_.point_tags[i])].end(), {local_.point_tags[i], point_row[i]});
    for (const auto& [t, row] : looked_up) ask[home(t)].push_back(t);
    for (auto& a : ask) std::sort(a.begin(), a.end());  // a fixed order
    comm.all_to_all(pub, got_pub);
    comm.all_to_all(ask, got_ask);
    std::unordered_map<std::int64_t, std::int64_t> directory;
    for (const auto& g : got_pub)
      for (std::size_t t = 0; t + 1 < g.size(); t += 2) directory.emplace(g[t], g[t + 1]);
    for (int r = 0; r < P; ++r)
      for (const auto t : got_ask[static_cast<std::size_t>(r)]) {
        const auto it = directory.find(t);
        answer[static_cast<std::size_t>(r)].push_back(it == directory.end() ? -1 : it->second);
      }
    comm.all_to_all(answer, got_answer);
    for (int r = 0; r < P; ++r)
      for (std::size_t k = 0; k < ask[static_cast<std::size_t>(r)].size(); ++k)
        looked_up[ask[static_cast<std::size_t>(r)][k]] = got_answer[static_cast<std::size_t>(r)][k];
  }
  std::vector<std::int64_t> owned_row;
  kept_.clear();
  for (std::size_t j = 0; j < local_.owned_tag.size(); ++j) {
    const auto it = row_of.find(local_.owned_tag[j]);
    const std::int64_t row = it != row_of.end() ? it->second : looked_up.at(local_.owned_tag[j]);
    if (row < 0) continue;
    kept_.push_back(static_cast<std::int32_t>(j));
    owned_row.push_back(row);
  }

  // Contiguous blocks of rows, one per writer; the writer of a row and the row's place in its block.
  const auto begin = [&](std::int64_t n, int w) { return n * w / writers_; };
  const auto writer = [&](std::int64_t n, std::int64_t row) {
    int w = static_cast<int>(row * writers_ / std::max<std::int64_t>(n, 1));
    while (w + 1 < writers_ && begin(n, w + 1) <= row) ++w;
    while (w > 0 && begin(n, w) > row) --w;
    return w;
  };
  const auto process = [&](int w) { return block_mode_ ? w : 0; };
  blocks_ = io::VtkhdfBlocks{};
  blocks_.points = points_;
  blocks_.point_begin = begin(points_, me);
  blocks_.point_count = writes_ ? begin(points_, me + 1) - blocks_.point_begin : 0;
  blocks_.cells = cells_;
  blocks_.cell_begin = begin(cells_, me);
  blocks_.cell_count = writes_ ? begin(cells_, me + 1) - blocks_.cell_begin : 0;

  // The values' plan: each owned component and each cell to the writer of its row; the positions once.
  send_comp_.assign(static_cast<std::size_t>(P), {});
  send_cell_.assign(static_cast<std::size_t>(P), {});
  Rows comp_pos(static_cast<std::size_t>(P)), cell_pos(static_cast<std::size_t>(P));
  for (std::size_t j = 0; j < kept_.size(); ++j) {  // j: the record's column
    const std::int64_t row = owned_row[j];
    const int w = writer(points_, row);
    const auto to = static_cast<std::size_t>(process(w));
    send_comp_[to].push_back(static_cast<std::int32_t>(j));
    comp_pos[to].push_back((row - begin(points_, w)) * 3 + local_.owned_comp[static_cast<std::size_t>(kept_[j])]);
  }
  for (std::size_t e = 0; e < local_.cell_keys.size(); ++e) {
    const std::int64_t row = cell_row[e];
    const int w = writer(cells_, row);
    const auto to = static_cast<std::size_t>(process(w));
    send_cell_[to].push_back(static_cast<std::int32_t>(e));
    cell_pos[to].push_back(row - begin(cells_, w));
  }
  comm.all_to_all(comp_pos, recv_comp_pos_);
  comm.all_to_all(cell_pos, recv_cell_row_);

  // The mesh: each point's coordinates and tag from the lowest piece holding it, each cell from its piece.
  Rows mi(static_cast<std::size_t>(P)), ci(static_cast<std::size_t>(P));
  DRows md(static_cast<std::size_t>(P));
  for (std::size_t p = 0; p < local_.point_tags.size(); ++p) {
    if (!point_first[p]) continue;
    const int w = writer(points_, point_row[p]);
    const auto to = static_cast<std::size_t>(process(w));
    mi[to].insert(mi[to].end(), {point_row[p] - begin(points_, w), local_.point_tags[p]});
    md[to].insert(md[to].end(), local_.point_xyz.begin() + static_cast<std::ptrdiff_t>(3 * p),
                  local_.point_xyz.begin() + static_cast<std::ptrdiff_t>(3 * p + 3));
  }
  for (std::size_t e = 0; e < local_.cell_keys.size(); ++e) {
    const int w = writer(cells_, cell_row[e]);
    const auto to = static_cast<std::size_t>(process(w));
    const auto a = static_cast<std::size_t>(local_.cell_start[e]), b = static_cast<std::size_t>(local_.cell_start[e + 1]);
    ci[to].insert(ci[to].end(), {cell_row[e] - begin(cells_, w), local_.cell_tags[e], local_.cell_types[e],
                                 static_cast<std::int64_t>(b - a)});
    for (std::size_t k = a; k < b; ++k) ci[to].push_back(row_of.at(local_.cell_nodes[k]));
  }
  Rows gi, gc;
  DRows gd;
  comm.all_to_all(mi, gi);
  comm.all_to_all(md, gd);
  comm.all_to_all(ci, gc);
  // This writer's rows of the mesh.
  const auto np = static_cast<std::size_t>(blocks_.point_count), nc = static_cast<std::size_t>(blocks_.cell_count);
  std::vector<double> xyz(3 * np, 0.0);
  std::vector<std::int64_t> node_tags(np, 0), ele_tags(nc, 0);
  std::vector<std::uint8_t> types(nc, 0);
  std::vector<std::int64_t> count(nc + 1, 0);
  for (int r = 0; r < P; ++r) {
    const auto& a = gi[static_cast<std::size_t>(r)];
    const auto& d = gd[static_cast<std::size_t>(r)];
    for (std::size_t t = 0; 2 * t < a.size(); ++t) {
      const auto row = static_cast<std::size_t>(a[2 * t]);
      node_tags[row] = a[2 * t + 1];
      for (int k = 0; k < 3; ++k) xyz[3 * row + static_cast<std::size_t>(k)] = d[3 * t + static_cast<std::size_t>(k)];
    }
    const auto& c = gc[static_cast<std::size_t>(r)];
    for (std::size_t t = 0; t < c.size(); t += 4 + static_cast<std::size_t>(c[t + 3])) count[static_cast<std::size_t>(c[t]) + 1] = c[t + 3];
  }
  for (std::size_t i = 0; i < nc; ++i) count[i + 1] += count[i];
  std::vector<std::int64_t> conn(static_cast<std::size_t>(count[nc]), 0);
  for (int r = 0; r < P; ++r) {
    const auto& c = gc[static_cast<std::size_t>(r)];
    for (std::size_t t = 0; t < c.size();) {
      const auto row = static_cast<std::size_t>(c[t]);
      const auto n = static_cast<std::size_t>(c[t + 3]);
      ele_tags[row] = c[t + 1];
      types[row] = static_cast<std::uint8_t>(c[t + 2]);
      for (std::size_t k = 0; k < n; ++k) conn[static_cast<std::size_t>(count[row]) + k] = c[t + 4 + k];
      t += 4 + n;
    }
  }
  // The connectivity's rows of each writer: an exclusive scan of the writers' counts.
  const auto counts = comm.gather_all(static_cast<double>(count[nc]));
  std::int64_t conn_begin = 0, conn_total = 0;
  for (int r = 0; r < P; ++r) {
    if (r < R) conn_begin += static_cast<std::int64_t>(counts[static_cast<std::size_t>(r)]);
    conn_total += static_cast<std::int64_t>(counts[static_cast<std::size_t>(r)]);
  }
  blocks_.conn = conn_total;
  blocks_.conn_begin = conn_begin;
  blocks_.conn_count = count[nc];
  // The offsets of this writer's cells, and the final one on the last writer.
  const bool last = writes_ && me == writers_ - 1;
  std::vector<std::int64_t> offsets(nc + (last ? 1 : 0));
  for (std::size_t i = 0; i < offsets.size(); ++i) offsets[i] = conn_begin + count[i];
  // The tags' type in the file: int64 when any tag passes int32 (the same on every process: a collective create).
  int64_tags_ = comm.max(io::vtkhdf_tags_need_int64(node_tags, ele_tags) ? 1.0 : 0.0) > 0.0;
  if (block_mode_) {
    mesh_block_.points = std::move(xyz);
    mesh_block_.node_tags = std::move(node_tags);
    mesh_block_.connectivity = std::move(conn);
    mesh_block_.offsets = std::move(offsets);
    mesh_block_.types = std::move(types);
    mesh_block_.ele_tags = std::move(ele_tags);
  } else if (writes_) {
    // One writer: one process's layout (int32 indices).
    constexpr auto kMax = static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());
    if (points_ > kMax || conn_total > kMax)
      throw io::ModelError("VTKHDF recorder: " + std::to_string(points_) + " points and " + std::to_string(conn_total) +
                           " connectivity ids pass int32: a file this large needs a build with parallel HDF5");
    mesh_.points = std::move(xyz);
    mesh_.node_tags = std::move(node_tags);
    mesh_.types = std::move(types);
    mesh_.ele_tags = std::move(ele_tags);
    mesh_.connectivity.assign(conn.begin(), conn.end());
    mesh_.offsets.assign(offsets.begin(), offsets.end());
    if (mesh_.offsets.empty()) mesh_.offsets.push_back(0);
  }
}

void PieceVtkhdf::open(const std::string& file, const std::vector<std::string>& fields,
                       const std::vector<std::string>& cell_fields, bool single_precision) {
  const auto& comm = *comm_;
  if (block_mode_) {
    io::VtkhdfBlocks b = blocks_;
    b.first = comm.rank() == 0;
    b.access = [&comm](std::int64_t fapl) { parallel::hdf5_access(comm, fapl); };
    b.transfer = [](std::int64_t dxpl) { parallel::hdf5_collective(dxpl); };
    writer_ = std::make_unique<io::VtkhdfWriter>(file, fields, cell_fields, single_precision, b, int64_tags_);
  } else if (writes_) {
    writer_ = std::make_unique<io::VtkhdfWriter>(file, fields, cell_fields, single_precision, int64_tags_);
  }
  fields_.assign(fields.size() + cell_fields.size(), {});
}

bool PieceVtkhdf::record(double time, std::size_t node_responses, const std::vector<double>& values) {
  const auto& comm = *comm_;
  const int P = comm.size();
  if (!mesh_written_) {  // VTKHDF_Recorder::record: the mesh first
    if (block_mode_) writer_->write_mesh(mesh_block_);
    else if (writes_) writer_->write_mesh(mesh_);
    mesh_written_ = true;
  }
  const std::size_t owned = kept_.size(), cells = local_.cell_keys.size();
  DRows send(static_cast<std::size_t>(P)), got;
  for (int r = 0; r < P; ++r) {
    auto& s = send[static_cast<std::size_t>(r)];
    for (std::size_t k = 0; k < node_responses; ++k)
      for (const auto j : send_comp_[static_cast<std::size_t>(r)]) s.push_back(values[k * owned + static_cast<std::size_t>(j)]);
    std::size_t base = node_responses * owned;
    for (const int w : widths_) {
      for (const auto e : send_cell_[static_cast<std::size_t>(r)])
        for (int c = 0; c < w; ++c) s.push_back(values[base + static_cast<std::size_t>(e) * static_cast<std::size_t>(w) + static_cast<std::size_t>(c)]);
      base += cells * static_cast<std::size_t>(w);
    }
  }
  comm.all_to_all(send, got);
  if (!writes_) return false;
  const auto np = static_cast<std::size_t>(blocks_.point_count), nc = static_cast<std::size_t>(blocks_.cell_count);
  for (std::size_t k = 0; k < node_responses; ++k) fields_[k].assign(3 * np, 0.0);  // fixed DOFs: 0
  for (std::size_t k = 0; k < widths_.size(); ++k) fields_[node_responses + k].assign(nc * static_cast<std::size_t>(widths_[k]), 0.0);
  for (int r = 0; r < P; ++r) {
    const auto& g = got[static_cast<std::size_t>(r)];
    std::size_t t = 0;
    for (std::size_t k = 0; k < node_responses; ++k)
      for (const auto pos : recv_comp_pos_[static_cast<std::size_t>(r)]) fields_[k][static_cast<std::size_t>(pos)] = g[t++];
    for (std::size_t k = 0; k < widths_.size(); ++k) {
      const auto w = static_cast<std::size_t>(widths_[k]);
      for (const auto row : recv_cell_row_[static_cast<std::size_t>(r)])
        for (std::size_t c = 0; c < w; ++c) fields_[node_responses + k][static_cast<std::size_t>(row) * w + c] = g[t++];
    }
  }
  std::vector<const double*> ptrs;
  for (const auto& f : fields_) ptrs.push_back(f.data());
  if (block_mode_) writer_->write_step_block(time, ptrs);
  else writer_->write_step(time, ptrs);
  return comm.rank() == 0;
}

void PieceVtkhdf::close() {
  if (writer_) writer_->close();
  writer_.reset();
}

}  // namespace femorax::exec
