#include "exec/recorders.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "io/h5.hpp"

namespace femorax::exec {

namespace {

const char* vtkhdf_field(io::NodeResponse r) {
  switch (r) {
    case io::NodeResponse::Disp: return "displacement";
    case io::NodeResponse::Vel: return "velocity";
    case io::NodeResponse::Accel: break;
  }
  return "acceleration";
}

io::NodeResponse parse_response(const std::string& s) {
  if (s == "disp") return io::NodeResponse::Disp;
  if (s == "vel") return io::NodeResponse::Vel;
  return io::NodeResponse::Accel;  // the reader admits disp vel accel only
}

// The schema's path rule: `$pid` (the partition id of Femora's Tcl) is replaced by 0, since
// FemoraX writes one file per recorder whatever the number of processes.
std::string resolve_pid(std::string file) {
  for (std::size_t at = file.find("$pid"); at != std::string::npos; at = file.find("$pid", at + 1)) {
    file.replace(at, 4, "0");
  }
  return file;
}

void make_parent(const std::string& file) {
  const std::filesystem::path p(file);
  std::error_code ec;
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
}

// What a VTKHDF recorder records (schema 1.18): the whole model; an element list (its cells in list order, as OpenSees'
// -ele); a region, with or without a list (the union, its cells in ascending tag order, as the whole model's); or
// stations (nodes: one VTK_VERTEX cell a node, in list order, its eleTag the node's tag). Points are in ascending tag
// order in every case.
struct Selection {
  enum class Kind { Whole, List, Set, Nodes } kind = Kind::Whole;
  const std::vector<io::Tag>* list = nullptr;  // List: the elements; Nodes: the nodes
  std::unordered_set<io::Tag> set;             // Set: the region's elements and the listed ones
};

Selection selection_of(const io::Model& m, const io::VtkhdfRecorder& v) {
  Selection s;
  if (!v.nodes.empty()) {
    s.kind = Selection::Kind::Nodes;
    s.list = &v.nodes;
  } else if (!v.region.empty()) {
    const auto it = m.regions.find(v.region);
    if (it == m.regions.end()) throw io::ModelError("VTKHDF recorder: no region \"" + v.region + "\" in /regions");
    s.kind = Selection::Kind::Set;
    s.set.insert(it->second.begin(), it->second.end());
    s.set.insert(v.elements.begin(), v.elements.end());
  } else if (!v.elements.empty()) {
    s.kind = Selection::Kind::List;
    s.list = &v.elements;
  }
  return s;
}

// The VTK cell of an element type (OpenSees' vtktypes; its recorder has none for the TenNodeTetrahedron).
std::uint8_t vtk_type(io::ElementType t) {
  if (t == io::ElementType::FourNodeShell) return io::kVtkQuad;
  if (t == io::ElementType::ThreeNodeShell) return io::kVtkTriangle;
  if (io::is_member(t)) return io::kVtkLine;
  if (t == io::ElementType::FourNodeTetrahedron) return io::kVtkTetra;
  if (t == io::ElementType::TenNodeTetrahedron) return io::kVtkQuadraticTetra;
  return io::kVtkHexahedron;
}

// The element's node at place k of its VTK cell: VTK has the TenNodeTetrahedron's edge nodes 3-4 and 2-4 the other way
// round; every other type's order is VTK's.
int vtk_node(io::ElementType t, int k) { return t == io::ElementType::TenNodeTetrahedron && k >= 8 ? 17 - k : k; }

// VTKHDF_Recorder::writeMesh: points and cells, in OpenSees' domain order (tags ascending) or, for a list of elements,
// in list order with their nodes in ascending tag order; regions and stations as Selection says.
io::VtkhdfMesh build_mesh(const io::Model& m, const Selection& sel, std::vector<io::Tag>& point_nodes) {
  using Kind = Selection::Kind;
  std::unordered_map<io::Tag, std::size_t> node_row;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) node_row[m.nodes.tags[i]] = i;
  struct Ele {
    const io::Tag* conn;
    int nn;
    io::ElementType type;
  };
  std::map<io::Tag, Ele> all;
  if (sel.kind != Kind::Nodes)
    for (const auto& g : m.elements) {
      const int nn = io::node_count(g);
      // An element type without a VTK cell (EmbeddedNodeContact) is not in the file, as in OpenSees.
      if (g.type == io::ElementType::EmbeddedNodeContact || g.type == io::ElementType::NodeContact) continue;
      for (std::size_t e = 0; e < g.tags.size(); ++e) all[g.tags[e]] = {g.connectivity.data() + e * nn, nn, g.type};
    }
  std::vector<io::Tag> ele_tags;
  std::set<io::Tag> nodes;
  switch (sel.kind) {
    case Kind::Whole:
      for (const auto& [t, _] : all) ele_tags.push_back(t);
      point_nodes = m.nodes.tags;
      std::sort(point_nodes.begin(), point_nodes.end());
      break;
    case Kind::List:
      for (const auto t : *sel.list) {
        const auto it = all.find(t);
        if (it == all.end()) continue;  // OpenSees skips missing elements
        ele_tags.push_back(t);
        for (int k = 0; k < it->second.nn; ++k) nodes.insert(it->second.conn[k]);
      }
      point_nodes.assign(nodes.begin(), nodes.end());
      break;
    case Kind::Set:
      for (const auto& [t, e] : all) {
        if (!sel.set.count(t)) continue;
        ele_tags.push_back(t);
        for (int k = 0; k < e.nn; ++k) nodes.insert(e.conn[k]);
      }
      point_nodes.assign(nodes.begin(), nodes.end());
      break;
    case Kind::Nodes:  // a node the model does not hold is skipped (the reader refuses unknown nodes; a piece's model
                       // holds some of them only, for its memory estimate)
      for (const auto t : *sel.list)
        if (node_row.count(t)) nodes.insert(t);
      point_nodes.assign(nodes.begin(), nodes.end());
      break;
  }
  std::unordered_map<io::Tag, std::int32_t> point_of;
  io::VtkhdfMesh mesh;
  const std::size_t ndm = m.nodes.tags.empty() ? 3 : m.nodes.coords.size() / m.nodes.tags.size();
  for (std::size_t p = 0; p < point_nodes.size(); ++p) {
    point_of[point_nodes[p]] = static_cast<std::int32_t>(p);
    const std::size_t row = node_row.at(point_nodes[p]);
    for (std::size_t k = 0; k < 3; ++k) mesh.points.push_back(k < ndm ? m.nodes.coords[row * ndm + k] : 0.0);
  }
  mesh.offsets.push_back(0);
  if (sel.kind == Kind::Nodes) {
    for (const auto t : *sel.list) {
      if (!point_of.count(t)) continue;
      mesh.connectivity.push_back(point_of.at(t));
      mesh.offsets.push_back(static_cast<std::int32_t>(mesh.connectivity.size()));
      mesh.types.push_back(io::kVtkVertex);
      ele_tags.push_back(t);
    }
  } else {
    for (const auto t : ele_tags) {
      const auto& e = all.at(t);
      for (int k = 0; k < e.nn; ++k) mesh.connectivity.push_back(point_of.at(e.conn[vtk_node(e.type, k)]));
      mesh.offsets.push_back(static_cast<std::int32_t>(mesh.connectivity.size()));
      mesh.types.push_back(vtk_type(e.type));
    }
  }
  mesh.node_tags = point_nodes;
  mesh.ele_tags = ele_tags;
  return mesh;
}

// A multi-node run's VTKHDF recorder: this piece's part (exec/vtkhdf_blocks.hpp). Points: the piece's nodes for the
// whole model (every node is in some piece), the nodes of its cells otherwise; the components of the nodes it reports
// (the column rule of the constructor; the block recorder keeps those of the file's points); cells: its own elements
// (the whole model; a region: those in the piece's part of the region or in the list), keyed by the element tag, or its
// elements of a list keyed by the position in the list (the list's order); stations: a vertex cell for each listed node
// this piece reports (Subdomain::reports_node: exactly one piece), keyed by the position in the list.
PieceVtkhdf::Local piece_vtkhdf(const io::Model& m, const compile::Compiled& c, const Selection& sel) {
  using Kind = Selection::Kind;
  PieceVtkhdf::Local l;
  std::unordered_map<io::Tag, std::int64_t> position;
  if (sel.list)
    for (std::size_t i = 0; i < sel.list->size(); ++i) position.emplace((*sel.list)[i], static_cast<std::int64_t>(i));
  std::set<io::Tag> nodes;
  const auto& sd = c.subdomain;
  if (sel.kind == Kind::Nodes) {
    for (std::int32_t i = 0; i < c.dofs.num_nodes(); ++i) {
      const io::Tag n = c.dofs.node_tag[static_cast<std::size_t>(i)];
      const auto it = position.find(n);
      if (it == position.end() || !sd.reports_node[static_cast<std::size_t>(i)]) continue;
      l.cell_keys.push_back(it->second);
      l.cell_tags.push_back(n);
      l.cell_types.push_back(io::kVtkVertex);
      l.cell_start.push_back(static_cast<std::int32_t>(l.cell_nodes.size()));
      l.cell_nodes.push_back(n);
      nodes.insert(n);
    }
  } else {
    for (const auto& b : c.batches) {
      if (b.element == io::ElementType::EmbeddedNodeContact) continue;  // no VTK type, as in OpenSees
      const auto padded = b.tag.size();
      const std::uint8_t vtk = vtk_type(b.element);
      for (std::size_t e = 0; e < padded; ++e) {
        const io::Tag tag = b.tag[e];
        if (tag < 0) continue;
        std::int64_t key = tag;
        if (sel.kind == Kind::List) {
          const auto it = position.find(tag);
          if (it == position.end()) continue;
          key = it->second;
        } else if (sel.kind == Kind::Set && !sel.set.count(tag)) {
          continue;
        }
        l.cell_keys.push_back(key);
        l.cell_tags.push_back(tag);
        l.cell_types.push_back(vtk);
        l.cell_start.push_back(static_cast<std::int32_t>(l.cell_nodes.size()));
        for (int a = 0; a < b.nnode; ++a) {
          const io::Tag n = c.dofs.node_tag[static_cast<std::size_t>(b.node[static_cast<std::size_t>(vtk_node(b.element, a)) * padded + e])];
          l.cell_nodes.push_back(n);
          if (sel.kind != Kind::Whole) nodes.insert(n);
        }
      }
    }
  }
  l.cell_start.push_back(static_cast<std::int32_t>(l.cell_nodes.size()));
  if (sel.kind == Kind::Whole) nodes.insert(c.dofs.node_tag.begin(), c.dofs.node_tag.end());
  std::unordered_map<io::Tag, std::size_t> row;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) row[m.nodes.tags[i]] = i;
  const std::size_t ndm = m.nodes.tags.empty() ? 3 : m.nodes.coords.size() / m.nodes.tags.size();
  for (const auto n : nodes) {
    l.point_tags.push_back(n);
    const std::size_t r = row.at(n);
    for (std::size_t k = 0; k < 3; ++k) l.point_xyz.push_back(k < ndm ? m.nodes.coords[r * ndm + k] : 0.0);
  }
  // Components 0..2 of the nodes this piece reports (the constructor's column rule); stations: of its own stations only
  // (a station's cell is written by the piece reporting its node, so no other piece needs its row).
  for (std::int32_t i = 0; i < c.dofs.num_nodes(); ++i) {
    if (!sd.reports_node[static_cast<std::size_t>(i)]) continue;
    if (sel.kind == Kind::Nodes && !nodes.count(c.dofs.node_tag[static_cast<std::size_t>(i)])) continue;
    for (int k = 0; k < 3 && k < c.dofs.ndf[static_cast<std::size_t>(i)]; ++k) {
      if (c.dofs.equation(i, k) < 0) continue;
      l.owned_tag.push_back(c.dofs.node_tag[static_cast<std::size_t>(i)]);
      l.owned_comp.push_back(k);
    }
  }
  return l;
}

}  // namespace

std::int64_t Recorders::device_bytes_estimate(const io::Model& m, const compile::Compiled& c) {
  (void)c;
  std::int64_t values = 0, columns = 0;
  for (const auto& rec : m.recorders) {
    if (const auto* nr = std::get_if<io::NodeRecorder>(&rec.data)) {
      const auto n = static_cast<std::int64_t>(nr->nodes.size() * nr->dofs.size());
      columns += n;
      values += n;
    } else if (const auto* vr = std::get_if<io::VtkhdfRecorder>(&rec.data)) {
      std::vector<io::Tag> point_nodes;
      const io::VtkhdfMesh mesh = build_mesh(m, selection_of(m, *vr), point_nodes);
      const auto cols = static_cast<std::int64_t>(point_nodes.size()) * 3;
      std::int64_t node_resp = 0, cell_values = 0;
      for (const auto& s : vr->responses) {
        const int which = cell_response_index(s);
        if (which < 0) node_resp += 1;
        else cell_values += cell_response_width(which);
      }
      columns += cols;
      values += node_resp * cols + cell_values * static_cast<std::int64_t>(mesh.ele_tags.size());
    }
  }
  constexpr bool host = std::is_same_v<Space::memory_space, Kokkos::HostSpace>;
  return values * 8 + columns * 4 + (host ? 2 * values * 8 : 0);
}

Recorders::Recorders(const io::Model& m, const compile::Compiled& c, bool single_precision)
    : single_precision_(single_precision) {
  std::unordered_map<io::Tag, std::int32_t> internal;
  for (std::int32_t i = 0; i < c.dofs.num_nodes(); ++i) internal[c.dofs.node_tag[i]] = i;
  // A multi-node run's piece (docs/design.md, "Multi-node: the plan"): a column is this piece's when its node is here and
  // this piece is the lowest one holding it (Subdomain::reports_node); its other columns read 0 here and come from that
  // piece (attach, record). A fixed DOF is 0 everywhere.
  const auto& sd = c.subdomain;
  const bool piece = sd.count > 1;
  const auto column = [&](io::Tag tag, int d) -> std::int32_t {
    const auto it = internal.find(tag);
    if (it == internal.end()) {
      if (piece) return -1;
      throw io::ModelError("recorder: node " + std::to_string(tag) + " is not in the model");
    }
    const std::int32_t n = it->second;
    if (d >= c.dofs.ndf[static_cast<std::size_t>(n)]) return -1;
    const std::int32_t q = c.dofs.equation(n, d);
    if (!piece || q < 0 || sd.reports_node[static_cast<std::size_t>(n)]) return q;
    return -1;
  };
  auto upload = [](const std::vector<std::int32_t>& h) {
    Kokkos::View<std::int32_t*, Space> d("recorder_eq", h.size());
    auto hm = Kokkos::create_mirror_view(d);
    for (std::size_t i = 0; i < h.size(); ++i) hm(i) = h[i];
    Kokkos::deep_copy(d, hm);
    return d;
  };
  std::int64_t offset = 0;
  for (const auto& rec : m.recorders) {
    Recorder r;
    r.name = rec.name;
    std::vector<std::int32_t> eq;
    if (const auto* nr = std::get_if<io::NodeRecorder>(&rec.data)) {
      r.kind = Kind::Node;
      r.file = resolve_pid(nr->file);
      r.responses = {nr->response};
      r.echo_time = nr->time;
      r.dT = nr->dT.value_or(0.0);
      r.precision = nr->precision;
      for (const auto tag : nr->nodes)
        for (const auto d : nr->dofs) eq.push_back(column(tag, d - 1));
    } else if (const auto* vr = std::get_if<io::VtkhdfRecorder>(&rec.data)) {
      r.kind = Kind::Vtkhdf;
      r.file = resolve_pid(vr->file);
      for (const auto& s : vr->responses) {
        if (const int which = cell_response_index(s); which >= 0) r.cell_responses.push_back(which);
        else r.responses.push_back(parse_response(s));
      }
      r.dT = vr->dT.value_or(0.0);
      r.rtol = std::max(0.0, vr->rTolDt.value_or(1e-5));
      if (piece) {  // this piece's points and cells; the rows over every piece in attach()
        PieceVtkhdf::Local local = piece_vtkhdf(m, c, selection_of(m, *vr));
        for (std::size_t j = 0; j < local.owned_tag.size(); ++j)
          eq.push_back(column(local.owned_tag[j], local.owned_comp[j]));
        r.local_cell_tags = local.cell_tags;
        r.cells = static_cast<std::int64_t>(local.cell_tags.size());
        std::vector<int> widths;
        for (const int which : r.cell_responses) widths.push_back(cell_response_width(which));
        r.blocks = std::make_shared<PieceVtkhdf>(std::move(local), std::move(widths));
        r.columns = static_cast<std::int64_t>(eq.size());
        r.eq = upload(eq);
        r.stage_offset = offset;
        offset += size_of(r);
        recorders_.push_back(std::move(r));
        continue;
      }
      std::vector<io::Tag> point_nodes;
      r.mesh = std::make_shared<io::VtkhdfMesh>(build_mesh(m, selection_of(m, *vr), point_nodes));
      r.cells = static_cast<std::int64_t>(r.mesh->ele_tags.size());
      // Node::getDisp() components 0..2 of each point (OpenSees reads up to the node's ndm).
      for (const auto tag : point_nodes)
        for (int k = 0; k < 3; ++k) eq.push_back(column(tag, k));
    } else {
      continue;
    }
    r.columns = static_cast<std::int64_t>(eq.size());
    if (piece)
      for (std::int64_t j = 0; j < r.columns; ++j)
        if (eq[static_cast<std::size_t>(j)] >= 0) r.piece_columns.push_back(j);
    r.eq = upload(eq);
    r.stage_offset = offset;
    offset += size_of(r);
    recorders_.push_back(std::move(r));
  }
  // A piece's VTKHDF recorder knows its file's points only in attach(): the staging is laid out there.
  if (std::none_of(recorders_.begin(), recorders_.end(), [](const Recorder& r) { return r.blocks != nullptr; }))
    allocate_stage();
  files_.resize(recorders_.size());
  vtkhdf_.resize(recorders_.size());
  writer_ = std::thread([this] { writer_loop(); });
}

Recorders::~Recorders() {
  try {
    finish();
  } catch (...) {
  }
}

void Recorders::allocate_stage() {
  std::int64_t offset = 0;
  for (auto& r : recorders_) {
    r.stage_offset = offset;
    offset += size_of(r);
  }
  stage_ = Vec("recorder_stage", static_cast<std::size_t>(offset));
  for (auto& p : pinned_)
    p = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>("recorder_pinned", static_cast<std::size_t>(offset));
}

void Recorders::attach(InternalForce& force) {
  force_ = &force;
  bool blocks = false;
  for (auto& r : recorders_) {
    if (r.blocks) {  // every process: the rows over every piece, the exchange plan, the mesh's blocks
      if (!comm_) throw io::ModelError("recorder " + r.name + ": a piece's VTKHDF recorder without its processes");
      if (!r.cell_responses.empty()) r.selection = force.select_elements(r.local_cell_tags);
      r.blocks->setup(*comm_);
      // Only the components of the file's points are gathered (an element list's recorder: not every owned node).
      const auto& kept = r.blocks->kept();
      if (static_cast<std::int64_t>(kept.size()) != r.columns) {
        auto all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.eq);
        Kokkos::View<std::int32_t*, Space> eq("recorder_eq", kept.size());
        auto h = Kokkos::create_mirror_view(eq);
        for (std::size_t j = 0; j < kept.size(); ++j) h(j) = all(static_cast<std::size_t>(kept[j]));
        Kokkos::deep_copy(eq, h);
        r.eq = eq;
        r.columns = static_cast<std::int64_t>(kept.size());
      }
      blocks = true;
      continue;
    }
    if (!r.cell_responses.empty()) r.selection = force.select_elements(r.mesh->ele_tags, comm_ != nullptr);
    if (!comm_) continue;
    // A multi-node run: the positions in the record this piece fills (its columns of every node response, its elements'
    // rows of every cell response), to the first process once; each value comes from one piece.
    r.piece_positions.clear();
    for (std::size_t k = 0; k < r.responses.size(); ++k)
      for (const auto j : r.piece_columns) r.piece_positions.push_back(static_cast<std::int64_t>(k) * r.columns + j);
    if (!r.cell_responses.empty()) {
      const auto& rows = force.selected_rows(r.selection);
      for (std::size_t k = 0; k < r.cell_responses.size(); ++k) {
        const std::int64_t w = cell_response_width(r.cell_responses[k]);
        const std::int64_t base = cell_offset(r, k);
        for (const auto row : rows)
          for (std::int64_t c = 0; c < w; ++c) r.piece_positions.push_back(base + row * w + c);
      }
    }
    comm_->gather_to_first(r.piece_positions, r.first_positions);
  }
  // The staging for the columns each piece's VTKHDF recorder keeps (a region, a list or stations: its file's points
  // only, not every node the piece reports), before anything is recorded.
  if (blocks) allocate_stage();
}

bool Recorders::activate(const std::string& name) {
  for (std::size_t i = 0; i < recorders_.size(); ++i) {
    auto& r = recorders_[i];
    if (r.name != name) continue;
    r.active = true;
    if (r.blocks) {  // every process, now (collective)
      if (comm_->rank() == 0) make_parent(r.file);
      comm_->barrier();
      std::vector<std::string> fields, cells;
      for (const auto resp : r.responses) fields.emplace_back(vtkhdf_field(resp));
      for (const int c : r.cell_responses) cells.emplace_back(cell_response_name(c));
      r.blocks->open(r.file, fields, cells, single_precision_);
      return true;
    }
    if (!writes_) return true;
    std::vector<Job> jobs(1);
    jobs[0].type = Job::Type::Open;
    jobs[0].recorder = static_cast<int>(i);
    enqueue(std::move(jobs));
    return true;
  }
  return false;
}

bool Recorders::due(double time) const {
  for (const auto& r : recorders_)
    if (r.active && (r.dT == 0.0 || time - r.next >= -r.dT * r.rtol)) return true;
  return false;
}

void Recorders::record(double time, const Vec& disp, const Vec& vel, const Vec& accel) {
  std::vector<std::pair<int, double>> due;
  std::vector<Job> meshes;
  for (std::size_t i = 0; i < recorders_.size(); ++i) {
    auto& r = recorders_[i];
    if (!r.active) continue;
    if (r.kind == Kind::Vtkhdf && !r.blocks && !r.mesh_sent) {  // VTKHDF_Recorder::record: writeMesh first
      r.mesh_sent = true;
      Job j;
      j.type = Job::Type::Mesh;
      j.recorder = static_cast<int>(i);
      meshes.push_back(std::move(j));
    }
    if (r.dT == 0.0 || time - r.next >= -r.dT * r.rtol) {
      if (r.dT != 0.0) r.next = time + r.dT;
      due.emplace_back(static_cast<int>(i), time);
    }
  }
  if (writes_ && !meshes.empty()) enqueue(std::move(meshes));
  if (due.empty()) return;
  // A process that does not write still gives its elements' output on a multi-node run's piece (comm_); otherwise it
  // has nothing to do.
  if (!writes_ && !comm_) return;

  // The previous record's copy is complete once the device reaches this point; hand it to
  // the writer before reusing a pinned buffer.
  if (writes_ && pending_.size() >= 2) flush_pending();

  const int slot = next_slot_;
  next_slot_ ^= 1;
  const auto stage = stage_;
  for (const auto& [i, t] : due) {
    const auto& r = recorders_[i];
    const auto eq = r.eq;
    for (std::size_t k = 0; k < r.responses.size(); ++k) {
      const Vec src = r.responses[k] == io::NodeResponse::Disp ? disp
                      : r.responses[k] == io::NodeResponse::Vel ? vel
                                                                : accel;
      const std::int64_t off = r.stage_offset + static_cast<std::int64_t>(k) * r.columns;
      Kokkos::parallel_for(
          "recorder_gather", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, r.columns),
          KOKKOS_LAMBDA(const std::int64_t j) {
            const std::int32_t q = eq(j);
            stage(off + j) = q >= 0 ? src(q) : 0.0;  // fixed DOFs: 0
          });
    }
    const std::pair<std::int64_t, std::int64_t> cells{r.stage_offset + cell_offset(r, 0), r.stage_offset + size_of(r)};
    if (comm_ && cells.second > cells.first) Kokkos::deep_copy(Kokkos::subview(stage_, cells), 0.0);
    for (std::size_t k = 0; k < r.cell_responses.size(); ++k) {
      if (!force_ || r.selection < 0) throw io::ModelError("recorder " + r.name + ": element output without a source");
      const std::int64_t off = r.stage_offset + cell_offset(r, k);
      force_->element_output(r.selection, r.cell_responses[k], stage, off);
    }
    if (r.blocks) {  // each value from the piece that owns it, to the process writing its row (collective, now)
      const std::pair<std::int64_t, std::int64_t> all{r.stage_offset, r.stage_offset + size_of(r)};
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(stage_, all));
      piece_values_.assign(h.data(), h.data() + h.extent(0));
      if (r.blocks->record(t, r.responses.size(), piece_values_)) ++records_;
      continue;
    }
    if (comm_) {  // each value from the piece that owns it, to the first process
      const std::pair<std::int64_t, std::int64_t> all{r.stage_offset, r.stage_offset + size_of(r)};
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(stage_, all));
      piece_values_.clear();
      for (const auto p : r.piece_positions) piece_values_.push_back(h(static_cast<std::size_t>(p)));
      comm_->gather_to_first(piece_values_, first_values_);
      if (writes_) {
        for (std::size_t j = 0; j < first_values_.size(); ++j) h(static_cast<std::size_t>(r.first_positions[j])) = first_values_[j];
        Kokkos::deep_copy(Kokkos::subview(stage_, all), h);
      }
    }
    if (!writes_) continue;
    const std::pair<std::int64_t, std::int64_t> range{r.stage_offset, r.stage_offset + size_of(r)};
    // Asynchronous on device backends: only this recorder's values cross to the host.
    Kokkos::deep_copy(Space(), Kokkos::subview(pinned_[slot], range), Kokkos::subview(stage_, range));
  }
  // The recorders written by every process are done; the others go to the writer thread.
  std::erase_if(due, [&](const std::pair<int, double>& d) { return static_cast<bool>(recorders_[static_cast<std::size_t>(d.first)].blocks); });
  if (writes_ && !due.empty()) pending_.push_back({slot, due});
  else next_slot_ ^= 1;  // nothing pending: the slot stays free
}

void Recorders::enqueue(std::vector<Job> jobs) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // A recorder that could not be opened or written stops the run at the next record, not at its end.
    if (!error_.empty()) throw io::ModelError("recorder: " + error_);
    for (auto& j : jobs) jobs_.push_back(std::move(j));
  }
  cv_.notify_one();
}

void Recorders::flush_pending() {
  Kokkos::fence("recorder copies");
  std::vector<Job> jobs;
  for (const auto& p : pending_) {
    const auto& buf = pinned_[p.slot];
    for (const auto& [i, t] : p.due) {
      const auto& r = recorders_[i];
      Job j;
      j.recorder = i;
      j.time = t;
      j.values.assign(buf.data() + r.stage_offset, buf.data() + r.stage_offset + size_of(r));
      jobs.push_back(std::move(j));
    }
  }
  pending_.clear();
  enqueue(std::move(jobs));
}

void Recorders::write(Job& job) {
  const auto& r = recorders_[job.recorder];
  const auto i = static_cast<std::size_t>(job.recorder);
  if (job.type == Job::Type::Open) {
    make_parent(r.file);
    if (r.kind == Kind::Node) {
      files_[i] = std::make_unique<std::ofstream>(r.file, std::ios::trunc);
      if (!*files_[i]) throw io::ModelError("cannot open recorder file " + r.file);
    } else {
      std::vector<std::string> fields, cells;
      for (const auto resp : r.responses) fields.emplace_back(vtkhdf_field(resp));
      for (const int c : r.cell_responses) cells.emplace_back(cell_response_name(c));
      vtkhdf_[i] = std::make_unique<io::VtkhdfWriter>(r.file, fields, cells, single_precision_,
                                                      io::vtkhdf_tags_need_int64(r.mesh->node_tags, r.mesh->ele_tags));
    }
    return;
  }
  // A recorder whose file could not be opened has its error recorded already: its later jobs are dropped.
  if (r.kind == Kind::Node ? !files_[i] : !vtkhdf_[i]) return;
  if (job.type == Job::Type::Mesh) {
    vtkhdf_[i]->write_mesh(*r.mesh);
    return;
  }
  if (r.kind == Kind::Vtkhdf) {
    std::vector<const double*> fields;
    for (std::size_t k = 0; k < r.responses.size(); ++k)
      fields.push_back(job.values.data() + static_cast<std::int64_t>(k) * r.columns);
    for (std::size_t k = 0; k < r.cell_responses.size(); ++k)
      fields.push_back(job.values.data() + cell_offset(r, k));
    vtkhdf_[i]->write_step(job.time, fields);
    ++records_;
    return;
  }
  auto& out = *files_[i];
  char buf[64];
  std::string s;
  // DataFileStream: std::setprecision(p) in default float format = printf %.{p}g.
  if (r.echo_time) {
    std::snprintf(buf, sizeof(buf), "%.*g", r.precision, job.time);
    s += buf;
  }
  for (std::size_t k = 0; k < job.values.size(); ++k) {
    std::snprintf(buf, sizeof(buf), "%.*g", r.precision, job.values[k]);
    if (!s.empty()) s += ' ';
    s += buf;
  }
  s += '\n';
  out << s;
  ++records_;
}

void Recorders::writer_loop() {
  for (;;) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) break;  // stop_ and nothing left
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    try {
      write(job);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (error_.empty()) error_ = e.what();
    }
  }
  for (auto& f : files_)
    if (f) f->close();
  for (auto& v : vtkhdf_)
    if (v) v->close();
}

void Recorders::finish() {
  for (auto& r : recorders_)
    if (r.blocks) r.blocks->close();  // every process (collective)
  if (!writer_.joinable()) return;
  if (!pending_.empty()) flush_pending();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_one();
  writer_.join();
  if (!error_.empty()) throw io::ModelError("recorder: " + error_);
}

}  // namespace femorax::exec
