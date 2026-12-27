#include "io/model_reader.hpp"

#include <algorithm>
#include <charconv>
#include <array>
#include <cmath>

#include <sys/stat.h>
#if defined(_WIN32) && !defined(S_ISREG)  // MSVC's <sys/stat.h> has the flags, not the macro
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/four_node_tetrahedron.hpp"
#include "physics/elements/ten_node_tetrahedron.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/transformations/crd_transf_3d.hpp"

namespace femorax::io {

// ---------------------------------------------------------------------------
// Enum names
// ---------------------------------------------------------------------------
const char* to_string(ElementType t) {
  switch (t) {
    case ElementType::StdBrick: return "stdBrick";
    case ElementType::SSPbrick: return "SSPbrick";
    case ElementType::DispBeamColumn: return "dispBeamColumn";
    case ElementType::ForceBeamColumn: return "forceBeamColumn";
    case ElementType::TrussSection: return "trussSection";
    case ElementType::PileSpring: return "pileSpring";
    case ElementType::PML: return "PML";
    case ElementType::EmbeddedNodeContact: return "EmbeddedNodeContact";
    case ElementType::FourNodeTetrahedron: return "FourNodeTetrahedron";
    case ElementType::TenNodeTetrahedron: return "TenNodeTetrahedron";
    case ElementType::FourNodeShell: return "FourNodeShell";
    case ElementType::ThreeNodeShell: return "ThreeNodeShell";
    case ElementType::Cable: return "Cable";
    case ElementType::Link: return "Link";
    case ElementType::NodeContact: return "NodeContact";
  }
  return "?";
}

const char* material_type_name(const NDMaterial& m) {
  if (std::holds_alternative<ElasticIsotropicData>(m.data)) return "ElasticIsotropic";
  if (std::holds_alternative<PressureDependMultiYieldData>(m.data)) return "PressureDependMultiYield";
  if (std::holds_alternative<ElasticSection3dData>(m.data)) return "ElasticSection3d";
  if (std::holds_alternative<FiberSection3dData>(m.data)) return "FiberSection3d";
  if (std::holds_alternative<AggregatorSectionData>(m.data)) return "SectionAggregator";
  if (std::holds_alternative<ParallelSectionData>(m.data)) return "ParallelSection";
  if (std::holds_alternative<NoMaterialData>(m.data)) return "None";
  if (std::holds_alternative<DruckerPragerData>(m.data)) return "DruckerPrager";
  if (std::holds_alternative<J2CyclicBoundingSurfaceData>(m.data)) return "J2CyclicBoundingSurface";
  if (std::holds_alternative<PressureDependMultiYield02Data>(m.data)) return "PressureDependMultiYield02";
  if (std::holds_alternative<PressureDependMultiYield03Data>(m.data)) return "PressureDependMultiYield03";
  if (std::holds_alternative<ManzariDafaliasData>(m.data)) return "ManzariDafalias";
  if (std::holds_alternative<ElasticShellSectionData>(m.data)) return "ElasticShellSection";
  if (std::holds_alternative<LayeredShellSectionData>(m.data)) return "LayeredShellSection";
  return "PressureIndependMultiYield";
}

bool is_shell_section(const NDMaterial& m) {
  return std::holds_alternative<ElasticShellSectionData>(m.data) || std::holds_alternative<LayeredShellSectionData>(m.data);
}

bool is_section(const NDMaterial& m) {
  return std::holds_alternative<ElasticSection3dData>(m.data) || std::holds_alternative<FiberSection3dData>(m.data) ||
         std::holds_alternative<AggregatorSectionData>(m.data) || std::holds_alternative<ParallelSectionData>(m.data) ||
         is_shell_section(m);
}

int initial_material_stage(const NDMaterial& m) {
  return std::holds_alternative<DruckerPragerData>(m.data) || std::holds_alternative<J2CyclicBoundingSurfaceData>(m.data) ||
                 std::holds_alternative<ManzariDafaliasData>(m.data)
             ? 1
             : 0;
}

bool has_material_stage(const NDMaterial& m) {
  return std::holds_alternative<PressureDependMultiYieldData>(m.data) ||
         std::holds_alternative<PressureIndependMultiYieldData>(m.data) ||
         std::holds_alternative<DruckerPragerData>(m.data) || std::holds_alternative<J2CyclicBoundingSurfaceData>(m.data) ||
         std::holds_alternative<PressureDependMultiYield02Data>(m.data) ||
         std::holds_alternative<PressureDependMultiYield03Data>(m.data) || std::holds_alternative<ManzariDafaliasData>(m.data);
}

int node_count(ElementType t) {
  switch (t) {
    case ElementType::StdBrick:
    case ElementType::SSPbrick:
    case ElementType::PML: return 8;
    case ElementType::DispBeamColumn:
    case ElementType::ForceBeamColumn:
    case ElementType::TrussSection:
    case ElementType::Cable:
    case ElementType::Link:
    case ElementType::NodeContact: return 2;
    case ElementType::PileSpring: return 2 * kPileSpringNodes;
    case ElementType::EmbeddedNodeContact: return 5;
    case ElementType::FourNodeTetrahedron:
    case ElementType::FourNodeShell: return 4;
    case ElementType::ThreeNodeShell: return 3;
    case ElementType::TenNodeTetrahedron: return 10;
  }
  return 0;
}

std::array<double, 9> link_axes(const ElementGroup& g) {
  using V = std::array<double, 3>;
  const auto cross = [](const V& a, const V& b) {
    return V{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };
  const auto size = [](const V& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); };
  const V x = g.link.x, z = cross(x, g.link.y), y = cross(z, x);
  const double nx = size(x), nz = size(z);
  if (!(nx > 0.0) || !(nz > 1e-9 * nx * size(g.link.y)) || !std::isfinite(nz))
    throw ModelError("link group " + g.id + ": its axes x and y are zero or parallel");
  std::array<double, 9> T{};
  const std::array<std::pair<V, double>, 3> rows{{{x, nx}, {y, size(y)}, {z, nz}}};
  for (std::size_t r = 0; r < 3; ++r)
    for (std::size_t i = 0; i < 3; ++i) T[3 * r + i] = rows[r].first[i] / rows[r].second;
  return T;
}

bool solved_in_step(const ElementGroup& g) {
  return g.type == ElementType::NodeContact || (g.type == ElementType::EmbeddedNodeContact && g.contact.solved);
}

int node_count(const ElementGroup& g) { return g.type == ElementType::PileSpring ? 2 * g.pile_class : node_count(g.type); }

const char* to_string(Integrator i) {
  switch (i) {
    case Integrator::ExplicitDifference: return "ExplicitDifference";
    case Integrator::CentralDifference: return "CentralDifference";
    case Integrator::Newmark: return "Newmark";
    case Integrator::LoadControl: return "LoadControl";
  }
  return "?";
}

bool is_explicit(Integrator i) {
  return i == Integrator::ExplicitDifference || i == Integrator::CentralDifference;
}

std::size_t Model::element_count() const {
  std::size_t n = 0;
  for (const auto& g : elements) n += g.size();
  return n;
}

namespace {

using h5::Group;

constexpr const char* kOpenSeesHint = " Run this model with the OpenSees backend.";

[[noreturn]] void unsupported(const std::string& what, const std::string& supported) {
  throw UnsupportedComponent("unsupported component: " + what + ". FemoraX supports " +
                             supported + "." + kOpenSeesHint);
}

[[noreturn]] void invalid(const std::string& msg) { throw ModelError(msg); }

[[noreturn]] void unsupported_tag(const std::string& what, Tag tag) {
  unsupported(what + " tag " + std::to_string(tag), "node and element tags below 2^53 = " + std::to_string(kMaxTag));
}

std::string quoted(const std::string& s) { return "\"" + s + "\""; }

// A group name that is a tag: a canonical positive decimal int32 ("12", not "012" or "+1").
std::int32_t parse_tag(const std::string& name, const std::string& where) {
  std::int32_t v = 0;
  const char* end = name.data() + name.size();
  const auto [p, ec] = std::from_chars(name.data(), end, v);
  if (ec != std::errc() || p != end || v <= 0 || std::to_string(v) != name) {
    invalid(where + "/" + name + ": group name must be a positive integer tag");
  }
  return v;
}

// Children of an ordered container: all-digit names of one width, returned in order.
std::vector<std::string> ordered_children(const Group& g) {
  auto names = g.children();
  for (const auto& n : names) {
    if (n.empty() || !std::all_of(n.begin(), n.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
        n.size() != names.front().size()) {
      invalid(g.item(n) + ": children of " + g.path() +
              " must be zero-padded indices of equal width (000000, 000001, ...)");
    }
  }
  return names;  // already sorted; equal width makes this numeric order
}

// An item a later 0.x minor version added: reading it from an older file is an error.
// Version 1.0 includes every 0.x item.
void require_minor(const Model& m, int minor, const std::string& what) {
  if (m.version.major == 0 && m.version.minor < minor) {
    invalid(what + " was added in schema 0." + std::to_string(minor) + ", but the file declares " +
            std::to_string(m.version.major) + "." + std::to_string(m.version.minor));
  }
}

// An item schema 1.3 added (forceBeamColumn element groups).
void require_1_3(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 3)) {
    invalid(what + " was added in schema 1.3, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.4 added (uniaxial materials, fiber sections).
void require_1_4(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 4)) {
    invalid(what + " was added in schema 1.4, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.5 added (the uniaxial materials Steel02, Concrete01, ElasticPP, ENT, Hardening).
void require_1_5(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 5)) {
    invalid(what + " was added in schema 1.5, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.6 added (the section types Aggregator and Parallel).
void require_1_6(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 6)) {
    invalid(what + " was added in schema 1.6, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.7 added (the element type trussSection).
void require_1_7(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 7)) {
    invalid(what + " was added in schema 1.7, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.8 added (the Plain pattern with nodal loads; Constant and Linear time series).
void require_1_8(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 8)) {
    invalid(what + " was added in schema 1.8, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.11 added (element loads of a Plain pattern).
void require_1_11(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 11)) {
    invalid(what + " was added in schema 1.11, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.12 added (pile-soil interfaces).
void require_1_12(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 12)) {
    invalid(what + " was added in schema 1.12, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.13 added (per-group Uniform damping ratios).
void require_1_13(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 13)) {
    invalid(what + " was added in schema 1.13, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.17 added (the purpose stages gravity, static and dynamic).
void require_1_17(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 17)) {
    invalid(what + " was added in schema 1.17, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.16 added (/regions and the activate / deactivate process steps).
// An item schema 1.18 added (VTKHDF recorders of a region or of nodes; int64 tags are checked by the HDF5 reader).
bool at_least_1_18(const Model& m) { return m.version.major == 1 && m.version.minor >= 18; }
void require_1_18(const Model& m, const std::string& what) {
  if (!at_least_1_18(m)) {
    invalid(what + " was added in schema 1.18, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.20 added (the element type PML).
void require_1_20(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 20)) {
    invalid(what + " was added in schema 1.20, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.21 added (the element type EmbeddedNodeContact).
void require_1_21(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 21)) {
    invalid(what + " was added in schema 1.21, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.22 added (the nD materials DruckerPrager, J2CyclicBoundingSurface, PressureDependMultiYield02,
// PressureDependMultiYield03, ManzariDafalias).
void require_1_22(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 22)) {
    invalid(what + " was added in schema 1.22, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.23 added (the element types FourNodeTetrahedron and TenNodeTetrahedron).
void require_1_23(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 23)) {
    invalid(what + " was added in schema 1.23, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.24 added (the shells FourNodeShell and ThreeNodeShell, the section ElasticMembranePlate, shellForce8).
void require_1_24(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 24)) {
    invalid(what + " was added in schema 1.24, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.25 added (the section LayeredShell, the materials PlasticDamageConcrete and SmearedRebar of its layers).
void require_1_25(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 25)) {
    invalid(what + " was added in schema 1.25, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.26 added (the element types Cable and Link, the material PlasticSteel of a layered shell's plates).
void require_1_26(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 26)) {
    invalid(what + " was added in schema 1.26, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.27 added (the element type NodeContact, contacts solved in the step).
void require_1_27(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 27)) {
    invalid(what + " was added in schema 1.27, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.19 added (a purpose static step's tolerance).
void require_1_19(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 19)) {
    invalid(what + " was added in schema 1.19, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

void require_1_16(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 16)) {
    invalid(what + " was added in schema 1.16, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.15 added (the points of OpenSees' pile interface).
void require_1_15(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 15)) {
    invalid(what + " was added in schema 1.15, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.14 added (dynamic relaxation for static stages).
void require_1_14(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 14)) {
    invalid(what + " was added in schema 1.14, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.10 added (the VTKHDF member responses force3D and localForce3D).
void require_1_10(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 10)) {
    invalid(what + " was added in schema 1.10, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.9 added (the nodes of a Rayleigh region).
void require_1_9(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 9)) {
    invalid(what + " was added in schema 1.9, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.2 added (rigid links, rigid diaphragms, embedded nodes).
void require_1_2(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 2)) {
    invalid(what + " was added in schema 1.2, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

// An item schema 1.1 added (beams: /sections, /transformations, dispBeamColumn).
void require_1_1(const Model& m, const std::string& what) {
  if (m.version.major < 1 || (m.version.major == 1 && m.version.minor < 1)) {
    invalid(what + " was added in schema 1.1, but the file declares " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor));
  }
}

Metadata read_meta(Group& g) {
  Metadata m;
  m.femora_tag = g.opt_attr_int("femora_tag");
  m.femora_name = g.opt_attr_string("femora_name");
  return m;
}

void require_finite(double v, const std::string& what) {
  if (!std::isfinite(v)) invalid(what + " must be finite");
}

void require_finite(const std::vector<double>& v, const std::string& what) {
  for (double x : v) require_finite(x, what);
}

// ---------------------------------------------------------------------------
// Sections of the file
// ---------------------------------------------------------------------------
void read_root_attrs(Group& root, Model& m) {
  if (!root.has_attr("schema_version")) invalid("missing / attribute 'schema_version'");
  const auto v = root.attr_int_array("schema_version", 2);
  m.version = {v[0], v[1]};
  const auto r = reader_schema_version;
  const bool v0 = m.version.major == 0 && m.version.minor >= 0 && m.version.minor <= last_v0_minor;
  if (m.version.major != r.major && !v0) {
    invalid("schema version " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor) + " is not supported: this reader reads " +
            std::to_string(r.major) + ".x files (and 0.x files up to 0." + std::to_string(last_v0_minor) + ")");
  }
  if (!v0 && (m.version.minor > r.minor || m.version.minor < 0)) {
    invalid("schema version " + std::to_string(m.version.major) + "." +
            std::to_string(m.version.minor) + " is newer than this reader (" +
            std::to_string(r.major) + "." + std::to_string(r.minor) +
            "); update FemoraX");
  }
  // Node and element tags may be int64 from schema 1.18 on (every group opened after this inherits it).
  root.allow_int64_tags(m.version.major == 1 && m.version.minor >= 18);
  m.ndm = root.attr_int("ndm");
  if (m.ndm != 3) unsupported("ndm = " + std::to_string(m.ndm), "ndm = 3");
  m.generator = root.attr_string("generator");
  m.model_name = root.attr_string("model_name");
  m.units = root.opt_attr_string("units").value_or("");
}

// A block of a large model (read_model_block): which part, and where the rows of /nodes and of each group start.
struct Block {
  int part = 0, parts = 1;
  ModelBlock* out = nullptr;
};

void read_nodes(Group& root, Model& m, const Block* block = nullptr) {
  Group g = root.group("nodes");
  const std::int64_t rows = g.dataset_rows("tags");
  if (g.dataset_rows("coords", m.ndm) != rows || g.dataset_rows("ndf") != rows) {
    invalid("/nodes: tags, coords and ndf must have the same number of rows (" + std::to_string(rows) + ", " +
            std::to_string(g.dataset_rows("coords", m.ndm)) + ", " + std::to_string(g.dataset_rows("ndf")) + ")");
  }
  if (rows == 0) invalid("/nodes: the model has no nodes");
  const auto [begin, end] = block ? block_rows(rows, block->part, block->parts) : std::pair<std::int64_t, std::int64_t>{0, rows};
  if (block) block->out->node_begin = begin, block->out->nodes = rows;
  auto tags = g.dataset_tags_rows("tags", 0, begin, end);
  auto coords = g.dataset_double_rows("coords", m.ndm, begin, end);
  auto ndf = g.dataset_int_rows("ndf", 0, begin, end);
  g.finish();
  require_finite(coords.data, "/nodes/coords");
  for (std::size_t i = 0; i < ndf.data.size(); ++i) {
    if (ndf.data[i] <= 0) {
      invalid("/nodes/ndf: node " + std::to_string(tags.data[i]) + " has ndf " +
              std::to_string(ndf.data[i]) + "; ndf must be positive");
    }
  }
  m.nodes.tags = std::move(tags.data);
  m.nodes.coords = std::move(coords.data);
  m.nodes.ndf = std::move(ndf.data);
}

// --- Multi-yield soil materials (schema 0.4) -------------------------------------------
// Rules: Femora's checks (femora/components/material/nd/pressure_*_multi_yield.py) and the
// conditions OpenSees' constructors treat as fatal; values OpenSees silently resets are
// rejected too, except where Femora allows them (handled by the material, docs/deviations.md).
double finite_attr(Group& g, const char* name) {
  const double v = g.attr_double(name);
  require_finite(v, g.attr_item(name));
  return v;
}

double finite_attr_or(Group& g, const char* name, double fallback) {
  const auto v = g.opt_attr_double(name);
  if (v) require_finite(*v, g.attr_item(name));
  return v.value_or(fallback);
}

void require(bool ok, Group& g, const char* name, const std::string& rule) {
  if (!ok) invalid(g.attr_item(name) + " " + rule);
}

std::int32_t read_nd(Group& g) {
  const std::int32_t nd = g.attr_int("nd");
  if (nd == 2) unsupported(g.attr_item("nd") + " = 2 (plane strain) in " + g.path(), "nd = 3");
  if (nd != 3) invalid(g.attr_item("nd") + " must be 2 or 3, found " + std::to_string(nd));
  return nd;
}

// noYieldSurf and the optional pairs dataset: positive N, automatic surfaces and no pairs;
// negative N, |N| rows of (gamma, G/Gmax) with gamma > 0 and 0 < G/Gmax <= 1.
void read_surfaces(Group& g, std::int32_t& n, std::vector<double>& pairs, std::int32_t fallback) {
  n = g.opt_attr_int("noYieldSurf").value_or(fallback);
  if (n == 0 || n <= -40 || n >= 40) {
    invalid(g.attr_item("noYieldSurf") + " must be non-zero and less than 40 in magnitude, found " +
            std::to_string(n));
  }
  if (n > 0) {
    if (g.has_child("pairs")) invalid(g.item("pairs") + " is allowed only with a negative noYieldSurf");
    return;
  }
  if (!g.has_child("pairs")) invalid(g.path() + ": noYieldSurf < 0 needs the dataset 'pairs'");
  auto a = g.dataset_double("pairs", 2);
  if (a.rows() != static_cast<std::int64_t>(-n)) {
    invalid(g.item("pairs") + " must have " + std::to_string(-n) + " rows (|noYieldSurf|), found " +
            std::to_string(a.rows()));
  }
  require_finite(a.data, g.item("pairs"));
  for (std::size_t i = 0; i < a.data.size() / 2; ++i) {
    if (!(a.data[2 * i] > 0.0)) invalid(g.item("pairs") + ": every gamma must be positive");
    if (!(a.data[2 * i + 1] > 0.0 && a.data[2 * i + 1] <= 1.0)) {
      invalid(g.item("pairs") + ": every G/Gmax must be in (0, 1]");
    }
  }
  pairs = std::move(a.data);
}

PressureDependMultiYieldData read_pdmy(Group& g) {
  PressureDependMultiYieldData d;
  d.nd = read_nd(g);
  d.rho = finite_attr(g, "rho");
  d.refShearModul = finite_attr(g, "refShearModul");
  d.refBulkModul = finite_attr(g, "refBulkModul");
  d.frictionAng = finite_attr(g, "frictionAng");
  d.peakShearStra = finite_attr(g, "peakShearStra");
  d.refPress = finite_attr(g, "refPress");
  d.pressDependCoe = finite_attr(g, "pressDependCoe");
  d.PTAng = finite_attr(g, "PTAng");
  d.contrac = finite_attr(g, "contrac");
  d.dilat1 = finite_attr(g, "dilat1");
  d.dilat2 = finite_attr(g, "dilat2");
  d.liquefac1 = finite_attr(g, "liquefac1");
  d.liquefac2 = finite_attr(g, "liquefac2");
  d.liquefac3 = finite_attr(g, "liquefac3");
  read_surfaces(g, d.noYieldSurf, d.pairs, 20);
  d.e = finite_attr_or(g, "e", 0.6);
  d.cs1 = finite_attr_or(g, "cs1", 0.9);
  d.cs2 = finite_attr_or(g, "cs2", 0.02);
  d.cs3 = finite_attr_or(g, "cs3", 0.7);
  d.pa = finite_attr_or(g, "pa", 101.0);
  d.c = finite_attr_or(g, "c", 0.3);
  require(d.rho >= 0.0, g, "rho", "must not be negative");
  require(d.refShearModul > 0.0, g, "refShearModul", "must be positive");
  require(d.refBulkModul > 0.0, g, "refBulkModul", "must be positive");
  require(d.frictionAng > 0.0 && d.frictionAng < 90.0, g, "frictionAng", "must be in (0, 90) degrees");
  require(d.PTAng > 0.0 && d.PTAng <= 90.0, g, "PTAng", "must be in (0, 90] degrees");
  require(d.peakShearStra > 0.0, g, "peakShearStra", "must be positive");
  require(d.refPress > 0.0, g, "refPress", "must be positive");
  require(d.pressDependCoe >= 0.0, g, "pressDependCoe", "must not be negative");
  require(d.e >= 0.0, g, "e", "must not be negative");
  require(d.cs1 >= 0.0, g, "cs1", "must not be negative");
  require(d.cs2 >= 0.0, g, "cs2", "must not be negative");
  require(d.cs3 >= 0.0, g, "cs3", "must not be negative");
  require(d.pa > 0.0, g, "pa", "must be positive");
  require(d.c >= 0.0, g, "c", "must not be negative");
  return d;
}

PressureIndependMultiYieldData read_pimy(Group& g) {
  PressureIndependMultiYieldData d;
  d.nd = read_nd(g);
  d.rho = finite_attr(g, "rho");
  d.refShearModul = finite_attr(g, "refShearModul");
  d.refBulkModul = finite_attr(g, "refBulkModul");
  d.cohesi = finite_attr(g, "cohesi");
  d.peakShearStra = finite_attr(g, "peakShearStra");
  d.frictionAng = finite_attr(g, "frictionAng");
  d.refPress = finite_attr(g, "refPress");
  d.pressDependCoe = finite_attr(g, "pressDependCoe");
  if (!g.has_attr("noYieldSurf")) invalid(g.path() + ": missing attribute 'noYieldSurf'");
  read_surfaces(g, d.noYieldSurf, d.pairs, 20);
  require(d.rho >= 0.0, g, "rho", "must not be negative");
  require(d.refShearModul > 0.0, g, "refShearModul", "must be positive");
  require(d.refBulkModul > 0.0, g, "refBulkModul", "must be positive");
  require(d.cohesi >= 0.0, g, "cohesi", "must not be negative");
  require(d.peakShearStra > 0.0, g, "peakShearStra", "must be positive");
  require(d.frictionAng >= 0.0 && d.frictionAng < 90.0, g, "frictionAng", "must be in [0, 90) degrees");
  require(d.frictionAng > 0.0 || d.cohesi > 0.0, g, "cohesi",
          "must be positive when frictionAng is 0 (no strength otherwise)");
  require(d.refPress > 0.0, g, "refPress", "must be positive");
  require(d.pressDependCoe >= 0.0, g, "pressDependCoe", "must not be negative");
  return d;
}

// nDMaterial DruckerPrager (schema 1.22). OpenSees' constructor checks nothing; the moduli must be positive here (the
// return mapping divides by them) and the strength and the hardening parameters must not be negative.
DruckerPragerData read_drucker_prager(Group& g) {
  DruckerPragerData d;
  d.k = finite_attr(g, "k");
  d.G = finite_attr(g, "G");
  d.sigmaY = finite_attr(g, "sigmaY");
  d.rho = finite_attr(g, "rho");
  d.rhoBar = finite_attr(g, "rhoBar");
  d.Kinf = finite_attr(g, "Kinf");
  d.Ko = finite_attr(g, "Ko");
  d.delta1 = finite_attr(g, "delta1");
  d.delta2 = finite_attr(g, "delta2");
  d.H = finite_attr(g, "H");
  d.theta = finite_attr(g, "theta");
  d.density = finite_attr_or(g, "density", 0.0);
  d.atmPressure = finite_attr_or(g, "atmPressure", 101.0);
  require(d.k > 0.0, g, "k", "must be positive");
  require(d.G > 0.0, g, "G", "must be positive");
  require(d.sigmaY >= 0.0, g, "sigmaY", "must not be negative");
  require(d.rho >= 0.0, g, "rho", "must not be negative");
  require(d.rhoBar >= 0.0, g, "rhoBar", "must not be negative");
  require(d.Kinf >= 0.0, g, "Kinf", "must not be negative");
  require(d.Ko >= 0.0, g, "Ko", "must not be negative");
  require(d.delta1 >= 0.0, g, "delta1", "must not be negative");
  require(d.delta2 >= 0.0, g, "delta2", "must not be negative");
  require(d.H >= 0.0, g, "H", "must not be negative");
  require(d.theta >= 0.0 && d.theta <= 1.0, g, "theta", "must be in [0, 1]");
  require(d.density >= 0.0, g, "density", "must not be negative");
  require(d.atmPressure > 0.0, g, "atmPressure", "must be positive");
  return d;
}

// nDMaterial J2CyclicBoundingSurface (schema 1.22). OpenSees' constructor refuses a Poisson ratio above 0.5, which
// positive moduli never give.
J2CyclicBoundingSurfaceData read_j2_cyclic(Group& g) {
  J2CyclicBoundingSurfaceData d;
  d.G = finite_attr(g, "G");
  d.K = finite_attr(g, "K");
  d.Su = finite_attr(g, "Su");
  d.Den = finite_attr(g, "Den");
  d.h = finite_attr(g, "h");
  d.m = finite_attr(g, "m");
  d.h0 = finite_attr(g, "h0");
  d.chi = finite_attr(g, "chi");
  d.beta = finite_attr(g, "beta");
  require(d.G > 0.0, g, "G", "must be positive");
  require(d.K > 0.0, g, "K", "must be positive");
  require(d.Su > 0.0, g, "Su", "must be positive");
  require(d.Den >= 0.0, g, "Den", "must not be negative");
  require(d.h > 0.0, g, "h", "must be positive");
  require(d.m >= 0.0, g, "m", "must not be negative");
  require(d.h0 >= 0.0, g, "h0", "must not be negative");
  require(d.chi >= 0.0, g, "chi", "must not be negative");
  require(d.beta >= 0.0 && d.beta <= 1.0, g, "beta", "must be in [0, 1]");
  return d;
}

// The checks PressureDependMultiYield02 and 03 share (their constructors'; a value OpenSees resets with a warning is
// refused).
template <class D>
void require_pdmy_common(Group& g, const D& d) {
  require(d.rho >= 0.0, g, "rho", "must not be negative");
  require(d.refShearModul > 0.0, g, "refShearModul", "must be positive");
  require(d.refBulkModul > 0.0, g, "refBulkModul", "must be positive");
  require(d.frictionAng > 0.0 && d.frictionAng < 90.0, g, "frictionAng", "must be in (0, 90) degrees");
  require(d.PTAng > 0.0 && d.PTAng <= 90.0, g, "PTAng", "must be in (0, 90] degrees");
  require(d.peakShearStra > 0.0, g, "peakShearStra", "must be positive");
  require(d.refPress > 0.0, g, "refPress", "must be positive");
  require(d.pressDependCoe >= 0.0, g, "pressDependCoe", "must not be negative");
  require(d.pa > 0.0, g, "pa", "must be positive");
  require(d.c >= 0.0, g, "c", "must not be negative");
}

PressureDependMultiYield02Data read_pdmy02(Group& g) {
  PressureDependMultiYield02Data d;
  d.nd = read_nd(g);
  d.rho = finite_attr(g, "rho");
  d.refShearModul = finite_attr(g, "refShearModul");
  d.refBulkModul = finite_attr(g, "refBulkModul");
  d.frictionAng = finite_attr(g, "frictionAng");
  d.peakShearStra = finite_attr(g, "peakShearStra");
  d.refPress = finite_attr(g, "refPress");
  d.pressDependCoe = finite_attr(g, "pressDependCoe");
  d.PTAng = finite_attr(g, "PTAng");
  d.contrac1 = finite_attr(g, "contrac1");
  d.contrac3 = finite_attr(g, "contrac3");
  d.dilat1 = finite_attr(g, "dilat1");
  d.dilat3 = finite_attr(g, "dilat3");
  read_surfaces(g, d.noYieldSurf, d.pairs, 20);
  d.contrac2 = finite_attr_or(g, "contrac2", 5.0);
  d.dilat2 = finite_attr_or(g, "dilat2", 3.0);
  d.liquefac1 = finite_attr_or(g, "liquefac1", 1.0);
  d.liquefac2 = finite_attr_or(g, "liquefac2", 0.0);
  d.e = finite_attr_or(g, "e", 0.6);
  d.cs1 = finite_attr_or(g, "cs1", 0.9);
  d.cs2 = finite_attr_or(g, "cs2", 0.02);
  d.cs3 = finite_attr_or(g, "cs3", 0.7);
  d.pa = finite_attr_or(g, "pa", 101.0);
  d.c = finite_attr_or(g, "c", 0.1);
  require_pdmy_common(g, d);
  require(d.e >= 0.0, g, "e", "must not be negative");
  require(d.cs1 >= 0.0, g, "cs1", "must not be negative");
  require(d.cs2 >= 0.0, g, "cs2", "must not be negative");
  require(d.cs3 >= 0.0, g, "cs3", "must not be negative");
  return d;
}

PressureDependMultiYield03Data read_pdmy03(Group& g) {
  PressureDependMultiYield03Data d;
  d.nd = read_nd(g);
  d.rho = finite_attr(g, "rho");
  d.refShearModul = finite_attr(g, "refShearModul");
  d.refBulkModul = finite_attr(g, "refBulkModul");
  d.frictionAng = finite_attr(g, "frictionAng");
  d.peakShearStra = finite_attr(g, "peakShearStra");
  d.refPress = finite_attr(g, "refPress");
  d.pressDependCoe = finite_attr(g, "pressDependCoe");
  d.PTAng = finite_attr(g, "PTAng");
  d.mType = g.attr_int("mType");
  d.ca = finite_attr(g, "ca");
  d.cb = finite_attr(g, "cb");
  d.cc = finite_attr(g, "cc");
  d.cd = finite_attr(g, "cd");
  d.ce = finite_attr(g, "ce");
  d.da = finite_attr(g, "da");
  d.db = finite_attr(g, "db");
  d.dc = finite_attr(g, "dc");
  read_surfaces(g, d.noYieldSurf, d.pairs, 20);
  d.liquefac1 = finite_attr_or(g, "liquefac1", 1.0);
  d.liquefac2 = finite_attr_or(g, "liquefac2", 0.0);
  d.pa = finite_attr_or(g, "pa", 101.0);
  d.c = finite_attr_or(g, "c", 1.73);
  require_pdmy_common(g, d);
  require(d.mType >= 0 && d.mType <= 2, g, "mType",
          "must be 0 (triaxial compression), 1 (triaxial extension) or 2 (direct shear)");
  return d;
}

// nDMaterial ManzariDafalias (schema 1.22). OpenSees' constructor checks nothing; the values the model divides by or
// takes the logarithm of must be positive here.
ManzariDafaliasData read_manzari_dafalias(Group& g) {
  ManzariDafaliasData d;
  const char* names[18] = {"G0", "nu", "e_init", "Mc", "c", "lambda_c", "e0", "ksi", "P_atm",
                           "m", "h0", "Ch", "nb", "A0", "nd", "z_max", "cz", "Rho"};
  double* v[18] = {&d.G0, &d.nu, &d.e_init, &d.Mc, &d.c, &d.lambda_c, &d.e0, &d.ksi, &d.P_atm,
                   &d.m, &d.h0, &d.Ch, &d.nb, &d.A0, &d.nd, &d.z_max, &d.cz, &d.Rho};
  for (int k = 0; k < 18; ++k) *v[k] = finite_attr(g, names[k]);
  d.IntScheme = g.opt_attr_int("IntScheme").value_or(1);
  d.TanType = g.opt_attr_int("TanType").value_or(0);
  d.JacoType = g.opt_attr_int("JacoType").value_or(1);
  d.TolF = finite_attr_or(g, "TolF", 1.0e-7);
  d.TolR = finite_attr_or(g, "TolR", 1.0e-7);
  require(d.G0 > 0.0, g, "G0", "must be positive");
  require(d.nu > -1.0 && d.nu < 0.5, g, "nu", "must be in (-1, 0.5)");
  require(d.e_init > 0.0, g, "e_init", "must be positive");
  require(d.Mc > 0.0, g, "Mc", "must be positive");
  require(d.c > 0.0, g, "c", "must be positive");
  require(d.P_atm > 0.0, g, "P_atm", "must be positive");
  require(d.m >= 0.0, g, "m", "must not be negative");
  require(d.Rho >= 0.0, g, "Rho", "must not be negative");
  require(d.TolF > 0.0, g, "TolF", "must be positive");
  require(d.TolR > 0.0, g, "TolR", "must be positive");
  // The options FemoraX has ported (physics/materials/manzari_dafalias.hpp); OpenSees' others are refused.
  if (d.IntScheme != 1)
    unsupported(g.attr_item("IntScheme") + " = " + std::to_string(d.IntScheme) + " of ManzariDafalias",
                "IntScheme = 1 (modified Euler with error control)");
  if (d.TanType != 0)
    unsupported(g.attr_item("TanType") + " = " + std::to_string(d.TanType) + " of ManzariDafalias",
                "TanType = 0 (the elastic tangent)");
  // JacoType selects the Jacobian of OpenSees' implicit schemes; the modified Euler scheme does not read it.
  return d;
}

// /materials/uniaxial/<tag> (schema 1.4): Elastic, Steel01, Concrete02, their parameters packed
// as the physics takes them (physics/materials/uniaxial/: Concrete02's signs made negative and its
// short form's defaults filled in, as OpenSees' constructors do).
// A law of PlasticDamageConcrete (schema 1.25): <side>_strain, <side>_stress and, optionally, <side>_damage.
ConcreteLawData read_concrete_law(Group& g, const std::string& side) {
  ConcreteLawData law;
  law.strain = g.dataset_double(side + "_strain").data;
  law.stress = g.dataset_double(side + "_stress").data;
  const auto given_damage = g.opt_dataset_double(side + "_damage");
  if (given_damage) law.damage = given_damage->data;
  const std::string strain = g.item(side + "_strain"), stress = g.item(side + "_stress"), damage = g.item(side + "_damage");
  if (law.strain.empty()) invalid(strain + " must have at least one point");
  if (law.stress.size() != law.strain.size()) invalid(stress + " must have one value per value of '" + side + "_strain'");
  if (given_damage && law.damage.size() != law.strain.size())
    invalid(damage + " must have one value per value of '" + side + "_strain'");
  if (law.strain.size() > static_cast<std::size_t>(kMaxConcreteLawPoints))
    unsupported(strain + " (" + std::to_string(law.strain.size()) + " points)",
                "at most " + std::to_string(kMaxConcreteLawPoints) + " points");
  for (std::size_t i = 0; i < law.strain.size(); ++i) {
    if (!(std::isfinite(law.strain[i]) && law.strain[i] >= 0.0) || (i > 0 && !(law.strain[i] > law.strain[i - 1])))
      invalid(strain + " must be finite, not negative, and grow from point to point");
    if (!(std::isfinite(law.stress[i]) && law.stress[i] >= 0.0)) invalid(stress + " must be finite and not negative");
    if (!law.damage.empty() && !(law.damage[i] >= 0.0 && law.damage[i] <= 1.0)) invalid(damage + " must lie between 0 and 1");
  }
  if (law.strain.back() == 0.0 || *std::max_element(law.stress.begin(), law.stress.end()) == 0.0)
    invalid(stress + ": the law needs a point with a strain and a stress above zero");
  return law;
}

// nDMaterial ASDConcrete3D, for the layers of shells (schema 1.25).
PlasticDamageConcreteData read_plastic_damage_concrete(Group& g) {
  PlasticDamageConcreteData d;
  d.E = finite_attr(g, "E");
  d.nu = finite_attr(g, "nu");
  d.rho = g.opt_attr_double("rho").value_or(0.0);
  d.Kc = g.opt_attr_double("Kc").value_or(2.0 / 3.0);
  d.cdf = g.opt_attr_double("cdf").value_or(0.0);
  const auto lch_ref = g.opt_attr_double("lch_ref");
  d.lch_ref = lch_ref.value_or(0.0);
  require(d.E > 0.0, g, "E", "must be positive");
  require(d.nu >= 0.0 && d.nu < 0.5, g, "nu", "must be in [0, 0.5)");
  require(std::isfinite(d.rho) && d.rho >= 0.0, g, "rho", "must be finite and >= 0");
  require(d.Kc >= 2.0 / 3.0 && d.Kc <= 1.0, g, "Kc", "must be in [2/3, 1]");
  require(std::isfinite(d.cdf) && d.cdf >= 0.0, g, "cdf", "must be finite and >= 0");
  require(!lch_ref || (std::isfinite(*lch_ref) && *lch_ref > 0.0), g, "lch_ref",
          "must be finite and positive; omit it to use the laws as given in elements of any size");
  d.tension = read_concrete_law(g, "tension");
  d.compression = read_concrete_law(g, "compression");
  return d;
}

// nDMaterial PlateRebar (schema 1.25): its steel, resolved.
BarLayerData read_smeared_rebar(Group& g, const Model& m) {
  BarLayerData d;
  const auto tag = g.attr_int("uniaxial");
  const auto it = std::find_if(m.uniaxial.begin(), m.uniaxial.end(), [&](const UniaxialMaterial& u) { return u.tag == tag; });
  if (it == m.uniaxial.end())
    invalid(g.attr_item("uniaxial") + " names uniaxial material " + std::to_string(tag) + ", which /materials/uniaxial does not have");
  d.steel = it->data;
  d.angle = finite_attr(g, "angle");
  d.rho = g.opt_attr_double("rho").value_or(0.0);
  require(std::isfinite(d.rho) && d.rho >= 0.0, g, "rho", "must be finite and >= 0");
  return d;
}

// nDMaterial J2PlateFibre, for the plates of layered shells (schema 1.26).
PlasticSteelData read_plastic_steel(Group& g) {
  PlasticSteelData d;
  d.E = finite_attr(g, "E");
  d.nu = finite_attr(g, "nu");
  d.fy = finite_attr(g, "fy");
  d.Hiso = finite_attr_or(g, "Hiso", 0.0);
  d.Hkin = finite_attr_or(g, "Hkin", 0.0);
  d.rho = finite_attr_or(g, "rho", 0.0);
  require(d.E > 0.0, g, "E", "must be positive");
  require(d.nu >= 0.0 && d.nu < 0.5, g, "nu", "must be in [0, 0.5)");
  require(d.fy > 0.0, g, "fy", "must be positive");
  require(d.Hiso >= 0.0, g, "Hiso", "must not be negative");
  require(d.Hkin >= 0.0, g, "Hkin", "must not be negative");
  require(d.rho >= 0.0, g, "rho", "must not be negative");
  return d;
}

void read_uniaxial_materials(Group& mats, Model& m) {
  auto uni = mats.optional_group("uniaxial");
  if (!uni) return;
  require_1_4(m, "/materials/uniaxial");
  for (const auto& name : uni->children()) {
    UniaxialMaterial mat;
    mat.tag = parse_tag(name, uni->path());
    Group g = uni->group(name);
    const std::string type = g.attr_string("type");
    auto value = [&](const char* k) {
      const double v = g.attr_double(k);
      require_finite(v, g.attr_item(k));
      return v;
    };
    auto optional = [&](const char* k, double fallback) {
      const auto v = g.opt_attr_double(k);
      if (!v) return fallback;
      require_finite(*v, g.attr_item(k));
      return *v;
    };
    auto positive = [&](const char* k, double v) {
      if (!(v > 0.0)) invalid(g.attr_item(k) + " must be positive");
    };
    auto& v = mat.data.v;
    if (type == "Elastic") {
      mat.data.type = 0;
      v[0] = value("E");
      positive("E", v[0]);
      v[1] = optional("Eneg", v[0]);
      positive("Eneg", v[1]);
      if (optional("eta", 0.0) != 0.0)
        unsupported(g.attr_item("eta") + " (the damping tangent of uniaxialMaterial Elastic)", "eta = 0");
    } else if (type == "Steel01") {
      mat.data.type = 1;
      v[0] = value("fy");
      v[1] = value("E0");
      v[2] = value("b");
      positive("fy", v[0]);
      positive("E0", v[1]);
      v[3] = optional("a1", 0.0);
      v[4] = optional("a2", 55.0);
      v[5] = optional("a3", 0.0);
      v[6] = optional("a4", 55.0);
      if (v[4] == 0.0) invalid(g.attr_item("a2") + " must not be zero");
      if (v[6] == 0.0) invalid(g.attr_item("a4") + " must not be zero");
    } else if (type == "Concrete02") {
      mat.data.type = 2;
      const char* names[4] = {"fc", "epsc0", "fcu", "epscu"};
      for (int k = 0; k < 4; ++k) {
        v[static_cast<std::size_t>(k)] = value(names[k]);
        if (v[static_cast<std::size_t>(k)] > 0.0) v[static_cast<std::size_t>(k)] = -v[static_cast<std::size_t>(k)];
      }
      if (v[0] == 0.0) invalid(g.attr_item("fc") + " must not be zero");
      if (v[1] == 0.0) invalid(g.attr_item("epsc0") + " must not be zero");
      const int given = int(g.has_attr("rat")) + int(g.has_attr("ft")) + int(g.has_attr("Ets"));
      if (given != 0 && given != 3) invalid(g.path() + ": 'rat', 'ft' and 'Ets' come together (all three or none)");
      if (given == 3) {
        v[4] = value("rat");
        v[5] = value("ft");
        v[6] = value("Ets");
      } else {  // Concrete02's short constructor
        v[4] = 0.1;
        v[5] = 0.1 * v[0];
        if (v[5] < 0.0) v[5] = -v[5];
        v[6] = 0.1 * v[0] / v[1];
      }
    } else if (type == "Steel02") {
      require_1_5(m, g.path() + " (type \"Steel02\")");
      mat.data.type = 3;
      v[0] = value("Fy");
      v[1] = value("E0");
      v[2] = value("b");
      positive("Fy", v[0]);
      positive("E0", v[1]);
      const int r = int(g.has_attr("R0")) + int(g.has_attr("cR1")) + int(g.has_attr("cR2"));
      const int a = int(g.has_attr("a1")) + int(g.has_attr("a2")) + int(g.has_attr("a3")) + int(g.has_attr("a4"));
      if (r != 0 && r != 3) invalid(g.path() + ": 'R0', 'cR1' and 'cR2' come together (all three or none)");
      if (a != 0 && a != 4) invalid(g.path() + ": 'a1', 'a2', 'a3' and 'a4' come together (all four or none)");
      if (a == 4 && r != 3) invalid(g.path() + ": 'a1' to 'a4' need 'R0', 'cR1' and 'cR2'");
      v[3] = optional("R0", 15.0);
      v[4] = optional("cR1", 0.925);
      v[5] = optional("cR2", 0.15);
      v[6] = optional("a1", 0.0);
      v[7] = optional("a2", 1.0);
      v[8] = optional("a3", 0.0);
      v[9] = optional("a4", 1.0);
      if (!(v[3] > 0.0)) invalid(g.attr_item("R0") + " must be positive");
      if (v[7] == 0.0) invalid(g.attr_item("a2") + " must not be zero");
      if (v[9] == 0.0) invalid(g.attr_item("a4") + " must not be zero");
      if (v[2] == 1.0) invalid(g.attr_item("b") + " must not be 1");
      if (optional("sigInit", 0.0) != 0.0)
        unsupported(g.attr_item("sigInit") + " (the initial stress of uniaxialMaterial Steel02)", "sigInit = 0");
    } else if (type == "Concrete01") {
      require_1_5(m, g.path() + " (type \"Concrete01\")");
      mat.data.type = 4;
      const char* names[4] = {"fpc", "epsc0", "fpcu", "epscu"};
      for (int k = 0; k < 4; ++k) {
        v[static_cast<std::size_t>(k)] = value(names[k]);
        if (v[static_cast<std::size_t>(k)] > 0.0) v[static_cast<std::size_t>(k)] = -v[static_cast<std::size_t>(k)];
      }
      if (v[0] == 0.0) invalid(g.attr_item("fpc") + " must not be zero");
      if (v[1] == 0.0) invalid(g.attr_item("epsc0") + " must not be zero");
    } else if (type == "ElasticPP") {
      require_1_5(m, g.path() + " (type \"ElasticPP\")");
      mat.data.type = 5;
      const double E = value("E"), eyp = value("epsyP");
      positive("E", E);
      positive("epsyP", eyp);
      double eyn = optional("epsyN", -eyp);
      if (eyn > 0.0) eyn = -eyn;
      v[0] = E;
      v[1] = E * eyp;  // fyp
      v[2] = E * eyn;  // fyn
      v[3] = optional("eps0", 0.0);
    } else if (type == "ENT") {
      require_1_5(m, g.path() + " (type \"ENT\")");
      mat.data.type = 6;
      v[0] = value("E");
      positive("E", v[0]);
      v[1] = optional("a", 0.0);
      v[2] = optional("b", 1.0);
    } else if (type == "Hardening") {
      require_1_5(m, g.path() + " (type \"Hardening\")");
      mat.data.type = 7;
      v[0] = value("E");
      v[1] = value("sigmaY");
      positive("E", v[0]);
      positive("sigmaY", v[1]);
      v[2] = value("H_iso");
      v[3] = value("H_kin");
      if (!(v[0] + v[2] + v[3] > 0.0)) invalid(g.path() + ": E + H_iso + H_kin must be positive");
    } else {
      unsupported("uniaxial material type " + quoted(type) + " in " + g.path(),
                  "Elastic, Steel01, Concrete02, Steel02, Concrete01, ElasticPP, ENT, Hardening");
    }
    mat.meta = read_meta(g);
    g.finish();
    m.uniaxial.push_back(std::move(mat));
  }
  uni->finish();
}

void read_materials(Group& root, Model& m) {
  Group mats = root.group("materials");
  for (const auto& kind : mats.children()) {
    if (kind != "nd" && kind != "uniaxial")
      unsupported(mats.item(kind) + " (material kind " + quoted(kind) + ")",
                  "nD materials (/materials/nd) and uniaxial materials (/materials/uniaxial)");
  }
  read_uniaxial_materials(mats, m);
  Group nd = mats.group("nd");
  for (const auto& name : nd.children()) {
    NDMaterial mat;
    mat.tag = parse_tag(name, nd.path());
    Group g = nd.group(name);
    const std::string type = g.attr_string("type");
    if (type == "ElasticIsotropic") {
      ElasticIsotropicData d;
      d.E = g.attr_double("E");
      d.nu = g.attr_double("nu");
      d.rho = g.attr_double("rho");
      require_finite(d.E, g.attr_item("E"));
      require_finite(d.nu, g.attr_item("nu"));
      require_finite(d.rho, g.attr_item("rho"));
      mat.data = d;
    } else if (type == "PressureDependMultiYield") {
      require_minor(m, 4, g.path() + " (type \"PressureDependMultiYield\")");
      const auto d = read_pdmy(g);
      if (d.noYieldSurf > 0 && d.PTAng > d.frictionAng) {
        m.warnings.push_back(g.path() + ": PTAng " + std::to_string(d.PTAng) + " > frictionAng " +
                             std::to_string(d.frictionAng) + "; the phase transformation angle is set to "
                             "the friction angle, as OpenSees does");
      }
      mat.data = d;
    } else if (type == "PressureIndependMultiYield") {
      require_minor(m, 4, g.path() + " (type \"PressureIndependMultiYield\")");
      mat.data = read_pimy(g);
    } else if (type == "DruckerPrager") {
      require_1_22(m, g.path() + " (type \"DruckerPrager\")");
      mat.data = read_drucker_prager(g);
    } else if (type == "J2CyclicBoundingSurface") {
      require_1_22(m, g.path() + " (type \"J2CyclicBoundingSurface\")");
      mat.data = read_j2_cyclic(g);
    } else if (type == "PressureDependMultiYield02") {
      require_1_22(m, g.path() + " (type \"PressureDependMultiYield02\")");
      mat.data = read_pdmy02(g);
    } else if (type == "PressureDependMultiYield03") {
      require_1_22(m, g.path() + " (type \"PressureDependMultiYield03\")");
      mat.data = read_pdmy03(g);
    } else if (type == "ManzariDafalias") {
      require_1_22(m, g.path() + " (type \"ManzariDafalias\")");
      mat.data = read_manzari_dafalias(g);
    } else if (type == "PlasticDamageConcrete" || type == "SmearedRebar" || type == "PlasticSteel") {
      (type == "PlasticSteel" ? require_1_26 : require_1_25)(m, g.path() + " (type " + quoted(type) + ")");
      LayerMaterial layer;
      layer.tag = mat.tag;
      if (type == "SmearedRebar") layer.data = read_smeared_rebar(g, m);
      else if (type == "PlasticSteel") layer.data = read_plastic_steel(g);
      else layer.data = read_plastic_damage_concrete(g);
      layer.meta = read_meta(g);
      g.finish();
      m.layer_materials.push_back(std::move(layer));
      continue;
    } else {
      unsupported("nD material type " + quoted(type) + " in " + g.path(),
                  "ElasticIsotropic, PressureDependMultiYield, PressureIndependMultiYield, DruckerPrager, "
                  "J2CyclicBoundingSurface, PressureDependMultiYield02, PressureDependMultiYield03, ManzariDafalias, "
                  "PlasticDamageConcrete, SmearedRebar, PlasticSteel");
    }
    mat.meta = read_meta(g);
    g.finish();
    m.materials.push_back(std::move(mat));
  }
  nd.finish();
  mats.finish();
}

// section LayeredShell (schema 1.25): its layers' materials, resolved.
LayeredShellSectionData read_layered_shell(Group& g, const Model& m) {
  LayeredShellSectionData d;
  d.thickness = g.dataset_double("thickness").data;
  const auto tags = g.dataset_int("materials").data;
  if (tags.empty()) invalid(g.item("materials") + " must name at least one layer's material");
  if (d.thickness.size() != tags.size()) invalid(g.item("thickness") + " must have one value per value of 'materials'");
  for (const double h : d.thickness)
    if (!(std::isfinite(h) && h > 0.0)) invalid(g.item("thickness") + " must be finite and positive");
  std::vector<std::int32_t> held;
  for (const auto t : tags) {
    const auto k = std::find(held.begin(), held.end(), t) - held.begin();
    d.material.push_back(static_cast<std::int32_t>(k));
    if (static_cast<std::size_t>(k) < held.size()) continue;
    held.push_back(t);
    const auto layer = std::find_if(m.layer_materials.begin(), m.layer_materials.end(),
                                    [&](const LayerMaterial& x) { return x.tag == t; });
    if (layer != m.layer_materials.end()) {
      std::visit([&](const auto& x) { d.materials.emplace_back(x); }, layer->data);
      continue;
    }
    const auto it = std::find_if(m.materials.begin(), m.materials.end(),
                                 [&](const NDMaterial& x) { return !is_section(x) && x.tag == t; });
    if (it == m.materials.end())
      invalid(g.item("materials") + " names material " + std::to_string(t) + ", which /materials/nd does not have");
    const auto* elastic = std::get_if<ElasticIsotropicData>(&it->data);
    if (!elastic)
      unsupported(g.item("materials") + " names material " + std::to_string(t) + " (" + material_type_name(*it) + ")",
                  "ElasticIsotropic, PlasticDamageConcrete, SmearedRebar and PlasticSteel as layers");
    d.materials.emplace_back(*elastic);
  }
  return d;
}

// /sections/<tag> (schema 1.1): `section Elastic tag E A Iz Iy G J` (3D).
void read_sections(Group& root, Model& m) {
  auto secs = root.optional_group("sections");
  if (!secs) return;
  require_1_1(m, "/sections");
  // Sections made of other sections (Aggregator, Parallel; schema 1.6) are resolved after the
  // others: each holds copies of its parts, so a part must be complete first.
  struct Composite {
    std::int32_t tag;
    std::string path;
    bool parallel;
    std::vector<std::int32_t> parts;  // the section tags it names
    AggregatorSectionData aggregator;
    Metadata meta;
  };
  std::vector<Composite> composites;
  for (const auto& name : secs->children()) {
    NDMaterial sec;
    sec.tag = parse_tag(name, secs->path());
    Group g = secs->group(name);
    const std::string type = g.attr_string("type");
    if (type == "Aggregator" || type == "Parallel") {
      require_1_6(m, g.path() + " (type " + quoted(type) + ")");
      Composite c;
      c.tag = sec.tag;
      c.path = g.path();
      c.parallel = type == "Parallel";
      if (c.parallel) {
        c.parts = g.dataset_int("sections").data;
        if (c.parts.size() < 2) invalid(g.item("sections") + " must name at least two sections");
      } else {
        c.parts = {g.attr_int("section")};
        const auto mats = g.dataset_int("materials").data;
        c.aggregator.codes = g.dataset_int("responses").data;
        if (mats.empty()) invalid(g.item("materials") + " must name at least one uniaxial material");
        if (mats.size() != c.aggregator.codes.size())
          invalid(g.item("responses") + " must have one entry per entry of 'materials'");
        for (std::size_t i = 0; i < mats.size(); ++i) {
          const auto code = c.aggregator.codes[i];
          if (code < 1 || code > 6)
            invalid(g.item("responses") + " holds " + std::to_string(code) +
                    ": a response is 1 (Mz), 2 (P), 3 (Vy), 4 (My), 5 (Vz) or 6 (T)");
          for (std::size_t j = 0; j < i; ++j)
            if (c.aggregator.codes[j] == code)
              invalid(g.item("responses") + " names response " + std::to_string(code) + " twice");
          const auto it = std::find_if(m.uniaxial.begin(), m.uniaxial.end(),
                                       [&](const UniaxialMaterial& u) { return u.tag == mats[i]; });
          if (it == m.uniaxial.end())
            invalid(g.item("materials") + " names uniaxial material " + std::to_string(mats[i]) +
                    ", which /materials/uniaxial does not have");
          c.aggregator.additions.push_back(it->data);
        }
      }
      c.meta = read_meta(g);
      g.finish();
      composites.push_back(std::move(c));
      continue;
    }
    if (type == "Fiber") {
      require_1_4(m, g.path() + " (type \"Fiber\")");
      FiberSection3dData d;
      d.GJ = g.attr_double("GJ");
      if (!(std::isfinite(d.GJ) && d.GJ > 0.0)) invalid(g.attr_item("GJ") + " must be finite and positive");
      if (const auto cc = g.opt_attr_int("compute_centroid")) {
        if (*cc != 0 && *cc != 1) invalid(g.attr_item("compute_centroid") + " must be 0 or 1");
        d.centroid = *cc == 1;
      }
      d.fibers = g.dataset_double("fibers", 3).data;
      const auto tags = g.dataset_int("fiber_materials").data;
      if (tags.empty()) invalid(g.item("fibers") + " must hold at least one fiber");
      if (d.fibers.size() != 3 * tags.size())
        invalid(g.item("fiber_materials") + " must have one entry per row of 'fibers'");
      for (std::size_t i = 0; i < tags.size(); ++i) {
        for (int k = 0; k < 3; ++k) require_finite(d.fibers[3 * i + static_cast<std::size_t>(k)], g.item("fibers"));
        if (!(d.fibers[3 * i + 2] > 0.0)) invalid(g.item("fibers") + ": fiber areas must be positive");
      }
      // Each fiber's uniaxial material, resolved: the section holds its own parameter sets.
      std::vector<std::int32_t> held;
      for (const auto t : tags) {
        std::size_t k = 0;
        while (k < held.size() && held[k] != t) ++k;
        if (k == held.size()) {
          const auto it = std::find_if(m.uniaxial.begin(), m.uniaxial.end(),
                                       [&](const UniaxialMaterial& u) { return u.tag == t; });
          if (it == m.uniaxial.end())
            invalid(g.item("fiber_materials") + " names uniaxial material " + std::to_string(t) +
                    ", which /materials/uniaxial does not have");
          held.push_back(t);
          d.materials.push_back(it->data);
        }
        d.material.push_back(static_cast<std::int32_t>(k));
      }
      sec.data = std::move(d);
      sec.meta = read_meta(g);
      g.finish();
      m.materials.push_back(std::move(sec));
      continue;
    }
    if (type == "ElasticMembranePlate") {
      require_1_24(m, g.path() + " (type \"ElasticMembranePlate\")");
      ElasticShellSectionData d;
      d.E = g.attr_double("E");
      d.nu = g.attr_double("nu");
      d.h = g.attr_double("h");
      d.rho = g.attr_double("rho");
      d.Ep_mod = g.opt_attr_double("Ep_mod").value_or(1.0);
      const std::array<std::pair<const char*, double>, 3> positive = {{{"E", d.E}, {"h", d.h}, {"Ep_mod", d.Ep_mod}}};
      for (const auto& [k, v] : positive)
        if (!(std::isfinite(v) && v > 0.0)) invalid(g.attr_item(k) + " must be finite and positive");
      if (!(d.nu > -1.0 && d.nu < 0.5)) invalid(g.attr_item("nu") + " must lie between -1 and 0.5");
      if (!(std::isfinite(d.rho) && d.rho >= 0.0)) invalid(g.attr_item("rho") + " must be finite and >= 0");
      sec.data = d;
      sec.meta = read_meta(g);
      g.finish();
      m.materials.push_back(std::move(sec));
      continue;
    }
    if (type == "LayeredShell") {
      require_1_25(m, g.path() + " (type \"LayeredShell\")");
      sec.data = read_layered_shell(g, m);
      sec.meta = read_meta(g);
      g.finish();
      m.materials.push_back(std::move(sec));
      continue;
    }
    if (type != "Elastic")
      unsupported("section type " + quoted(type) + " in " + g.path(),
                  "Elastic, Fiber, Aggregator, Parallel, ElasticMembranePlate, LayeredShell");
    ElasticSection3dData d;
    d.E = g.attr_double("E");
    d.A = g.attr_double("A");
    d.Iz = g.attr_double("Iz");
    d.Iy = g.attr_double("Iy");
    d.G = g.attr_double("G");
    d.J = g.attr_double("J");
    const std::array<std::pair<const char*, double>, 6> values = {
        {{"E", d.E}, {"A", d.A}, {"Iz", d.Iz}, {"Iy", d.Iy}, {"G", d.G}, {"J", d.J}}};
    for (const auto& [k, v] : values)
      if (!(std::isfinite(v) && v > 0.0)) invalid(g.attr_item(k) + " must be finite and positive");
    sec.data = d;
    sec.meta = read_meta(g);
    g.finish();
    m.materials.push_back(std::move(sec));
  }
  // Resolve the composites: one whose parts are all read becomes a section; repeat until none
  // is left. What cannot be resolved names a missing section, itself, or a cycle.
  auto find_section = [&](std::int32_t tag) -> const NDMaterial* {
    for (const auto& mat : m.materials)
      if (is_section(mat) && mat.tag == tag) return &mat;
    return nullptr;
  };
  auto is_composite = [&](std::int32_t tag) {
    return std::any_of(composites.begin(), composites.end(), [&](const Composite& c) { return c.tag == tag; });
  };
  for (const auto& c : composites)
    for (const auto t : c.parts)
      if (!find_section(t) && !is_composite(t))
        invalid(c.path + " names section " + std::to_string(t) + ", which /sections does not have");
  while (!composites.empty()) {
    bool progress = false;
    for (std::size_t k = 0; k < composites.size();) {
      Composite& c = composites[k];
      if (!std::all_of(c.parts.begin(), c.parts.end(), [&](std::int32_t t) { return find_section(t) != nullptr; })) {
        ++k;
        continue;
      }
      NDMaterial sec;
      sec.tag = c.tag;
      sec.meta = c.meta;
      if (c.parallel) {
        ParallelSectionData d;
        for (const auto t : c.parts) d.sections.push_back(std::make_shared<const NDMaterial>(*find_section(t)));
        sec.data = std::move(d);
      } else {
        const NDMaterial& base = *find_section(c.parts[0]);
        // An Elastic or a Fiber section already has P, Mz, My and T.
        if (std::holds_alternative<ElasticSection3dData>(base.data) || std::holds_alternative<FiberSection3dData>(base.data))
          for (const auto code : c.aggregator.codes)
            if (code == 1 || code == 2 || code == 4 || code == 6)
              invalid(c.path + "/responses names response " + std::to_string(code) + ", which its base section " +
                      std::to_string(base.tag) + " already has");
        c.aggregator.base = std::make_shared<const NDMaterial>(base);
        sec.data = std::move(c.aggregator);
      }
      m.materials.push_back(std::move(sec));
      composites.erase(composites.begin() + static_cast<std::ptrdiff_t>(k));
      progress = true;
    }
    if (!progress)
      invalid(composites.front().path + " is part of a cycle of sections (a section that contains itself)");
  }
  secs->finish();
}

// /transformations/<tag> (schema 1.1): `geomTransf Linear|PDelta|Corotational tag vecxz
// [-jntOffset dXi dYi dZi dXj dYj dZj]`.
void read_transformations(Group& root, Model& m,
                          std::map<std::int32_t, ElementGroup::Beam>& transformations) {
  auto ts = root.optional_group("transformations");
  if (!ts) return;
  require_1_1(m, "/transformations");
  for (const auto& name : ts->children()) {
    const std::int32_t tag = parse_tag(name, ts->path());
    Group g = ts->group(name);
    ElementGroup::Beam b;
    b.transformation = tag;
    const std::string type = g.attr_string("type");
    if (type == "Linear") b.transf = 0;
    else if (type == "PDelta") b.transf = 1;
    else if (type == "Corotational") b.transf = 2;  // refused by check_supported until ported
    else invalid(g.attr_item("type") + ": " + quoted(type) + " is not Linear, PDelta or Corotational");
    const auto v = g.attr_double_array("vecxz", 3);
    require_finite(v, g.attr_item("vecxz"));
    if (v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0) invalid(g.attr_item("vecxz") + " must not be zero");
    b.vecxz = {v[0], v[1], v[2]};
    for (const char* k : {"joint_offset_i", "joint_offset_j"}) {
      if (!g.has_attr(k)) continue;
      const auto o = g.attr_double_array(k, 3);
      require_finite(o, g.attr_item(k));
      auto& dst = std::string(k) == "joint_offset_i" ? b.offset_i : b.offset_j;
      dst = {o[0], o[1], o[2]};
    }
    g.finish();
    transformations[tag] = b;
  }
  ts->finish();
}

// A Cable group's own data (schema 1.26); io::check_supported checks the values.
void read_cable(Group& g, ElementGroup::Cable& c) {
  c.EA = finite_attr(g, "EA");
  c.rho = finite_attr(g, "rho");
  c.compression = g.opt_attr_bool("compression").value_or(false);
  if (const auto t = g.opt_dataset_double("tension")) {
    require_finite(t->data, g.item("tension"));
    if (t->data.empty()) invalid(g.item("tension") + " must have one value, or one per element");
    c.tension = t->data;
  }
}

// `element twoNodeLink tag i j -mat m1 .. -dir d1 .. <-orient x1 x2 x3 yp1 yp2 yp3>` (schema 1.26); io::check_supported checks
// the values.
void read_link(Group& g, const Model& m, ElementGroup::Link& l) {
  for (const auto d : g.dataset_int("directions").data) l.directions.push_back(d - 1);
  const auto laws = g.dataset_int("materials").data;
  if (l.directions.empty()) invalid(g.item("directions") + " must name at least one direction");
  if (laws.size() != l.directions.size()) invalid(g.item("materials") + " must have one value per value of 'directions'");
  for (const auto t : laws) {
    const auto it = std::find_if(m.uniaxial.begin(), m.uniaxial.end(), [&](const UniaxialMaterial& u) { return u.tag == t; });
    if (it == m.uniaxial.end())
      invalid(g.item("materials") + " names uniaxial material " + std::to_string(t) + ", which /materials/uniaxial does not have");
    l.laws.push_back(it->data);
  }
  for (const char* k : {"x", "yp"}) {
    if (!g.has_attr(k)) continue;
    const auto a = g.attr_double_array(k, 3);
    require_finite(a, g.attr_item(k));
    (k[0] == 'x' ? l.x : l.y) = std::array<double, 3>{a[0], a[1], a[2]};
  }
  l.position = finite_attr_or(g, "position", 0.5);
}

void read_elements(Group& root, Model& m, const std::map<std::int32_t, ElementGroup::Beam>& transformations,
                   const Block* block = nullptr) {
  Group els = root.group("elements");
  for (const auto& id : els.children()) {
    Group g = els.group(id);
    ElementGroup eg;
    eg.id = id;
    const std::string type = g.attr_string("type");
    if (type == "stdBrick") eg.type = ElementType::StdBrick;
    else if (type == "SSPbrick") eg.type = ElementType::SSPbrick;
    else if (type == "FourNodeTetrahedron") eg.type = ElementType::FourNodeTetrahedron;
    else if (type == "TenNodeTetrahedron") eg.type = ElementType::TenNodeTetrahedron;
    else if (type == "FourNodeShell") eg.type = ElementType::FourNodeShell;
    else if (type == "ThreeNodeShell") eg.type = ElementType::ThreeNodeShell;
    else if (type == "dispBeamColumn") eg.type = ElementType::DispBeamColumn;
    else if (type == "forceBeamColumn") eg.type = ElementType::ForceBeamColumn;
    else if (type == "trussSection") eg.type = ElementType::TrussSection;
    else if (type == "PML") eg.type = ElementType::PML;
    else if (type == "EmbeddedNodeContact") eg.type = ElementType::EmbeddedNodeContact;
    else if (type == "NodeContact") eg.type = ElementType::NodeContact;
    else if (type == "Cable") eg.type = ElementType::Cable;
    else if (type == "Link") eg.type = ElementType::Link;
    else unsupported("element type " + quoted(type) + " in " + g.path(),
                     "stdBrick, SSPbrick, FourNodeTetrahedron, TenNodeTetrahedron, FourNodeShell, ThreeNodeShell, "
                     "dispBeamColumn, forceBeamColumn, trussSection, PML, EmbeddedNodeContact, NodeContact, Cable, Link");
    if (is_tetrahedron(eg.type)) require_1_23(m, g.path() + " (type " + quoted(type) + ")");
    if (is_shell(eg.type)) require_1_24(m, g.path() + " (type " + quoted(type) + ")");

    if (eg.type == ElementType::EmbeddedNodeContact || eg.type == ElementType::NodeContact) {
      // OpenSees' `element EmbeddedNodeContact tag Cnode R1 R2 R3 R4 Kn Kt mu <-orient x y z> <-intType t>`
      // (pull request #1828; schema 1.21); without springs when `solved` (1.27). NodeContact (1.27): a gap or a stop between
      // two nodes, always solved.
      const bool pair = eg.type == ElementType::NodeContact;
      (pair ? require_1_27 : require_1_21)(m, g.path() + " (type " + quoted(type) + ")");
      if (block) unsupported(g.path() + " (" + type + ") read in blocks (--distributed)", "one process per model file");
      auto& ct = eg.contact;
      if (!pair) {
        if (g.has_attr("solved")) require_1_27(m, g.attr_item("solved"));
        ct.solved = g.opt_attr_bool("solved").value_or(false);
        const auto stiffness = [&](const char* name) {
          if (ct.solved && !g.has_attr(name)) return 0.0;
          const double k = g.attr_double(name);
          if (!(std::isfinite(k) && k > 0.0)) invalid(g.attr_item(name) + " must be finite and > 0");
          return k;
        };
        ct.Kn = stiffness("Kn");
        ct.Kt = stiffness("Kt");
        ct.int_type = g.opt_attr_int("int_type").value_or(0);
        if (ct.int_type != 0 && ct.int_type != 1) invalid(g.attr_item("int_type") + " must be 0 (implicit) or 1 (IMPL-EX)");
      }
      ct.mu = pair ? g.opt_attr_double("mu").value_or(0.0) : g.attr_double("mu");
      if (!(std::isfinite(ct.mu) && ct.mu >= 0.0)) invalid(g.attr_item("mu") + " must be finite and >= 0");
      auto tags = g.dataset_tags("tags");
      auto conn = g.dataset_tags("connectivity", pair ? 2 : 5);
      if (conn.rows() != tags.rows()) invalid(g.path() + ": tags and connectivity must have the same number of rows");
      const std::size_t rows = static_cast<std::size_t>(tags.rows());
      // Each element's normal, normalized as OpenSees' command does (x / |x|); equal normals share an index.
      const char* const normals = pair ? "normals" : "orient";
      std::vector<double> orient(3 * rows, 0.0);
      for (std::size_t e = 0; e < rows; ++e) orient[3 * e] = 1.0;
      const auto o = pair ? std::optional(g.dataset_double(normals, 3)) : g.opt_dataset_double(normals, 3);
      if (o) {
        if (static_cast<std::size_t>(o->rows()) != rows) invalid(g.path() + "/" + normals + " must have one row per element");
        require_finite(o->data, g.path() + "/" + normals);
        orient = o->data;
      }
      if (const auto gaps = pair ? g.opt_dataset_double("gaps") : std::nullopt) {
        if (gaps->data.size() != rows) invalid(g.path() + "/gaps must have one value per element");
        for (std::size_t e = 0; e < rows; ++e)
          if (!(std::isfinite(gaps->data[e]) && gaps->data[e] >= 0.0))
            invalid(g.path() + "/gaps: element " + std::to_string(tags.data[e]) + ": a gap must be finite and >= 0");
        ct.gaps = gaps->data;
      }
      std::map<std::array<double, 3>, std::int32_t> index_of;
      ct.orient_of.resize(rows);
      for (std::size_t e = 0; e < rows; ++e) {
        const double x = orient[3 * e], y = orient[3 * e + 1], z = orient[3 * e + 2];
        const double norm = std::sqrt(x * x + y * y + z * z);
        if (norm < 1.0e-12) invalid(g.path() + "/" + normals + ": element " + std::to_string(tags.data[e]) + " has a zero normal");
        const std::array<double, 3> n{x / norm, y / norm, z / norm};
        const auto [it, fresh] = index_of.emplace(n, static_cast<std::int32_t>(ct.orients.size()));
        if (fresh) ct.orients.push_back(n);
        ct.orient_of[e] = it->second;
      }
      eg.tags = std::move(tags.data);
      eg.connectivity = std::move(conn.data);
      eg.meta = read_meta(g);
      g.finish();
      m.elements.push_back(std::move(eg));
      continue;
    }

    if (eg.type == ElementType::PML) {
      // OpenSees' `element PML tag n1..n8 matTag thick Box|General p1..p6 [-Newmark g b e k]
      // [-alphabeta a0 b0 | -m m -R R [-Cp Cp]]` (schema 1.20).
      require_1_20(m, g.path() + " (type \"PML\")");
      eg.material = g.attr_int("material");
      auto& pm = eg.pml;
      pm.thickness = g.attr_double("thickness");
      if (!(std::isfinite(pm.thickness) && pm.thickness > 0.0)) invalid(g.attr_item("thickness") + " must be finite and > 0");
      const std::string mt = g.attr_string("mesh_type");
      if (mt == "General") pm.mesh_type = 0;
      else if (mt == "Box") pm.mesh_type = 1;
      else invalid(g.attr_item("mesh_type") + " must be \"General\" or \"Box\", not " + quoted(mt));
      const auto mp = g.attr_double_array("mesh_parameters", 6);
      require_finite(mp, g.attr_item("mesh_parameters"));
      for (int i = 0; i < 6; ++i) pm.mesh_parameters[static_cast<std::size_t>(i)] = mp[static_cast<std::size_t>(i)];
      if (pm.mesh_type == 1 && !(mp[3] > 0.0 && mp[4] > 0.0 && mp[5] > 0.0))
        invalid(g.attr_item("mesh_parameters") + ": the Box's L, W and H must be > 0");
      const auto a0 = g.opt_attr_double("alpha0");
      const auto b0 = g.opt_attr_double("beta0");
      if (a0.has_value() != b0.has_value()) invalid(g.path() + ": give alpha0 and beta0 together");
      const bool given_mr = g.has_attr("m") || g.has_attr("R") || g.has_attr("Cp");
      if (a0 && given_mr) invalid(g.path() + ": give alpha0 and beta0, or m, R and Cp, not both");
      if (a0) {
        require_finite(*a0, g.attr_item("alpha0"));
        require_finite(*b0, g.attr_item("beta0"));
        if (!(*a0 >= 0.0 && *b0 >= 0.0)) invalid(g.path() + ": alpha0 and beta0 must be >= 0");
        pm.alpha_beta = true;
        pm.alpha0 = *a0;
        pm.beta0 = *b0;
      }
      if (const auto v = g.opt_attr_double("m")) {
        if (!(std::isfinite(*v) && *v > 0.0)) invalid(g.attr_item("m") + " must be finite and > 0");
        pm.m = *v;
      }
      if (const auto v = g.opt_attr_double("R")) {
        if (!(std::isfinite(*v) && *v > 0.0 && *v < 1.0)) invalid(g.attr_item("R") + " must be in (0, 1)");
        pm.R = *v;
      }
      if (const auto v = g.opt_attr_double("Cp")) {
        if (!(std::isfinite(*v) && *v > 0.0)) invalid(g.attr_item("Cp") + " must be finite and > 0");
        pm.Cp = *v;
      }
      if (g.has_attr("newmark")) {
        const auto nm = g.attr_double_array("newmark", 4);
        require_finite(nm, g.attr_item("newmark"));
        if (!(nm[0] > 0.0 && nm[1] > 0.0)) invalid(g.attr_item("newmark") + ": gamma and beta must be > 0");
        for (int i = 0; i < 4; ++i) pm.newmark[static_cast<std::size_t>(i)] = nm[static_cast<std::size_t>(i)];
      }
      auto tags = g.dataset_tags("tags");
      auto conn = g.dataset_tags("connectivity", 8);
      if (conn.rows() != tags.rows()) invalid(g.path() + ": tags and connectivity must have the same number of rows");
      eg.tags = std::move(tags.data);
      eg.connectivity = std::move(conn.data);
      eg.meta = read_meta(g);
      g.finish();
      if (block) block->out->element_begin.push_back(0), block->out->elements.push_back(static_cast<std::int64_t>(eg.size()));
      m.elements.push_back(std::move(eg));
      continue;
    }

    if (eg.type == ElementType::Cable || eg.type == ElementType::Link) {
      require_1_26(m, g.path() + " (type " + quoted(type) + ")");
      if (eg.type == ElementType::Cable) read_cable(g, eg.cable);
      else read_link(g, m, eg.link);
      auto tags = g.dataset_tags("tags");
      auto conn = g.dataset_tags("connectivity", 2);
      if (conn.rows() != tags.rows()) invalid(g.path() + ": tags and connectivity must have the same number of rows");
      eg.tags = std::move(tags.data);
      eg.connectivity = std::move(conn.data);
      if (eg.cable.tension.size() > 1 && eg.cable.tension.size() != eg.size())
        invalid(g.item("tension") + " must have one value, or one per element");
      // The DOFs of the group's nodes: the first node's; the element checks require as many of the others.
      if (!eg.connectivity.empty()) {
        const auto it = std::find(m.nodes.tags.begin(), m.nodes.tags.end(), eg.connectivity[0]);
        if (it != m.nodes.tags.end())
          eg.cable.node_ndf = eg.link.node_ndf = m.nodes.ndf[static_cast<std::size_t>(it - m.nodes.tags.begin())];
      }
      eg.meta = read_meta(g);
      g.finish();
      if (block) block->out->element_begin.push_back(0), block->out->elements.push_back(static_cast<std::int64_t>(eg.size()));
      m.elements.push_back(std::move(eg));
      continue;
    }

    if (eg.type == ElementType::TrussSection) {
      // `element trussSection tag i j secTag [-rho rho] [-cMass flag] [-doRayleigh flag]` (schema 1.7).
      require_1_7(m, g.path() + " (type \"trussSection\")");
      eg.material = g.attr_int("section");
      if (const auto rho = g.opt_attr_double("rho")) {
        if (!(std::isfinite(*rho) && *rho >= 0.0)) invalid(g.attr_item("rho") + " must be finite and >= 0");
        eg.truss.rho = *rho;
      }
      eg.truss.consistent_mass = g.opt_attr_bool("consistent_mass").value_or(false);
      eg.truss.do_rayleigh = g.opt_attr_bool("do_rayleigh").value_or(false);
      auto tags = g.dataset_tags("tags");
      auto conn = g.dataset_tags("connectivity", 2);
      if (conn.rows() != tags.rows()) invalid(g.path() + ": tags and connectivity must have the same number of rows");
      eg.tags = std::move(tags.data);
      eg.connectivity = std::move(conn.data);
      // The DOFs of the group's nodes: the first node's (the element check below requires every
      // node of the group to have as many; 3 or 6 are what a build runs).
      if (!eg.connectivity.empty()) {
        const auto it = std::find(m.nodes.tags.begin(), m.nodes.tags.end(), eg.connectivity[0]);
        if (it != m.nodes.tags.end())
          eg.truss.node_ndf = m.nodes.ndf[static_cast<std::size_t>(it - m.nodes.tags.begin())];
      }
      eg.meta = read_meta(g);
      g.finish();
      if (block) block->out->element_begin.push_back(0), block->out->elements.push_back(static_cast<std::int64_t>(eg.size()));
      m.elements.push_back(std::move(eg));
      continue;
    }

    if (is_beam(eg.type)) {
      if (eg.type == ElementType::ForceBeamColumn) require_1_3(m, g.path() + " (type \"forceBeamColumn\")");
      else require_1_1(m, g.path() + " (type \"dispBeamColumn\")");
      eg.material = g.attr_int("section");
      const std::int32_t t = g.attr_int("transformation");
      const auto it = transformations.find(t);
      if (it == transformations.end())
        invalid(g.attr_item("transformation") + ": transformation " + std::to_string(t) + " does not exist");
      eg.beam = it->second;
      eg.beam.points = g.attr_int("integration_points");
      const auto density = g.opt_attr_double("density");
      const auto mpl = g.opt_attr_double("mass_per_length");
      if (density && mpl) invalid(g.path() + ": give density or mass_per_length, not both");
      if (density) {
        if (!(std::isfinite(*density) && *density >= 0.0)) invalid(g.attr_item("density") + " must be finite and >= 0");
        eg.beam.density = *density;
      }
      if (mpl) {
        if (!(std::isfinite(*mpl) && *mpl >= 0.0)) invalid(g.attr_item("mass_per_length") + " must be finite and >= 0");
        eg.beam.mass_per_length = *mpl;
      }
      eg.beam.consistent_mass = g.opt_attr_bool("consistent_mass").value_or(false);
      if (eg.type == ElementType::ForceBeamColumn) {
        // The element iteration (Femora's -iter maxIters tol; OpenSees' defaults 10 and 1e-12).
        if (const auto it_max = g.opt_attr_int("max_iterations")) {
          if (*it_max < 1) invalid(g.attr_item("max_iterations") + " must be >= 1");
          eg.beam.max_iterations = *it_max;
        }
        if (const auto tol = g.opt_attr_double("tolerance")) {
          if (!(std::isfinite(*tol) && *tol > 0.0)) invalid(g.attr_item("tolerance") + " must be finite and > 0");
          eg.beam.tolerance = *tol;
        }
      }
      const int nn = node_count(eg);
      auto tags = g.dataset_tags("tags");
      auto conn = g.dataset_tags("connectivity", nn);
      if (conn.rows() != tags.rows()) invalid(g.path() + ": tags and connectivity must have the same number of rows");
      eg.tags = std::move(tags.data);
      eg.connectivity = std::move(conn.data);
      eg.meta = read_meta(g);
      g.finish();
      if (block) block->out->element_begin.push_back(0), block->out->elements.push_back(static_cast<std::int64_t>(eg.size()));
      m.elements.push_back(std::move(eg));
      continue;
    }

    if (is_shell(eg.type)) {
      eg.material = g.attr_int("section");
      if (g.has_attr("local_axis")) {
        const auto a = g.attr_double_array("local_axis", 3);
        require_finite(a, g.attr_item("local_axis"));
        if (a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0)
          invalid(g.attr_item("local_axis") + " is zero; omit it for the elements' default");
        eg.shell.axis = {a[0], a[1], a[2]};
      }
    } else {
      eg.material = g.attr_int("material");
      const auto b = g.attr_double_array("body_force", 3);
      require_finite(b, g.attr_item("body_force"));
      eg.body_force = {b[0], b[1], b[2]};
    }
    if (is_shell(eg.type)) {
      eg.lumped = true;
    } else if (eg.type != ElementType::SSPbrick) {
      eg.lumped = g.opt_attr_bool("lumped").value_or(false);
    } else {
      if (g.has_attr("lumped")) {
        invalid(g.attr_item("lumped") + ": SSPbrick always lumps its mass; omit the attribute");
      }
      eg.lumped = true;
    }
    const int nn = node_count(eg);
    const std::int64_t rows = g.dataset_rows("tags");
    if (g.dataset_rows("connectivity", nn) != rows) {
      invalid(g.path() + ": tags and connectivity must have the same number of rows");
    }
    const auto [begin, end] = block ? block_rows(rows, block->part, block->parts) : std::pair<std::int64_t, std::int64_t>{0, rows};
    if (block) block->out->element_begin.push_back(begin), block->out->elements.push_back(rows);
    eg.tags = g.dataset_tags_rows("tags", 0, begin, end).data;
    eg.connectivity = g.dataset_tags_rows("connectivity", nn, begin, end).data;
    eg.meta = read_meta(g);
    g.finish();
    m.elements.push_back(std::move(eg));
  }
  els.finish();
  if (m.elements.empty()) invalid("/elements: the model has no element groups");
  // Cable, Link, EmbeddedNodeContact and NodeContact groups carry all their data themselves: their material is one without data,
  // added here (after the largest material tag). The contacts' geometry is checked too: host tetrahedra (degenerate ones are
  // invalid, OpenSees' relative test on det J), pairs whose gap is the nodes' distance.
  const auto own_data = [](const ElementGroup& g) {
    return g.type == ElementType::Cable || g.type == ElementType::Link || g.type == ElementType::EmbeddedNodeContact ||
           g.type == ElementType::NodeContact;
  };
  if (std::any_of(m.elements.begin(), m.elements.end(), own_data)) {
    std::unordered_map<Tag, std::size_t> row_of;
    for (std::size_t i = 0; i < m.nodes.size(); ++i) row_of.emplace(m.nodes.tags[i], i);
    const std::size_t ndm = m.nodes.size() > 0 ? m.nodes.coords.size() / m.nodes.size() : 3;
    std::int32_t none_tag = 0;
    for (const auto& mt : m.materials)
      if (!is_section(mt)) none_tag = std::max(none_tag, mt.tag);
    for (const auto& layer : m.layer_materials) none_tag = std::max(none_tag, layer.tag);
    ++none_tag;
    for (auto& g : m.elements) {
      if (own_data(g)) g.material = none_tag;
      if (g.type == ElementType::NodeContact && g.contact.gaps.empty() && ndm == 3) {
        for (std::size_t e = 0; e < g.size(); ++e) {
          const auto a = row_of.find(g.connectivity[2 * e]), b = row_of.find(g.connectivity[2 * e + 1]);
          if (a == row_of.end() || b == row_of.end()) continue;  // reported by the element checks
          double gap = 0.0, scale = 1.0;
          for (std::size_t j = 0; j < 3; ++j) {
            const double xa = m.nodes.coords[3 * a->second + j], xb = m.nodes.coords[3 * b->second + j];
            gap += g.contact.orients[static_cast<std::size_t>(g.contact.orient_of[e])][j] * (xb - xa);
            scale = std::max({scale, std::abs(xa), std::abs(xb)});
          }
          if (gap < -1e-9 * scale)
            invalid("/elements/" + g.id + ": element " + std::to_string(g.tags[e]) + ": its second node lies " + std::to_string(-gap) +
                    " behind the first one along the normal; the normal goes from the first node to the second, or give 'gaps'");
        }
      }
      if (g.type != ElementType::EmbeddedNodeContact) continue;
      for (std::size_t e = 0; e < g.size(); ++e) {
        double x[5][3] = {};
        bool known = true;
        for (int a = 0; a < 5; ++a) {
          const auto it = row_of.find(g.connectivity[5 * e + static_cast<std::size_t>(a)]);
          if (it == row_of.end() || ndm != 3) {
            known = false;  // reported by the element checks
            break;
          }
          for (int j = 0; j < 3; ++j) x[a][j] = m.nodes.coords[3 * it->second + static_cast<std::size_t>(j)];
        }
        if (!known) continue;
        double J[3][3];
        for (int k = 0; k < 3; ++k)
          for (int j = 0; j < 3; ++j) J[j][k] = x[k + 2][j] - x[1][j];
        const double det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                           J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
        double scale = 0.0;
        for (int j = 0; j < 3; ++j)
          for (int k = 0; k < 3; ++k) scale = std::max(scale, std::fabs(J[j][k]));
        if (scale <= 0.0 || std::fabs(det) <= 1.0e-12 * scale * scale * scale)
          invalid("/elements/" + g.id + ": element " + std::to_string(g.tags[e]) +
                  " has a degenerate host tetrahedron (zero volume)");
      }
    }
    m.materials.push_back({none_tag, NoMaterialData{}, {}});
  }
}

// /interfaces/piles/<index> (schema 1.12; n_peri, n_long 1.15): pile-soil interfaces, set up by the run.
void read_interfaces(Group& root, Model& m, const Block* block = nullptr) {
  auto ifs = root.optional_group("interfaces");
  if (!ifs) return;
  require_1_12(m, ifs->path());
  for (const auto& c : ifs->children())
    if (c != "piles") unsupported(ifs->path() + "/" + c, "the interface type piles (schema/v0/README.md 3.6.1)");
  auto piles = ifs->optional_group("piles");
  ifs->finish();
  if (!piles) return;
  if (block) unsupported(piles->path() + " in a model read in blocks (the distributed setup of a run on several processes)",
                         "the whole-model reading (`femorax run --whole-model`)");
  std::map<Tag, ElementType> type_of;
  for (const auto& g : m.elements)
    for (const auto t : g.tags) type_of[t] = g.type;
  std::map<Tag, std::string> owner;  // a beam's interface
  for (const auto& idx : piles->children()) {
    auto g = piles->group(idx);
    PileInterface pi;
    pi.name = g.opt_attr_string("name").value_or(idx);
    pi.radius = g.attr_double("radius");
    pi.elements = g.dataset_tags("elements").data;
    if (auto b = g.opt_dataset_tags("bricks")) pi.bricks = b->data;
    if (auto v = g.opt_attr_int("n_peri")) {
      require_1_15(m, g.attr_item("n_peri"));
      if (*v < 3) invalid(g.attr_item("n_peri") + ": " + std::to_string(*v) + " must be at least 3");
      pi.n_peri = static_cast<int>(*v);
    }
    if (auto v = g.opt_attr_int("n_long")) {
      require_1_15(m, g.attr_item("n_long"));
      if (*v < 1) invalid(g.attr_item("n_long") + ": " + std::to_string(*v) + " must be at least 1");
      pi.n_long = static_cast<int>(*v);
    }
    g.finish();
    if (!(pi.radius > 0.0)) invalid(g.path() + "/radius: " + std::to_string(pi.radius) + " must be positive");
    if (pi.elements.empty()) invalid(g.path() + "/elements: no element");
    std::set<Tag> seen;
    for (const auto t : pi.elements) {
      const auto it = type_of.find(t);
      if (it == type_of.end()) invalid(g.path() + "/elements: element " + std::to_string(t) + " does not exist");
      if (!is_beam(it->second))
        invalid(g.path() + "/elements: element " + std::to_string(t) + " is not a dispBeamColumn or forceBeamColumn element");
      if (!seen.insert(t).second) invalid(g.path() + "/elements: element " + std::to_string(t) + " appears twice");
      const auto [o, fresh] = owner.emplace(t, g.path());
      if (!fresh) invalid(g.path() + "/elements: element " + std::to_string(t) + " is in " + o->second + " too");
    }
    std::set<Tag> seen_b;
    for (const auto t : pi.bricks) {
      const auto it = type_of.find(t);
      if (it == type_of.end()) invalid(g.path() + "/bricks: element " + std::to_string(t) + " does not exist");
      if (it->second != ElementType::StdBrick && it->second != ElementType::SSPbrick)
        invalid(g.path() + "/bricks: element " + std::to_string(t) + " is not a stdBrick or SSPbrick element");
      if (!seen_b.insert(t).second) invalid(g.path() + "/bricks: element " + std::to_string(t) + " appears twice");
    }
    m.pile_interfaces.push_back(std::move(pi));
  }
  piles->finish();
}

void read_mass(Group& root, Model& m) {
  auto g = root.optional_group("mass");
  if (!g) return;
  auto node = g->dataset_tags("node");
  auto dof = g->dataset_int("dof");
  auto value = g->dataset_double("value");
  g->finish();
  if (dof.rows() != node.rows() || value.rows() != node.rows()) {
    invalid("/mass: node, dof and value must have the same number of rows");
  }
  require_finite(value.data, "/mass/value");
  m.mass = {std::move(node.data), std::move(dof.data), std::move(value.data)};
}

void read_constraints(Group& root, Model& m) {
  auto c = root.optional_group("constraints");
  if (!c) return;
  for (const auto& kind : c->children()) {
    if (kind != "sp" && kind != "mp") invalid("unknown item " + c->item(kind));
  }
  if (auto sp = c->optional_group("sp")) {
    for (const auto& t : sp->children()) {
      if (t != "fix") unsupported("SP constraint " + quoted(t) + " (" + sp->item(t) + ")", "fix");
    }
    if (auto fix = sp->optional_group("fix")) {
      auto node = fix->dataset_tags("node");
      auto dof = fix->dataset_int("dof");
      fix->finish();
      if (dof.rows() != node.rows()) invalid("/constraints/sp/fix: node and dof differ in length");
      m.fix = {std::move(node.data), std::move(dof.data)};
    }
    sp->finish();
  }
  if (auto mp = c->optional_group("mp")) {
    for (const auto& t : mp->children()) {
      if (t != "equal_dof" && t != "rigid_link" && t != "rigid_diaphragm" && t != "embedded_node") {
        unsupported("MP constraint " + quoted(t) + " (" + mp->item(t) + ")",
                    "equal_dof (equalDOF and the laminar boundary), rigid_link, rigid_diaphragm, embedded_node");
      }
    }
    if (auto rl = mp->optional_group("rigid_link")) {
      require_1_2(m, rl->path());
      auto master = rl->dataset_tags("master");
      auto slave = rl->dataset_tags("slave");
      auto type = rl->dataset_int("type");
      rl->finish();
      if (slave.rows() != master.rows() || type.rows() != master.rows())
        invalid("/constraints/mp/rigid_link: master, slave and type differ in length");
      for (std::size_t i = 0; i < master.data.size(); ++i) {
        const auto t = type.data[i];
        if (t != 1 && t != 2)
          invalid("/constraints/mp/rigid_link/type: " + std::to_string(t) + " must be 1 (beam) or 2 (bar)");
        m.rigid_links.push_back({t == 1 ? "beam" : "bar", master.data[i], slave.data[i]});
      }
    }
    if (auto rd = mp->optional_group("rigid_diaphragm")) {
      require_1_2(m, rd->path());
      for (const auto& name : rd->children()) {
        auto g = rd->group(name);
        RigidDiaphragm dg;
        dg.perp = g.attr_int("perp");
        dg.master = g.attr_tag("master");
        dg.slaves = g.dataset_tags("slaves").data;
        g.finish();
        if (dg.perp < 1 || dg.perp > 3)
          invalid(g.path() + ": perp must be 1, 2 or 3 (the axis normal to the plane), not " + std::to_string(dg.perp));
        if (dg.slaves.empty()) invalid(g.path() + ": the diaphragm has no slaves");
        m.rigid_diaphragms.push_back(std::move(dg));
      }
      rd->finish();
    }
    if (auto en = mp->optional_group("embedded_node")) {
      require_1_2(m, en->path());
      auto node = en->dataset_tags("node");
      auto host = en->dataset_tags("host");
      auto rot = en->dataset_int("rot");
      std::vector<Tag> corners;
      if (en->has_child("corners")) corners = en->dataset_tags("corners", 4).data;
      en->finish();
      if (host.rows() != node.rows() || rot.rows() != node.rows() ||
          (!corners.empty() && static_cast<std::int64_t>(corners.size()) != 4 * node.rows()))
        invalid("/constraints/mp/embedded_node: node, host, rot and corners differ in length");
      for (std::size_t i = 0; i < node.data.size(); ++i) {
        EmbeddedNode e;
        e.node = node.data[i];
        e.host = host.data[i];
        if (rot.data[i] != 0 && rot.data[i] != 1)
          invalid("/constraints/mp/embedded_node/rot: " + std::to_string(rot.data[i]) + " must be 0 or 1");
        e.rot = rot.data[i] == 1;
        if (e.host == -1) {
          if (corners.empty())
            invalid("/constraints/mp/embedded_node: node " + std::to_string(e.node) +
                    " has host -1 and needs its four corners (dataset corners)");
          for (int k = 0; k < 4; ++k) e.corners[static_cast<std::size_t>(k)] = corners[4 * i + static_cast<std::size_t>(k)];
        } else if (e.host <= 0) {
          invalid("/constraints/mp/embedded_node/host: " + std::to_string(e.host) +
                  " must be an element tag or -1 (with corners)");
        }
        m.embedded_nodes.push_back(e);
      }
    }
    if (auto eq = mp->optional_group("equal_dof")) {
      auto retained = eq->dataset_tags("retained");
      auto constrained = eq->dataset_tags("constrained");
      auto dof = eq->dataset_int("dof");
      std::vector<std::int32_t> command;
      if (eq->has_child("command")) {
        require_minor(m, 2, eq->item("command"));
        command = eq->dataset_int("command").data;
      }
      eq->finish();
      if (constrained.rows() != retained.rows() || dof.rows() != retained.rows()) {
        invalid("/constraints/mp/equal_dof: retained, constrained and dof differ in length");
      }
      if (!command.empty() && static_cast<std::int64_t>(command.size()) != retained.rows()) {
        invalid("/constraints/mp/equal_dof: command must have one entry per row");
      }
      m.equal_dof = {std::move(retained.data), std::move(constrained.data), std::move(dof.data),
                     std::move(command)};
    }
    mp->finish();
  }
  c->finish();
}

void read_damping(Group& root, Model& m) {
  auto d = root.optional_group("damping");
  if (!d) return;
  for (const auto& t : d->children()) {
    if (t != "rayleigh" && t != "uniform") {
      unsupported("damping type " + quoted(t) + " (" + d->item(t) + ")",
                  "per-region Rayleigh damping (/damping/rayleigh) and Uniform damping (/damping/uniform)");
    }
  }
  if (auto r = d->optional_group("rayleigh")) {
    for (const auto& id : ordered_children(*r)) {
      Group g = r->group(id);
      RayleighRegion reg;
      reg.id = id;
      reg.alphaM = g.attr_double("alphaM");
      reg.betaK = g.attr_double("betaK");
      reg.betaKinit = g.attr_double("betaKinit");
      reg.betaKcomm = g.attr_double("betaKcomm");
      for (double v : {reg.alphaM, reg.betaK, reg.betaKinit, reg.betaKcomm}) {
        require_finite(v, g.path() + " coefficients");
      }
      reg.elements = g.dataset_tags("elements").data;
      if (auto nodes = g.opt_dataset_tags("nodes")) {
        require_1_9(m, g.item("nodes"));
        reg.nodes = std::move(nodes->data);
      }
      reg.meta = read_meta(g);
      g.finish();
      m.rayleigh.push_back(std::move(reg));
    }
    r->finish();
  }
  if (auto u = d->optional_group("uniform")) {
    require_minor(m, 7, u->path() + " (Uniform damping)");
    for (const auto& id : ordered_children(*u)) {
      Group g = u->group(id);
      UniformDampingRegion reg;
      reg.id = id;
      reg.ratio = g.attr_double("ratio");
      reg.freq1 = g.attr_double("freq1");
      reg.freq2 = g.attr_double("freq2");
      if (auto v = g.opt_attr_double("activate_time")) reg.activate_time = *v;
      if (auto v = g.opt_attr_double("deactivate_time")) reg.deactivate_time = *v;
      reg.factor_series = g.opt_attr_int("factor_series");
      if (auto v = g.opt_attr_string("fit")) reg.fit = *v;
      reg.ratio_volume = g.opt_attr_double("ratio_volume");
      reg.ratio_shear = g.opt_attr_double("ratio_shear");
      const std::string where = g.path();
      for (const auto& [name, v] : {std::pair{"ratio_volume", reg.ratio_volume}, std::pair{"ratio_shear", reg.ratio_shear}}) {
        if (!v) continue;
        require_1_13(m, where + ": attribute '" + name + "' (per-group Uniform damping ratios)");
        require_finite(*v, where + " attributes");
        if (!(*v >= 0.0)) invalid(where + ": attribute '" + name + "' must not be negative");
      }
      for (double v : {reg.ratio, reg.freq1, reg.freq2, reg.activate_time, reg.deactivate_time}) {
        require_finite(v, where + " attributes");
      }
      if (!(reg.ratio > 0.0)) invalid(where + ": attribute 'ratio' must be positive");
      if (!(reg.freq1 > 0.0 && reg.freq2 > reg.freq1)) {
        invalid(where + ": the band needs 0 < freq1 < freq2, found " + std::to_string(reg.freq1) + " and " +
                std::to_string(reg.freq2));
      }
      if (!(reg.activate_time < reg.deactivate_time)) {
        invalid(where + ": activate_time must be before deactivate_time");
      }
      if (reg.fit != "femorax" && reg.fit != "opensees") {
        invalid(where + ": attribute 'fit' must be \"femorax\" or \"opensees\", found " + quoted(reg.fit));
      }
      reg.elements = g.dataset_tags("elements").data;
      reg.meta = read_meta(g);
      g.finish();
      m.uniform.push_back(std::move(reg));
    }
    u->finish();
  }
  d->finish();
}

void read_time_series(Group& root, Model& m) {
  auto ts = root.optional_group("time_series");
  if (!ts) return;
  for (const auto& name : ts->children()) {
    const std::int32_t tag = parse_tag(name, ts->path());
    Group g = ts->group(name);
    const std::string type = g.attr_string("type");
    if (type == "Constant" || type == "Linear") {
      require_1_8(m, g.path() + " (type " + quoted(type) + ")");
      SimpleSeries c;
      c.tag = tag;
      c.linear = type == "Linear";
      c.factor = g.opt_attr_double("factor").value_or(1.0);
      require_finite(c.factor, g.attr_item("factor"));
      c.meta = read_meta(g);
      g.finish();
      m.simple_series.push_back(std::move(c));
      continue;
    }
    if (type != "Path") unsupported("time series type " + quoted(type) + " in " + g.path(), "Path, Constant, Linear");
    PathSeries p;
    p.tag = tag;
    p.factor = g.opt_attr_double("factor").value_or(1.0);
    p.dt = g.opt_attr_double("dt");
    auto time = g.opt_dataset_double("time");
    p.values = g.dataset_double("values").data;
    p.use_last = g.opt_attr_bool("use_last").value_or(false);
    p.prepend_zero = g.opt_attr_bool("prepend_zero").value_or(false);
    p.meta = read_meta(g);
    g.finish();

    if (p.dt.has_value() == time.has_value()) {
      invalid(g.path() + ": give exactly one of attribute 'dt' and dataset 'time'");
    }
    if (p.values.empty()) invalid(g.path() + "/values: the series is empty");
    require_finite(p.factor, g.attr_item("factor"));
    require_finite(p.values, g.item("values"));
    if (p.dt) {
      if (!(*p.dt > 0.0) || !std::isfinite(*p.dt)) invalid(g.attr_item("dt") + " must be positive");
    } else {
      p.time = std::move(time->data);
      if (p.time.size() != p.values.size()) {
        invalid(g.path() + ": time and values differ in length (" +
                std::to_string(p.time.size()) + " and " + std::to_string(p.values.size()) + ")");
      }
      require_finite(p.time, g.item("time"));
      for (std::size_t i = 1; i < p.time.size(); ++i) {
        if (p.time[i] < p.time[i - 1]) {
          invalid(g.item("time") + " must not decrease (index " + std::to_string(i) + ")");
        }
      }
    }
    m.time_series.push_back(std::move(p));
  }
  ts->finish();
}

H5DrmPattern read_h5drm(Group& g, std::int32_t tag, const Model& m, const std::string& model_file) {
  require_minor(m, 6, g.path() + " (type \"H5DRM\")");
  if (m.version.major == 0) {
    invalid(g.path() + " (type \"H5DRM\"): schema 1.0 changed what an H5DRM pattern means, and the file declares " +
            std::to_string(m.version.major) + "." + std::to_string(m.version.minor) +
            ". Since 1.0 FemoraX reads the DRM file as it is: its stations and motions in one frame, with no "
            "flip of the z motion (OpenSees flips it), and a coordinate transformation turns the motions with "
            "the stations. Check the DRM file's frame (a file made for OpenSees has its z motion negated), then "
            "export the model again with schema 1.0");
  }
  H5DrmPattern d;
  d.tag = tag;
  d.file = g.attr_string("file");
  if (d.file.empty()) invalid(g.attr_item("file") + " is empty");
  // (std::filesystem would bring std::quoted into this file's overload sets.)
#if defined(_WIN32)
  // Absolute: a drive ("C:...") or a root or UNC path ("\..." or "/..."); either separator.
  const bool absolute = d.file.front() == '/' || d.file.front() == '\\' ||
                        (d.file.size() > 1 && d.file[1] == ':');
  const char* separators = "/\\";
#else
  const bool absolute = d.file.front() == '/';
  const char separators = '/';
#endif
  if (absolute) {
    d.path = d.file;
  } else {
    const auto slash = model_file.find_last_of(separators);
    d.path = slash == std::string::npos ? d.file : model_file.substr(0, slash + 1) + d.file;
  }
  struct stat st {};
  if (::stat(d.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    invalid(g.attr_item("file") + ": the DRM file " + quoted(d.path) + " does not exist");
  }
  d.factor = g.attr_double("factor");
  d.crd_scale = g.attr_double("crd_scale");
  d.distance_tolerance = g.attr_double("distance_tolerance");
  const std::int32_t t = g.attr_int("do_coordinate_transformation");
  require_finite(d.factor, g.attr_item("factor"));
  if (!(std::isfinite(d.crd_scale) && d.crd_scale != 0.0)) invalid(g.attr_item("crd_scale") + " must be finite and non-zero");
  if (!(d.distance_tolerance > 0.0 && std::isfinite(d.distance_tolerance))) {
    invalid(g.attr_item("distance_tolerance") + " must be positive");
  }
  if (t != 0 && t != 1) invalid(g.attr_item("do_coordinate_transformation") + " must be 0 or 1");
  d.do_coordinate_transformation = t == 1;
  if (g.has_child("transform") || t == 1) {
    auto a = g.dataset_double("transform", 3);
    if (a.rows() != 3) invalid(g.item("transform") + " must be 3 x 3");
    require_finite(a.data, g.item("transform"));
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) d.T[i][j] = a.data[static_cast<std::size_t>(3 * i + j)];
  }
  if (g.has_child("origin") || t == 1) {
    auto a = g.dataset_double("origin");
    if (a.data.size() != 3) invalid(g.item("origin") + " must have 3 values");
    require_finite(a.data, g.item("origin"));
    for (int i = 0; i < 3; ++i) d.x0[i] = a.data[static_cast<std::size_t>(i)];
  }
  d.meta = read_meta(g);
  return d;
}

void read_patterns(Group& root, Model& m, const std::string& model_file) {
  auto ps = root.optional_group("patterns");
  if (!ps) return;
  for (const auto& name : ps->children()) {
    const std::int32_t tag = parse_tag(name, ps->path());
    Group g = ps->group(name);
    const std::string type = g.attr_string("type");
    if (type == "H5DRM") {
      m.drm_patterns.push_back(read_h5drm(g, tag, m, model_file));
      g.finish();
      continue;
    }
    if (type == "Plain") {
      require_1_8(m, g.path() + " (type \"Plain\")");
      PlainPattern pl;
      pl.tag = tag;
      pl.series = g.attr_int("time_series");
      pl.factor = g.opt_attr_double("factor").value_or(1.0);
      require_finite(pl.factor, g.attr_item("factor"));
      // Element loads (schema 1.11): one group per eleLoad command.
      if (auto loads = g.optional_group("element_loads")) {
        require_1_11(m, loads->path());
        for (const auto& load_name : loads->children()) {
          Group lg = loads->group(load_name);
          ElementLoad el;
          el.id = load_name;
          const std::string kind = lg.attr_string("type");
          auto value = [&](const char* k, bool required) {
            const auto v = required ? std::optional<double>(lg.attr_double(k)) : lg.opt_attr_double(k);
            if (v) require_finite(*v, lg.attr_item(k));
            return v.value_or(0.0);
          };
          if (kind == "beamUniform") {
            el.y = value("Wy", true);
            el.z = value("Wz", false);
            el.x = value("Wx", false);
          } else if (kind == "beamPoint") {
            el.point = true;
            el.y = value("Py", true);
            el.xL = value("xL", true);
            el.z = value("Pz", false);
            el.x = value("Px", false);
            if (!(el.xL >= 0.0 && el.xL <= 1.0))
              invalid(lg.attr_item("xL") + " must be between 0 and 1, got " + std::to_string(el.xL));
          } else {
            unsupported("element load type " + quoted(kind) + " in " + lg.path(), "beamUniform, beamPoint");
          }
          el.elements = lg.dataset_tags("elements").data;
          if (el.elements.empty()) invalid(lg.item("elements") + " is empty");
          lg.finish();
          pl.element_loads.push_back(std::move(el));
        }
        loads->finish();
        if (pl.element_loads.empty()) invalid(loads->path() + " has no element load");
      }
      // The nodal loads: required unless the pattern has element loads.
      auto node = g.opt_dataset_tags("node");
      auto dof = g.opt_dataset_int("dof");
      auto val = g.opt_dataset_double("value");
      if (node || dof || val || pl.element_loads.empty()) {
        pl.node = node ? std::move(node->data) : g.dataset_tags("node").data;
        pl.dof = dof ? std::move(dof->data) : g.dataset_int("dof").data;
        pl.value = val ? std::move(val->data) : g.dataset_double("value").data;
      }
      if (pl.node.size() != pl.dof.size() || pl.node.size() != pl.value.size())
        invalid(g.path() + ": node, dof and value must have the same length");
      require_finite(pl.value, g.item("value"));
      pl.meta = read_meta(g);
      g.finish();
      m.plain_patterns.push_back(std::move(pl));
      continue;
    }
    if (type != "UniformExcitation") {
      unsupported("pattern type " + quoted(type) + " in " + g.path(), "UniformExcitation, H5DRM, Plain");
    }
    UniformExcitation u;
    u.tag = tag;
    u.dof = g.attr_int("dof");
    u.accel = g.attr_int("accel");
    u.vel0 = g.opt_attr_double("vel0").value_or(0.0);
    u.factor = g.opt_attr_double("factor").value_or(1.0);
    require_finite(u.vel0, g.attr_item("vel0"));
    require_finite(u.factor, g.attr_item("factor"));
    u.meta = read_meta(g);
    g.finish();
    m.patterns.push_back(std::move(u));
  }
  ps->finish();
}

NodeResponse parse_node_response(const std::string& s, const std::string& where) {
  if (s == "disp") return NodeResponse::Disp;
  if (s == "vel") return NodeResponse::Vel;
  if (s == "accel") return NodeResponse::Accel;
  unsupported("Node recorder response " + quoted(s) + " in " + where, "disp, vel, accel");
}

void read_recorders(Group& root, Model& m) {
  auto rs = root.optional_group("recorders");
  if (!rs) return;
  for (const auto& name : rs->children()) {
    Group g = rs->group(name);
    Recorder rec;
    rec.name = name;
    const std::string type = g.attr_string("type");
    if (type == "Node") {
      NodeRecorder r;
      r.file = g.attr_string("file");
      r.response = parse_node_response(g.attr_string("response"), g.path());
      r.time = g.opt_attr_bool("time").value_or(false);
      r.dT = g.opt_attr_double("dT");
      r.precision = g.opt_attr_int("precision").value_or(6);
      r.close_on_write = g.opt_attr_bool("close_on_write").value_or(false);
      r.nodes = g.dataset_tags("nodes").data;
      r.dofs = g.dataset_int("dofs").data;
      if (auto ts = g.opt_dataset_int("time_series")) r.time_series = std::move(ts->data);
      if (r.file.empty()) invalid(g.attr_item("file") + " is empty");
      if (r.dT && (!(*r.dT >= 0.0) || !std::isfinite(*r.dT))) {
        invalid(g.attr_item("dT") + " must be non-negative");
      }
      if (r.precision <= 0 || r.precision > 17) invalid(g.attr_item("precision") + " must be 1 to 17");
      if (r.nodes.empty()) invalid(g.item("nodes") + " is empty");
      if (r.dofs.empty()) invalid(g.item("dofs") + " is empty");
      if (!r.time_series.empty() && r.time_series.size() != r.dofs.size()) {
        invalid(g.item("time_series") + " needs one tag per DOF (" +
                std::to_string(r.dofs.size()) + ")");
      }
      rec.data = std::move(r);
    } else if (type == "VTKHDF") {
      VtkhdfRecorder r;
      r.file = g.attr_string("file");
      r.dT = g.opt_attr_double("dT");
      r.rTolDt = g.opt_attr_double("rTolDt");
      std::istringstream words(g.attr_string("responses"));
      for (std::string w; words >> w;) {
        const bool member_response = w == "force3D" || w == "localForce3D";  // schema 1.10
        const bool element_response = w == "stress3D6" || w == "strain3D6";
        const bool shell_response = w == "shellForce8";  // schema 1.24
        if (w != "disp" && w != "vel" && w != "accel" && !element_response && !member_response && !shell_response) {
          unsupported("VTKHDF response " + quoted(w) + " in " + g.path(),
                      "disp, vel, accel, stress3D6, strain3D6, force3D, localForce3D, shellForce8");
        }
        if (shell_response) require_1_24(m, g.attr_item("responses") + " " + quoted(w));
        if (member_response) require_1_10(m, g.attr_item("responses") + " " + quoted(w));
        if (element_response) require_minor(m, 4, g.attr_item("responses") + " " + quoted(w));
        if (std::find(r.responses.begin(), r.responses.end(), w) != r.responses.end()) {
          invalid(g.attr_item("responses") + " lists " + quoted(w) + " twice");
        }
        r.responses.push_back(w);
      }
      // What it records (schema 1.18): a /regions entry's elements together with `elements` (the region's existence
      // is checked once /regions is read: validate), or `nodes` alone. Before 1.18 `region` had no meaning.
      if (g.has_attr("region")) {
        if (!at_least_1_18(m)) {
          (void)g.opt_attr_int("region");
          unsupported("VTKHDF recorder -region (" + g.path() + ") in a schema " + std::to_string(m.version.major) +
                          "." + std::to_string(m.version.minor) + " file",
                      "VTKHDF recorders of the whole model or of an 'elements' list; from schema 1.18, of a /regions "
                      "entry by name");
        }
        r.region = g.attr_string("region");
        if (r.region.empty()) invalid(g.attr_item("region") + " is empty");
      }
      if (g.has_child("elements")) {
        require_minor(m, 1, g.item("elements"));
        r.elements = g.dataset_tags("elements").data;
        if (r.elements.empty()) invalid(g.item("elements") + " is empty; omit it to record the whole model");
      }
      if (g.has_child("nodes")) {
        require_1_18(m, g.item("nodes"));
        r.nodes = g.dataset_tags("nodes").data;
        if (r.nodes.empty()) invalid(g.item("nodes") + " is empty; omit it to record the whole model");
        if (!r.elements.empty() || !r.region.empty())
          invalid(g.item("nodes") + ": a recorder of nodes takes no 'elements' or 'region'");
        for (const auto& w : r.responses)
          if (w != "disp" && w != "vel" && w != "accel")
            invalid(g.attr_item("responses") + ": " + quoted(w) +
                    " is an element response; a recorder of 'nodes' takes node responses only (disp, vel, accel)");
      }
      if (r.file.empty()) invalid(g.attr_item("file") + " is empty");
      if (r.responses.empty()) invalid(g.attr_item("responses") + " is empty");
      rec.data = std::move(r);
    } else {
      unsupported("recorder type " + quoted(type) + " in " + g.path(), "Node, VTKHDF");
    }
    rec.meta = read_meta(g);
    g.finish();
    m.recorders.push_back(std::move(rec));
  }
  rs->finish();
}

AnalysisStep read_analysis(Group& g, const Model& m) {
  AnalysisStep a;
  a.name = g.attr_string("name");
  const std::string type = g.attr_string("analysis_type");
  if (type == "Transient") {
    a.type = AnalysisType::Transient;
  } else if (type == "Static") {
    require_minor(m, 3, g.attr_item("analysis_type") + " \"Static\"");
    a.type = AnalysisType::Static;
  } else {
    unsupported("analysis type " + quoted(type) + " in " + g.path(), "Transient, Static");
  }
  const bool is_static = a.type == AnalysisType::Static;
  if (is_static) {
    if (g.has_attr("dt")) invalid(g.attr_item("dt") + " applies only to Transient analyses");
    if (g.has_attr("final_time")) invalid(g.attr_item("final_time") + " applies only to Transient analyses");
    a.num_steps = g.attr_int("num_steps");
    if (*a.num_steps < 0) invalid(g.attr_item("num_steps") + " must not be negative");
  } else {
    a.dt = g.attr_double("dt");
    if (!(a.dt > 0.0) || !std::isfinite(a.dt)) invalid(g.attr_item("dt") + " must be positive");
    a.num_steps = g.opt_attr_int("num_steps");
    a.final_time = g.opt_attr_double("final_time");
    if (a.num_steps.has_value() == a.final_time.has_value()) {
      invalid(g.path() + ": give exactly one of 'num_steps' and 'final_time'");
    }
    if (a.num_steps && *a.num_steps < 0) invalid(g.attr_item("num_steps") + " must not be negative");
    if (a.final_time) require_finite(*a.final_time, g.attr_item("final_time"));
  }

  const std::string integ = g.attr_string("integrator");
  if (integ == "ExplicitDifference") a.integrator = Integrator::ExplicitDifference;
  else if (integ == "CentralDifference") a.integrator = Integrator::CentralDifference;
  else if (integ == "Newmark") a.integrator = Integrator::Newmark;
  else if (integ == "LoadControl") a.integrator = Integrator::LoadControl;
  else unsupported("integrator " + quoted(integ) + " in " + g.path(),
                   "ExplicitDifference, CentralDifference, Newmark, LoadControl");
  if (is_static != (a.integrator == Integrator::LoadControl)) {
    invalid(g.path() + ": " + (is_static ? "a Static analysis needs the LoadControl integrator"
                                         : "the LoadControl integrator needs a Static analysis"));
  }
  if (a.integrator == Integrator::Newmark) {
    a.gamma = g.attr_double("gamma");
    a.beta = g.attr_double("beta");
    a.newmark_form = g.opt_attr_string("newmark_form").value_or("D");
    if (a.newmark_form != "D" && a.newmark_form != "V" && a.newmark_form != "A") {
      invalid(g.attr_item("newmark_form") + " must be \"D\", \"V\" or \"A\"");
    }
  } else {
    for (const char* k : {"gamma", "beta", "newmark_form"}) {
      if (g.has_attr(k)) invalid(g.attr_item(k) + " applies only to the Newmark integrator");
    }
  }
  if (a.integrator == Integrator::LoadControl) {
    a.load_increment = g.attr_double("load_increment");
    require_finite(a.load_increment, g.attr_item("load_increment"));
    a.load_num_iter = g.opt_attr_int("num_iter").value_or(1);
    if (a.load_num_iter < 1) invalid(g.attr_item("num_iter") + " must be at least 1");
    a.load_min_increment = g.opt_attr_double("min_increment");
    a.load_max_increment = g.opt_attr_double("max_increment");
    if (a.load_min_increment) require_finite(*a.load_min_increment, g.attr_item("min_increment"));
    if (a.load_max_increment) require_finite(*a.load_max_increment, g.attr_item("max_increment"));
  } else {
    for (const char* k : {"load_increment", "num_iter", "min_increment", "max_increment"}) {
      if (g.has_attr(k)) invalid(g.attr_item(k) + " applies only to the LoadControl integrator");
    }
  }

  const std::string alg = g.attr_string("algorithm");
  if (alg == "Linear") a.algorithm = Algorithm::Linear;
  else if (alg == "Newton") a.algorithm = Algorithm::Newton;
  else if (alg == "ModifiedNewton") {
    require_minor(m, 3, g.attr_item("algorithm") + " \"ModifiedNewton\"");
    a.algorithm = Algorithm::ModifiedNewton;
  } else {
    unsupported("algorithm " + quoted(alg) + " in " + g.path(), "Linear, Newton, ModifiedNewton");
  }
  if (a.algorithm == Algorithm::ModifiedNewton) {
    a.modified_newton_initial = g.opt_attr_bool("modified_newton_initial").value_or(false);
    a.modified_newton_factor_once = g.opt_attr_bool("modified_newton_factor_once").value_or(false);
  } else {
    for (const char* k : {"modified_newton_initial", "modified_newton_factor_once"}) {
      if (g.has_attr(k)) invalid(g.attr_item(k) + " applies only to the ModifiedNewton algorithm");
    }
  }

  const std::string handler = g.attr_string("constraint_handler");
  if (handler == "Transformation") a.constraint_handler = ConstraintHandler::Transformation;
  else if (handler == "Plain") a.constraint_handler = ConstraintHandler::Plain;
  else unsupported("constraint handler " + quoted(handler) + " in " + g.path(), "Transformation, Plain");

  a.numberer = g.attr_string("numberer");
  a.system = g.attr_string("system");

  if (auto t = g.opt_attr_string("test_type")) {
    if (*t == "NormUnbalance") a.test_type = TestType::NormUnbalance;
    else if (*t == "NormDispIncr") a.test_type = TestType::NormDispIncr;
    else if (*t == "EnergyIncr") a.test_type = TestType::EnergyIncr;
    else unsupported("convergence test " + quoted(*t) + " in " + g.path(),
                     "NormUnbalance, NormDispIncr, EnergyIncr");
  }
  a.test_tol = g.opt_attr_double("test_tol");
  a.test_max_iter = g.opt_attr_int("test_max_iter");
  a.max_retries = g.opt_attr_int("max_retries");
  a.num_sublevels = g.opt_attr_int("num_sublevels");
  a.num_substeps = g.opt_attr_int("num_substeps");
  // Femora's recovery (defined in 0.5; the attributes exist since 0.0): Femora's own checks.
  if (a.max_retries && *a.max_retries < 0) invalid(g.attr_item("max_retries") + " must be non-negative");
  if (a.num_sublevels.has_value() != a.num_substeps.has_value()) {
    invalid(g.path() + ": num_sublevels and num_substeps must be given together");
  }
  if (a.num_sublevels && *a.num_sublevels < 1) invalid(g.attr_item("num_sublevels") + " must be at least 1");
  if (a.num_substeps && *a.num_substeps < 2) invalid(g.attr_item("num_substeps") + " must be at least 2");
  if (a.num_sublevels && a.type == AnalysisType::Static) {
    invalid(g.path() + ": num_sublevels and num_substeps apply only to Transient analyses");
  }
  a.initialize = g.opt_attr_bool("initialize").value_or(false);
  a.allow_unstable_dt = g.opt_attr_bool("allow_unstable_dt").value_or(false);

  // FemoraX solver options (0.3).
  for (const char* k : {"solver_tolerance", "solver_max_iterations", "preconditioner"}) {
    if (g.has_attr(k)) require_minor(m, 3, g.attr_item(k));
  }
  a.solver_tolerance = g.opt_attr_double("solver_tolerance");
  if (a.solver_tolerance && !(*a.solver_tolerance > 0.0 && *a.solver_tolerance < 1.0)) {
    invalid(g.attr_item("solver_tolerance") + " must be in (0, 1)");
  }
  a.solver_max_iterations = g.opt_attr_int("solver_max_iterations");
  if (a.solver_max_iterations && *a.solver_max_iterations < 1) {
    invalid(g.attr_item("solver_max_iterations") + " must be at least 1");
  }
  if (auto pc = g.opt_attr_string("preconditioner")) {
    if (*pc == "auto") a.preconditioner = Preconditioner::Auto;
    else if (*pc == "jacobi") a.preconditioner = Preconditioner::Jacobi;
    else unsupported("preconditioner " + quoted(*pc) + " in " + g.path(), "auto, jacobi");
  }

  // Dynamic relaxation for static stages (1.14; docs/design.md, "Dynamic relaxation for static stages").
  for (const char* k : {"solution", "relaxation_tolerance", "relaxation_damping", "relaxation_max_steps"}) {
    if (g.has_attr(k)) {
      require_1_14(m, g.attr_item(k));
      if (a.type != AnalysisType::Static) invalid(g.attr_item(k) + " applies only to Static analyses");
    }
  }
  if (auto s = g.opt_attr_string("solution")) {
    if (*s == "krylov") a.solution = StaticSolution::Krylov;
    else if (*s == "relaxation") a.solution = StaticSolution::Relaxation;
    else invalid(g.attr_item("solution") + " must be \"krylov\" or \"relaxation\"");
  }
  if (a.solution != StaticSolution::Relaxation) {
    for (const char* k : {"relaxation_tolerance", "relaxation_damping", "relaxation_max_steps"}) {
      if (g.has_attr(k)) invalid(g.attr_item(k) + " applies only when solution is \"relaxation\"");
    }
  }
  if (auto t = g.opt_attr_double("relaxation_tolerance")) {
    if (!(std::isfinite(*t) && *t > 0.0)) invalid(g.attr_item("relaxation_tolerance") + " must be positive");
    a.relaxation_tolerance = *t;
  }
  if (auto d = g.opt_attr_double("relaxation_damping")) {
    if (!(*d > 0.0 && *d < 1.0)) invalid(g.attr_item("relaxation_damping") + " must be in (0, 1)");
    a.relaxation_damping = *d;
  }
  if (auto n = g.opt_attr_int("relaxation_max_steps")) {
    if (*n < 1) invalid(g.attr_item("relaxation_max_steps") + " must be positive");
    a.relaxation_max_steps = *n;
  }
  return a;
}

// /regions/<name> (schema 1.16): named element sets for the activate / deactivate process steps (staged construction,
// docs/design.md, "Activation and deactivation"). Each tag must exist and appear once in its region.
void read_regions(Group& root, Model& m, const Block* block = nullptr) {
  auto rs = root.optional_group("regions");
  if (!rs) return;
  require_1_16(m, rs->path());
  std::unordered_set<Tag> exists;
  for (const auto& g : m.elements) exists.insert(g.tags.begin(), g.tags.end());
  for (const auto& name : rs->children()) {
    auto g = rs->group(name);
    (void)g.opt_attr_string("label");
    std::vector<Tag> tags = g.dataset_tags("elements").data;
    g.finish();
    std::unordered_set<Tag> seen;
    for (const auto t : tags) {
      if (!block && !exists.count(t)) invalid(g.path() + "/elements: element " + std::to_string(t) + " does not exist");
      if (!seen.insert(t).second) invalid(g.path() + "/elements: element " + std::to_string(t) + " appears twice");
    }
    m.regions[name] = std::move(tags);
  }
  rs->finish();
}

// An activate / deactivate process step (schema 1.16): a region, element tags or both; the union names at least one
// element, every one of which exists.
ActivationStep read_activation(Group& g, const Model& m, bool activate, bool whole) {
  ActivationStep a;
  a.activate = activate;
  if (auto r = g.opt_attr_string("region")) {
    if (r->empty()) invalid(g.attr_item("region") + " is empty");
    if (!m.regions.count(*r)) invalid(g.attr_item("region") + ": no region " + quoted(*r) + " in /regions");
    a.region = *r;
  }
  if (auto e = g.opt_dataset_tags("elements")) a.elements = e->data;
  if (whole && !a.elements.empty()) {
    std::unordered_set<Tag> exists;
    for (const auto& eg : m.elements) exists.insert(eg.tags.begin(), eg.tags.end());
    for (const auto t : a.elements)
      if (!exists.count(t)) invalid(g.path() + "/elements: element " + std::to_string(t) + " does not exist");
  }
  if (a.elements.empty() && (a.region.empty() || m.regions.at(a.region).empty()))
    invalid(g.path() + ": the step names no element (give a region, elements or both)");
  return a;
}

// The purpose stages (schema 1.17; docs/design.md, "Stages by purpose"): gravity, static and dynamic.
GravityStep read_gravity(Group& g) {
  GravityStep s;
  s.plastic = g.opt_attr_bool("plastic").value_or(true);
  if (auto t = g.opt_attr_double("tolerance")) {
    if (!(std::isfinite(*t) && *t > 0.0 && *t < 1.0)) invalid(g.attr_item("tolerance") + " must be in (0, 1)");
    s.tolerance = *t;
  }
  return s;
}

StaticStep read_static(Group& g, const Model& m) {
  StaticStep s;
  s.steps = g.attr_int("steps");
  if (s.steps < 1) invalid(g.attr_item("steps") + " must be positive");
  if (auto v = g.opt_attr_string("solution")) {
    if (*v == "newton") s.solution = StaticSolution::Krylov;
    else if (*v == "relaxation") s.solution = StaticSolution::Relaxation;
    else invalid(g.attr_item("solution") + " must be \"newton\" or \"relaxation\"");
  }
  if (auto t = g.opt_attr_double("tolerance")) {
    require_1_19(m, g.attr_item("tolerance"));
    if (!(std::isfinite(*t) && *t > 0.0 && *t < 1.0)) invalid(g.attr_item("tolerance") + " must be in (0, 1)");
    s.tolerance = *t;
  }
  return s;
}

DynamicStep read_dynamic(Group& g) {
  DynamicStep s;
  s.final_time = g.attr_double("final_time");
  require_finite(s.final_time, g.attr_item("final_time"));
  if (auto v = g.opt_attr_string("scheme")) {
    if (*v == "explicit") s.scheme = DynamicScheme::Explicit;
    else if (*v == "implicit") s.scheme = DynamicScheme::Implicit;
    else invalid(g.attr_item("scheme") + " must be \"explicit\" or \"implicit\"");
  }
  const bool implicit = s.scheme == DynamicScheme::Implicit;
  if (implicit) {
    s.dt = g.attr_double("dt");
    if (!(std::isfinite(s.dt) && s.dt > 0.0)) invalid(g.attr_item("dt") + " must be positive");
    if (g.has_attr("safety")) invalid(g.attr_item("safety") + " applies only to the explicit scheme");
  } else {
    if (g.has_attr("dt"))
      invalid(g.attr_item("dt") + " applies only to the implicit scheme (an explicit stage takes its step from the "
                                  "stable step)");
    if (auto f = g.opt_attr_double("safety")) {
      if (!(std::isfinite(*f) && *f > 0.0 && *f <= 1.0)) invalid(g.attr_item("safety") + " must be in (0, 1]");
      s.safety = *f;
    }
  }
  return s;
}

void read_process(Group& root, Model& m, const Block* block = nullptr) {
  Group p = root.group("process");
  for (const auto& id : ordered_children(p)) {
    Group g = p.group(id);
    ProcessStep s;
    s.id = id;
    s.label = g.opt_attr_string("label").value_or("");
    const std::string kind = g.attr_string("kind");
    if (kind == "analysis") s.step = read_analysis(g, m);
    else if (kind == "pattern") s.step = PatternStep{g.attr_int("tag")};
    else if (kind == "recorder") s.step = RecorderStep{g.attr_string("name")};
    else if (kind == "set_time") {
      const double t = g.attr_double("time");
      require_finite(t, g.attr_item("time"));
      s.step = SetTimeStep{t};
    } else if (kind == "load_const") s.step = LoadConstStep{g.opt_attr_double("time")};
    else if (kind == "wipe_analysis") s.step = WipeAnalysisStep{};
    else if (kind == "update_material_stage") {
      require_minor(m, 4, g.path() + " (kind \"update_material_stage\")");
      UpdateMaterialStageStep u;
      u.stage = g.attr_int("stage");
      if (u.stage != 0 && u.stage != 1) {
        invalid(g.attr_item("stage") + " must be 0 (elastic) or 1 (plastic), found " + std::to_string(u.stage));
      }
      u.materials = g.dataset_int("materials").data;
      s.step = std::move(u);
    } else if (kind == "activate" || kind == "deactivate") {
      require_1_16(m, g.path() + " (kind " + quoted(kind) + ")");
      s.step = read_activation(g, m, kind == "activate", block == nullptr);
    } else if (kind == "gravity" || kind == "static" || kind == "dynamic") {
      require_1_17(m, g.path() + " (kind " + quoted(kind) + ")");
      if (kind == "gravity") s.step = read_gravity(g);
      else if (kind == "static") s.step = read_static(g, m);
      else s.step = read_dynamic(g);
    } else unsupported("process step " + quoted(kind) + " in " + g.path(),
                     "analysis, pattern, recorder, set_time, load_const, wipe_analysis, update_material_stage, "
                     "activate, deactivate, gravity, static, dynamic");
    g.finish();
    m.process.push_back(std::move(s));
  }
  p.finish();
}

// ---------------------------------------------------------------------------
// Cross-reference checks
// ---------------------------------------------------------------------------
template <class Key>
std::string dup_message(const std::string& what, Key k) {
  std::ostringstream o;
  o << what << " " << k << " appears more than once";
  return o.str();
}

// Each element group's material or section is in the file (sections have a tag space of their own).
void check_group_materials(const Model& m) {
  std::unordered_set<std::int32_t> materials, sections;
  for (const auto& mat : m.materials) (is_section(mat) ? sections : materials).insert(mat.tag);
  for (const auto& g : m.elements) {
    const bool section = uses_section(g.type);
    if (!section)
      for (const auto& layer : m.layer_materials)
        if (layer.tag == g.material)
          unsupported("/elements/" + g.id + " (" + to_string(g.type) + ") with material " + std::to_string(g.material) + " (" +
                          (std::holds_alternative<BarLayerData>(layer.data)       ? "SmearedRebar"
                           : std::holds_alternative<PlasticSteelData>(layer.data) ? "PlasticSteel"
                                                                                  : "PlasticDamageConcrete") + ")",
                      "this material in the layers of a LayeredShell section");
    if (!(section ? sections : materials).count(g.material))
      invalid("/elements/" + g.id + (section ? ": section " : ": material ") + std::to_string(g.material) + " does not exist");
  }
}

// `whole`: the model is the whole file. A model read in blocks (the distributed setup) has only its block of the
// nodes and of each element group: the checks of references to nodes and elements (that they exist, their DOFs, an
// element load's element type) are then the setup's, through its directories (compile/distributed.cpp); every other
// check runs here as for a whole model.
void validate(Model& m, bool whole = true) {
  // Nodes: unique positive tags.
  std::unordered_map<Tag, std::int32_t> node_ndf;
  node_ndf.reserve(m.nodes.size());
  for (std::size_t i = 0; i < m.nodes.size(); ++i) {
    const auto tag = m.nodes.tags[i];
    if (tag <= 0) invalid("/nodes/tags: node tag " + std::to_string(tag) + " is not positive");
    if (tag >= kMaxTag) unsupported_tag("/nodes/tags: node", tag);
    if (!node_ndf.emplace(tag, m.nodes.ndf[i]).second) invalid(dup_message("/nodes/tags: node", tag));
  }
  // In a block: -1, the node's DOFs unknown here (callers skip their DOF checks).
  auto ndf_of = [&](Tag node, const std::string& where) {
    if (!whole) return -1;
    const auto it = node_ndf.find(node);
    if (it == node_ndf.end()) invalid(where + ": node " + std::to_string(node) + " does not exist");
    return it->second;
  };
  auto check_dof = [&](Tag node, std::int32_t dof, const std::string& where) {
    const int ndf = ndf_of(node, where);
    if (ndf < 0) return;
    if (dof < 1 || dof > ndf) {
      invalid(where + ": DOF " + std::to_string(dof) + " is out of range for node " +
              std::to_string(node) + " (ndf " + std::to_string(ndf) + ")");
    }
  };

  check_group_materials(m);
  // Elements: nodes exist with the element's DOFs, unique tags.
  std::unordered_set<Tag> element_tags;
  for (const auto& g : m.elements) {
    const std::string where = "/elements/" + g.id;
    const int need_ndf = g.type == ElementType::TrussSection ? g.truss.node_ndf
                         : g.type == ElementType::Cable      ? g.cable.node_ndf
                         : g.type == ElementType::Link       ? g.link.node_ndf
                         : g.type == ElementType::PML        ? 9
                         : uses_section(g.type)              ? 6
                                                             : 3;
    const int nn = node_count(g);
    for (std::size_t e = 0; e < g.size(); ++e) {
      const auto tag = g.tags[e];
      if (tag <= 0) invalid(where + "/tags: element tag " + std::to_string(tag) + " is not positive");
      if (tag >= kMaxTag) unsupported_tag(where + "/tags: element", tag);
      if (!element_tags.insert(tag).second) invalid(dup_message(where + ": element", tag));
      for (int k = 0; k < nn; ++k) {
        const auto node = g.connectivity[e * nn + k];
        const int ndf = ndf_of(node, where + "/connectivity (element " + std::to_string(tag) + ")");
        if (ndf >= 0 && ndf != need_ndf && g.type == ElementType::EmbeddedNodeContact && (ndf == 4 || ndf == 6))
          unsupported(where + ": element " + std::to_string(tag) + " (EmbeddedNodeContact) at node " + std::to_string(node) +
                          " with ndf " + std::to_string(ndf),
                      "EmbeddedNodeContact with 3-DOF nodes");
        if (g.type == ElementType::NodeContact && ndf >= need_ndf) continue;  // its displacements only
        if (ndf >= 0 && ndf != need_ndf) {
          invalid(where + ": element " + std::to_string(tag) + " (" + to_string(g.type) + ") needs " +
                  std::to_string(need_ndf) + " DOFs at node " + std::to_string(node) + ", which has ndf " +
                  std::to_string(ndf));
        }
      }
      // A node repeated within one element is a degenerate element.
      std::set<Tag> seen(g.connectivity.begin() + e * nn, g.connectivity.begin() + (e + 1) * nn);
      if (static_cast<int>(seen.size()) != nn) {
        invalid(where + ": element " + std::to_string(tag) + " uses a node more than once");
      }
    }
  }

  // Nodal mass, fix, equalDOF: one row per DOF, no duplicates.
  {
    std::set<std::pair<Tag, std::int32_t>> seen;
    for (std::size_t i = 0; i < m.mass.node.size(); ++i) {
      check_dof(m.mass.node[i], m.mass.dof[i], "/mass");
      if (!seen.emplace(m.mass.node[i], m.mass.dof[i]).second) {
        invalid("/mass: node " + std::to_string(m.mass.node[i]) + " DOF " +
                std::to_string(m.mass.dof[i]) + " appears more than once");
      }
    }
  }
  {
    std::set<std::pair<Tag, std::int32_t>> seen;
    for (std::size_t i = 0; i < m.fix.node.size(); ++i) {
      check_dof(m.fix.node[i], m.fix.dof[i], "/constraints/sp/fix");
      if (!seen.emplace(m.fix.node[i], m.fix.dof[i]).second) {
        invalid("/constraints/sp/fix: node " + std::to_string(m.fix.node[i]) + " DOF " +
                std::to_string(m.fix.dof[i]) + " appears more than once");
      }
    }
  }
  {
    const std::string where = "/constraints/mp/equal_dof";
    std::set<std::pair<Tag, std::int32_t>> constrained;
    std::unordered_map<std::int32_t, std::pair<Tag, Tag>> nodes_of_command;
    for (std::size_t i = 0; i < m.equal_dof.command.size(); ++i) {
      const auto cmd = m.equal_dof.command[i];
      if (cmd < 0) invalid(where + "/command: command index " + std::to_string(cmd) + " is negative");
      const auto pair = std::make_pair(m.equal_dof.retained[i], m.equal_dof.constrained[i]);
      const auto [it, fresh] = nodes_of_command.emplace(cmd, pair);
      if (!fresh && it->second != pair) {
        invalid(where + "/command: command " + std::to_string(cmd) + " has rows with different " +
                "retained or constrained nodes; one equalDOF command ties one node pair");
      }
    }
    for (std::size_t i = 0; i < m.equal_dof.retained.size(); ++i) {
      const Tag r = m.equal_dof.retained[i], c = m.equal_dof.constrained[i];
      const std::int32_t d = m.equal_dof.dof[i];
      check_dof(r, d, where);
      check_dof(c, d, where);
      if (r == c) invalid(where + ": node " + std::to_string(r) + " is tied to itself");
      // OpenSees allows one MP constraint per constrained DOF.
      if (!constrained.emplace(c, d).second) {
        invalid(where + ": node " + std::to_string(c) + " DOF " + std::to_string(d) +
                " is constrained more than once");
      }
    }
  }

  // Rigid links, diaphragms, embedded nodes (schema 1.2): nodes exist with the DOFs the
  // constraint ties; the host element exists. Conflicts (a DOF constrained twice, also fixed or
  // tied by equalDOF) and the position inside the host are checked when the model is compiled.
  for (const auto& l : m.rigid_links) {
    const std::string where = "/constraints/mp/rigid_link (" + l.type + " " + std::to_string(l.master) + " " +
                              std::to_string(l.slave) + ")";
    const int need = l.type == "beam" ? 6 : 3;
    for (const auto n : {l.master, l.slave}) {
      const int ndf = ndf_of(n, where);
      if (ndf >= 0 && (l.type == "beam" ? ndf != 6 : ndf < 3))
        invalid(where + ": node " + std::to_string(n) + " needs " + std::to_string(need) + " DOFs" +
                (l.type == "beam" ? "" : " or more") + " (ndf " + std::to_string(ndf) + ")");
    }
    if (l.master == l.slave) invalid(where + ": node " + std::to_string(l.master) + " is tied to itself");
  }
  for (std::size_t k = 0; k < m.rigid_diaphragms.size(); ++k) {
    const auto& dg = m.rigid_diaphragms[k];
    const std::string where = "/constraints/mp/rigid_diaphragm (master " + std::to_string(dg.master) + ")";
    std::vector<Tag> all = dg.slaves;
    all.push_back(dg.master);
    for (const auto n : all)
      if (const int ndf = ndf_of(n, where); ndf >= 0 && ndf != 6)
        invalid(where + ": node " + std::to_string(n) + " needs 6 DOFs (ndf " + std::to_string(ndf_of(n, where)) + ")");
    std::set<Tag> seen;
    for (const auto n : dg.slaves) {
      if (n == dg.master) invalid(where + ": node " + std::to_string(n) + " is tied to itself");
      if (!seen.insert(n).second) invalid(where + ": slave " + std::to_string(n) + " appears more than once");
    }
  }
  {
    std::set<Tag> seen;
    for (const auto& e : m.embedded_nodes) {
      const std::string where = "/constraints/mp/embedded_node (node " + std::to_string(e.node) + ")";
      const int ndf = ndf_of(e.node, where);
      if (whole && ndf < 3) invalid(where + ": the node needs 3 DOFs or more (ndf " + std::to_string(ndf) + ")");
      if (whole && e.rot && ndf != 6) invalid(where + ": rot needs a node with 6 DOFs (ndf " + std::to_string(ndf) + ")");
      if (!seen.insert(e.node).second) invalid(where + ": the node is embedded more than once");
      if (e.host == -1) {
        for (const auto c : e.corners) {
          if (whole && ndf_of(c, where) < 3) invalid(where + ": corner " + std::to_string(c) + " needs 3 DOFs or more");
          if (c == e.node) invalid(where + ": the node is one of its own corners");
        }
      } else if (whole && !element_tags.count(e.host)) {
        invalid(where + ": host element " + std::to_string(e.host) + " does not exist");
      }
    }
  }

  // Rayleigh regions: elements exist; overlaps are allowed (last wins) with a warning.
  {
    std::unordered_map<Tag, std::size_t> owner;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> overlaps;
    for (std::size_t r = 0; r < m.rayleigh.size(); ++r) {
      const std::string where = "/damping/rayleigh/" + m.rayleigh[r].id;
      std::unordered_set<Tag> region_nodes;
      for (const auto node : m.rayleigh[r].nodes) {
        ndf_of(node, where + "/nodes");
        if (!region_nodes.insert(node).second) invalid(dup_message(where + "/nodes: node", node));
      }
      std::unordered_set<Tag> in_region;
      for (const auto e : m.rayleigh[r].elements) {
        if (whole && !element_tags.count(e)) {
          invalid(where + "/elements: element " + std::to_string(e) + " does not exist");
        }
        if (!in_region.insert(e).second) invalid(dup_message(where + "/elements: element", e));
        const auto [it, fresh] = owner.emplace(e, r);
        if (!fresh) {
          ++overlaps[{it->second, r}];
          it->second = r;
        }
      }
    }
    for (const auto& [pair, count] : overlaps) {
      m.warnings.push_back("damping regions /damping/rayleigh/" + m.rayleigh[pair.first].id +
                           " and /damping/rayleigh/" + m.rayleigh[pair.second].id + " share " +
                           std::to_string(count) + " element(s); the later region's " +
                           "coefficients apply, as in OpenSees");
    }
  }

  // Nodal masses whose node lies in Rayleigh regions with different alphaM (a column meeting the
  // soil): the last region wins for the node, as in OpenSees, but the answer depends on the
  // regions' order, so say so (docs/design.md, "Structures: mass and damping standard").
  if (whole && !m.mass.node.empty() && m.rayleigh.size() > 1) {
    std::unordered_set<Tag> mass_nodes(m.mass.node.begin(), m.mass.node.end());
    std::unordered_map<Tag, std::pair<std::size_t, std::size_t>> element_at;
    for (std::size_t g = 0; g < m.elements.size(); ++g)
      for (std::size_t e = 0; e < m.elements[g].size(); ++e) element_at[m.elements[g].tags[e]] = {g, e};
    std::map<Tag, std::set<double>> alphas;
    for (const auto& r : m.rayleigh) {
      for (const auto tag : r.elements) {
        const auto [g, e] = element_at.at(tag);
        const auto& grp = m.elements[g];
        const std::size_t nn = grp.connectivity.size() / grp.size();
        for (std::size_t a = 0; a < nn; ++a) {
          const Tag node = grp.connectivity[e * nn + a];
          if (mass_nodes.count(node)) alphas[node].insert(r.alphaM);
        }
      }
      for (const auto node : r.nodes)
        if (mass_nodes.count(node)) alphas[node].insert(r.alphaM);
    }
    std::size_t count = 0;
    Tag first = 0;
    double mass = 0.0;
    for (const auto& [node, set] : alphas)
      if (set.size() > 1) {
        if (count++ == 0) first = node;
        for (std::size_t i = 0; i < m.mass.node.size(); ++i)
          if (m.mass.node[i] == node && m.mass.dof[i] <= 3) mass += m.mass.value[i] / 3.0;
      }
    if (count > 0) {
      m.warnings.push_back(std::to_string(count) + " node(s) with nodal masses (" + std::to_string(mass) +
                           " in total, translational mean; first: node " + std::to_string(first) +
                           ") lie in Rayleigh regions with different alphaM: their nodal masses take the "
                           "alphaM of the last of those regions in file order, as in OpenSees. Element "
                           "densities instead of nodal masses avoid this (each element mass is damped by "
                           "its own element's region)");
    }
  }

  // Uniform regions: elements exist, the factor's series exists; overlaps as for Rayleigh.
  {
    std::unordered_map<Tag, std::size_t> owner;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> overlaps;
    std::unordered_set<std::int32_t> known_series;
    for (const auto& s : m.time_series) known_series.insert(s.tag);
    for (std::size_t r = 0; r < m.uniform.size(); ++r) {
      const std::string where = "/damping/uniform/" + m.uniform[r].id;
      if (m.uniform[r].factor_series && !known_series.count(*m.uniform[r].factor_series)) {
        invalid(where + ": factor_series: time series " + std::to_string(*m.uniform[r].factor_series) +
                " does not exist");
      }
      std::unordered_set<Tag> in_region;
      for (const auto e : m.uniform[r].elements) {
        if (whole && !element_tags.count(e)) {
          invalid(where + "/elements: element " + std::to_string(e) + " does not exist");
        }
        if (!in_region.insert(e).second) invalid(dup_message(where + "/elements: element", e));
        const auto [it, fresh] = owner.emplace(e, r);
        if (!fresh) {
          ++overlaps[{it->second, r}];
          it->second = r;
        }
      }
    }
    for (const auto& [pair, count] : overlaps) {
      m.warnings.push_back("damping regions /damping/uniform/" + m.uniform[pair.first].id +
                           " and /damping/uniform/" + m.uniform[pair.second].id + " share " +
                           std::to_string(count) + " element(s); the later region's damping " +
                           "applies, as in OpenSees");
    }
  }

  // Time series, patterns.
  std::unordered_set<std::int32_t> series;
  for (const auto& s : m.time_series) series.insert(s.tag);
  int max_ndf = 0;
  for (auto v : m.nodes.ndf) max_ndf = std::max(max_ndf, static_cast<int>(v));
  std::unordered_set<std::int32_t> patterns;
  for (const auto& p : m.drm_patterns) patterns.insert(p.tag);
  for (const auto& p : m.patterns) {
    const std::string where = "/patterns/" + std::to_string(p.tag);
    patterns.insert(p.tag);
    if (!series.count(p.accel)) {
      invalid(where + ": time series " + std::to_string(p.accel) + " does not exist");
    }
    if (whole && (p.dof < 1 || p.dof > max_ndf)) {
      invalid(where + ": dof " + std::to_string(p.dof) + " is out of range (1 to " +
              std::to_string(max_ndf) + ")");
    }
  }

  // Recorders.
  std::unordered_set<std::string> recorders;
  for (const auto& rec : m.recorders) {
    recorders.insert(rec.name);
    if (const auto* r = std::get_if<NodeRecorder>(&rec.data)) {
      const std::string where = "/recorders/" + rec.name;
      for (const auto n : r->nodes)
        for (const auto d : r->dofs) check_dof(n, d, where);
      for (const auto t : r->time_series) {
        if (!series.count(t)) invalid(where + ": time series " + std::to_string(t) + " does not exist");
      }
    } else if (const auto* v = std::get_if<VtkhdfRecorder>(&rec.data)) {
      const std::string where = "/recorders/" + rec.name + "/elements";
      std::unordered_set<Tag> seen;
      for (const auto e : v->elements) {
        if (whole && !element_tags.count(e)) invalid(where + ": element " + std::to_string(e) + " does not exist");
        if (!seen.insert(e).second) invalid(dup_message(where + ": element", e));
      }
      if (!v->region.empty() && !m.regions.count(v->region))
        invalid("/recorders/" + rec.name + " attribute 'region': no region " + quoted(v->region) + " in /regions");
      std::unordered_set<Tag> seen_nodes;
      for (const auto n : v->nodes) {
        ndf_of(n, "/recorders/" + rec.name + "/nodes");
        if (!seen_nodes.insert(n).second) invalid(dup_message("/recorders/" + rec.name + "/nodes: node", n));
      }
    }
  }

  std::unordered_set<std::int32_t> simple;
  for (const auto& c : m.simple_series) {
    if (series.count(c.tag) || !simple.insert(c.tag).second) invalid(dup_message("/time_series: time series", c.tag));
  }
  for (const auto& p : m.patterns)
    if (simple.count(p.accel))
      unsupported("a UniformExcitation with the Constant or Linear time series " + std::to_string(p.accel) +
                      " in /patterns/" + std::to_string(p.tag),
                  "a Path time series");
  for (const auto& p : m.plain_patterns) {
    const std::string where = "/patterns/" + std::to_string(p.tag);
    patterns.insert(p.tag);
    // A Path series too (evaluated on the host each step, as OpenSees' PathSeries / PathTimeSeries).
    if (!simple.count(p.series) && !series.count(p.series))
      invalid(where + ": time series " + std::to_string(p.series) + " does not exist");
    for (std::size_t r = 0; r < p.node.size(); ++r) {
      const int ndf = ndf_of(p.node[r], where + "/node");
      if (ndf >= 0 && (p.dof[r] < 1 || p.dof[r] > ndf))
        invalid(where + ": dof " + std::to_string(p.dof[r]) + " of node " + std::to_string(p.node[r]) +
                " is out of range (1 to " + std::to_string(ndf) + ")");
    }
    // Element loads (schema 1.11): beams only, each element once per load.
    if (!p.element_loads.empty()) {
      std::unordered_map<Tag, ElementType> type_of;
      for (const auto& g : m.elements)
        for (const auto e : g.tags) type_of[e] = g.type;
      for (const auto& l : p.element_loads) {
        const std::string lw = where + "/element_loads/" + l.id;
        std::unordered_set<Tag> seen;
        for (const auto e : l.elements) {
          const auto it = type_of.find(e);
          if (it == type_of.end()) {
            if (whole) invalid(lw + "/elements: element " + std::to_string(e) + " does not exist");
          } else if (!is_beam(it->second))
            unsupported("an element load on element " + std::to_string(e) + " (" + to_string(it->second) + ") in " + lw,
                        "dispBeamColumn and forceBeamColumn elements");
          if (!seen.insert(e).second) invalid(lw + "/elements: element " + std::to_string(e) + " appears twice");
        }
      }
    }
  }

  // Process: references, and each pattern and recorder activated at most once.
  std::unordered_set<std::int32_t> active_patterns;
  std::unordered_set<std::string> active_recorders;
  for (const auto& s : m.process) {
    const std::string where = "/process/" + s.id;
    if (const auto* p = std::get_if<PatternStep>(&s.step)) {
      if (!patterns.count(p->tag)) invalid(where + ": pattern " + std::to_string(p->tag) + " does not exist");
      if (!active_patterns.insert(p->tag).second) {
        invalid(where + ": pattern " + std::to_string(p->tag) + " is activated twice");
      }
    } else if (const auto* r = std::get_if<RecorderStep>(&s.step)) {
      if (!recorders.count(r->name)) invalid(where + ": recorder " + quoted(r->name) + " does not exist");
      if (!active_recorders.insert(r->name).second) {
        invalid(where + ": recorder " + quoted(r->name) + " is activated twice");
      }
    } else if (const auto* u = std::get_if<UpdateMaterialStageStep>(&s.step)) {
      std::unordered_set<std::int32_t> seen;
      for (const auto tag : u->materials) {
        const auto it = std::find_if(m.materials.begin(), m.materials.end(),
                                     [&](const NDMaterial& x) { return x.tag == tag; });
        if (it == m.materials.end()) invalid(where + "/materials: material " + std::to_string(tag) + " does not exist");
        if (!has_material_stage(*it)) {
          invalid(where + "/materials: material " + std::to_string(tag) + " (" + material_type_name(*it) +
                  ") has no material stage (updateMaterialStage applies to the multi-yield soil materials)");
        }
        if (!seen.insert(tag).second) invalid(dup_message(where + "/materials: material", tag));
      }
    }
  }
}

}  // namespace

namespace {
void read_file(const std::string& filename, Model& m, const Block* block) {
  h5::File file(filename);
  Group root = file.root();
  read_root_attrs(root, m);

  // Root groups that a later schema may define: report them as unsupported, not as typos.
  static const std::set<std::string> known = {
      "nodes", "materials", "sections", "transformations", "elements", "mass", "constraints", "damping",
      "time_series", "patterns", "recorders", "process", "interfaces", "regions"};
  for (const auto& c : root.children()) {
    if (!known.count(c)) unsupported("/" + c, "the groups of schema v0 (schema/v0/README.md)");
  }

  read_nodes(root, m, block);
  read_materials(root, m);
  read_sections(root, m);
  std::map<std::int32_t, ElementGroup::Beam> transformations;
  read_transformations(root, m, transformations);
  read_elements(root, m, transformations, block);
  read_interfaces(root, m, block);
  read_mass(root, m);
  read_constraints(root, m);
  read_damping(root, m);
  read_time_series(root, m);
  read_patterns(root, m, filename);
  read_recorders(root, m);
  read_regions(root, m, block);
  read_process(root, m, block);
  root.finish();

  validate(m, block == nullptr);
}
}  // namespace

Model read_model(const std::string& filename) {
  Model m;
  read_file(filename, m, nullptr);
  check_element_geometry(m);
  return m;
}

std::string no_positive_volume(ElementType type, Tag element) {
  std::string s = std::string(to_string(type)) + " element " + std::to_string(element) +
                  " has no positive volume at every integration point: its nodes n1 to n4 must be a right-handed corner "
                  "(n2 - n1, n3 - n1, n4 - n1); swap two of them";
  if (type == ElementType::TenNodeTetrahedron)
    s += ", with their edge nodes, or put the edge nodes in the order 1-2, 2-3, 3-1, 1-4, 3-4, 2-4 (VTK has the last two "
         "the other way round) and near the middle of their edges";
  return s;
}

namespace {

// The first element of a group of tetrahedra without a positive volume at every integration point; -1 without one.
template <class Shape>
Tag first_inside_out(const Model& m, const ElementGroup& g, const std::unordered_map<Tag, std::size_t>& row) {
  for (std::size_t e = 0; e < g.size(); ++e) {
    double xl[3][Shape::NNODE];
    bool known = true;
    for (std::size_t a = 0; a < Shape::NNODE && known; ++a) {
      const auto it = row.find(g.connectivity[Shape::NNODE * e + a]);
      known = it != row.end();  // a missing node is reported by the reader's own checks
      for (std::size_t d = 0; d < 3 && known; ++d) xl[d][a] = m.nodes.coords[3 * it->second + d];
    }
    if (known && !has_positive_volume<Shape>(xl)) return g.tags[e];
  }
  return -1;
}

// Every shell of a group: its nodes in order around it, its section's direction not across it (OpenSees stops there too).
template <class Shape>
void check_shells(const Model& m, const ElementGroup& g, const std::unordered_map<Tag, std::size_t>& row) {
  for (std::size_t e = 0; e < g.size(); ++e) {
    double xe[Shape::NNODE][3];
    bool known = true;
    for (std::size_t a = 0; a < Shape::NNODE && known; ++a) {
      const auto it = row.find(g.connectivity[Shape::NNODE * e + a]);
      known = it != row.end();
      for (std::size_t d = 0; d < 3 && known; ++d) xe[a][d] = m.nodes.coords[3 * it->second + d];
    }
    const int fault = known ? shell_fault<Shape>(xe, g.shell.axis.data()) : 0;
    const std::string where = "/elements/" + g.id + ": " + to_string(g.type) + " element " + std::to_string(g.tags[e]);
    if (fault == 1)
      invalid(where + " has no positive area at every integration point: its nodes must follow each other around the shell "
                      "and not lie on a line");
    if (fault == 2)
      invalid(where + " lies across the group's local_axis, which must have a part in the shell: give the element a group "
                      "with another local_axis, or omit it for the elements' default");
  }
}

}  // namespace

void check_element_geometry(const Model& m) {
  if (std::none_of(m.elements.begin(), m.elements.end(),
                   [](const ElementGroup& g) {
                     return is_beam(g.type) || g.type == ElementType::Cable || is_tetrahedron(g.type) || is_shell(g.type);
                   }))
    return;
  std::unordered_map<Tag, std::size_t> row;
  row.reserve(m.nodes.size());
  for (std::size_t i = 0; i < m.nodes.size(); ++i) row.emplace(m.nodes.tags[i], i);
  auto vec = [](const double* v) {
    std::ostringstream o;
    o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ")";
    return o.str();
  };
  for (const auto& g : m.elements) {
    if (is_tetrahedron(g.type)) {
      const Tag bad = g.type == ElementType::FourNodeTetrahedron ? first_inside_out<Tet4Shape>(m, g, row)
                                                                 : first_inside_out<Tet10Shape>(m, g, row);
      if (bad >= 0) invalid("/elements/" + g.id + ": " + no_positive_volume(g.type, bad));
    }
    if (g.type == ElementType::FourNodeShell) check_shells<FourNodeShellShape>(m, g, row);
    if (g.type == ElementType::ThreeNodeShell) check_shells<ThreeNodeShellShape>(m, g, row);
    if (g.type == ElementType::Cable)
      for (std::size_t e = 0; e < g.size(); ++e) {
        const auto ri = row.find(g.connectivity[2 * e]), rj = row.find(g.connectivity[2 * e + 1]);
        if (ri == row.end() || rj == row.end()) continue;
        const double *xi = &m.nodes.coords[3 * ri->second], *xj = &m.nodes.coords[3 * rj->second];
        if (std::equal(xi, xi + 3, xj))
          invalid("/elements/" + g.id + ": Cable element " + std::to_string(g.tags[e]) + " has no length: its nodes " +
                  std::to_string(ri->first) + " and " + std::to_string(rj->first) + " lie at one place");
      }
    if (!is_beam(g.type)) continue;
    CrdTransf3dParams p{};
    for (std::size_t d = 0; d < 3; ++d) {
      p.vecxz[d] = g.beam.vecxz[d];
      p.nodeIOffset[d] = g.beam.offset_i[d];
      p.nodeJOffset[d] = g.beam.offset_j[d];
    }
    for (std::size_t e = 0; e < g.size(); ++e) {
      const auto ri = row.find(g.connectivity[2 * e]), rj = row.find(g.connectivity[2 * e + 1]);
      if (ri == row.end() || rj == row.end()) continue;  // a missing node is reported by the reader's own checks
      const double* xi = &m.nodes.coords[3 * ri->second];
      const double* xj = &m.nodes.coords[3 * rj->second];
      CrdTransf3dGeometry geo{};
      const int status = crd_transf_3d_geometry(p, xi, xj, geo);
      const std::string where = "/elements/" + g.id + ": element " + std::to_string(g.tags[e]);
      if (status == -2)
        invalid(where + " has zero length: its nodes " + std::to_string(ri->first) + " and " + std::to_string(rj->first) +
                ", with the joint offsets of transformation " + std::to_string(g.beam.transformation) + ", coincide");
      if (status == -3)
        invalid(where + " runs along " + vec(geo.R[0]) + " and the vecxz " + vec(p.vecxz) + " of transformation " +
                std::to_string(g.beam.transformation) +
                " is parallel to it, so its local axes are undefined (schema/v0/README.md 3.3.2): give the member a "
                "transformation whose vecxz is not along it");
    }
  }
}

ModelBlock read_model_block(const std::string& filename, int part, int parts) {
  if (parts < 1 || part < 0 || part >= parts) throw std::invalid_argument("read_model_block: no such part");
  ModelBlock b;
  Block block{part, parts, &b};
  read_file(filename, b.model, &block);
  // The checks a block can make by itself: node tags positive, element tags positive, each group's material.
  for (const auto t : b.model.nodes.tags) {
    if (t <= 0) invalid("/nodes/tags: node tag " + std::to_string(t) + " is not positive");
    if (t >= kMaxTag) unsupported_tag("/nodes/tags: node", t);
  }
  check_group_materials(b.model);
  for (const auto& g : b.model.elements)
    for (const auto t : g.tags) {
      if (t <= 0) invalid("/elements/" + g.id + "/tags: element tag " + std::to_string(t) + " is not positive");
      if (t >= kMaxTag) unsupported_tag("/elements/" + g.id + "/tags: element", t);
    }
  return b;
}

}  // namespace femorax::io
