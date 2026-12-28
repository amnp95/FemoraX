#pragma once

// Host-side model, as read from a schema v0 file (schema/v0/README.md). Arrays keep the
// file's layout and OpenSees tags; the compile step renumbers and converts to the
// structure-of-arrays layout the kernels use.

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <memory>
#include <variant>
#include <vector>

namespace femorax::io {

struct SchemaVersion {
  int major = 0;
  int minor = 0;
};

// The schema version this reader implements. It reads files of the same major version
// with a minor version up to this one, and the 0.x files (up to 0.7) except their H5DRM
// patterns: 1.0 changed what an H5DRM pattern means (the DRM file is read in its own frame,
// with no flip of z; schema/v0/README.md).
inline constexpr SchemaVersion reader_schema_version{1, 27};
inline constexpr int last_v0_minor = 7;

// Femora's own identifiers, kept for messages only (never used to resolve references).
struct Metadata {
  std::optional<std::int32_t> femora_tag;
  std::optional<std::string> femora_name;
};

// Node and element tags as the file has them (schema 1.18: int32 or int64 in the file, int64 in memory, so a model may
// pass 2^31 nodes or elements). The compile step numbers nodes, elements and equations with 32-bit indices per piece
// (performance rule 4); a tag never indexes an array.
using Tag = std::int64_t;
// Node and element tags FemoraX supports are below 2^53: a tag then passes exactly through a double (the reductions of
// a failed element's tag over the processes) and through the setup's keys (tag x 64 + DOF). The schema allows any
// positive int64; a larger tag is an unsupported component.
inline constexpr Tag kMaxTag = Tag{1} << 53;

struct Nodes {
  std::vector<Tag> tags;            // [N]
  std::vector<double> coords;       // [N * ndm], row-major as in the file
  std::vector<std::int32_t> ndf;    // [N]
  std::size_t size() const { return tags.size(); }
};

// ---------------------------------------------------------------------------
struct ElasticIsotropicData {
  double E = 0.0, nu = 0.0, rho = 0.0;
};

// nDMaterial PressureDependMultiYield (schema 0.4), Femora's / OpenSees' Tcl names. Defaults
// of the optional items are those of OpenSees' Tcl parser (OPS_PressureDependMultiYield).
struct PressureDependMultiYieldData {
  std::int32_t nd = 3;
  double rho = 0.0, refShearModul = 0.0, refBulkModul = 0.0, frictionAng = 0.0,
         peakShearStra = 0.0, refPress = 0.0, pressDependCoe = 0.0, PTAng = 0.0, contrac = 0.0,
         dilat1 = 0.0, dilat2 = 0.0, liquefac1 = 0.0, liquefac2 = 0.0, liquefac3 = 0.0;
  std::int32_t noYieldSurf = 20;  // < 0: |noYieldSurf| user (gamma, G/Gmax) pairs
  std::vector<double> pairs;      // [|noYieldSurf| * 2], row-major (gamma, G/Gmax)
  double e = 0.6, cs1 = 0.9, cs2 = 0.02, cs3 = 0.7, pa = 101.0, c = 0.3;
};

// nDMaterial PressureIndependMultiYield (schema 0.4). OpenSees' parser requires every item
// but the pairs.
struct PressureIndependMultiYieldData {
  std::int32_t nd = 3;
  double rho = 0.0, refShearModul = 0.0, refBulkModul = 0.0, cohesi = 0.0, peakShearStra = 0.0,
         frictionAng = 0.0, refPress = 100.0, pressDependCoe = 0.0;
  std::int32_t noYieldSurf = 20;
  std::vector<double> pairs;
};

// nDMaterial DruckerPrager (schema 1.22), Femora's names: `nDMaterial DruckerPrager tag K G sigma_y rho rho_bar Kinf
// Ko delta1 delta2 H theta [massDensity [atm]]`. rho and rhoBar are friction parameters, density the mass density.
struct DruckerPragerData {
  double k = 0.0, G = 0.0, sigmaY = 0.0, rho = 0.0, rhoBar = 0.0, Kinf = 0.0, Ko = 0.0, delta1 = 0.0, delta2 = 0.0,
         H = 0.0, theta = 0.0, density = 0.0, atmPressure = 101.0;
};

// nDMaterial J2CyclicBoundingSurface (schema 1.22), Femora's names: `nDMaterial J2CyclicBoundingSurface tag G K su
// rho h m k_in chi beta` (Den is OpenSees' rho, the mass density; h0 is OpenSees' k_in).
struct J2CyclicBoundingSurfaceData {
  double G = 0.0, K = 0.0, Su = 0.0, Den = 0.0, h = 0.0, m = 0.0, h0 = 0.0, chi = 0.0, beta = 0.0;
};

// nDMaterial PressureDependMultiYield02 (schema 1.22), named as PressureDependMultiYield; defaults of OpenSees' Tcl
// parser. OpenSees' Hv and Pv are not in the schema (their defaults 0 and 1).
struct PressureDependMultiYield02Data {
  std::int32_t nd = 3;
  double rho = 0.0, refShearModul = 0.0, refBulkModul = 0.0, frictionAng = 0.0, peakShearStra = 0.0, refPress = 0.0,
         pressDependCoe = 0.0, PTAng = 0.0, contrac1 = 0.0, contrac3 = 0.0, dilat1 = 0.0, dilat3 = 0.0;
  std::int32_t noYieldSurf = 20;  // < 0: |noYieldSurf| user (gamma, G/Gmax) pairs
  std::vector<double> pairs;      // [|noYieldSurf| * 2], row-major (gamma, G/Gmax)
  double contrac2 = 5.0, dilat2 = 3.0, liquefac1 = 1.0, liquefac2 = 0.0, e = 0.6, cs1 = 0.9, cs2 = 0.02, cs3 = 0.7,
         pa = 101.0, c = 0.1;
};

// nDMaterial PressureDependMultiYield03 (schema 1.22), OpenSees' Tcl names; defaults of OpenSees' Tcl parser.
struct PressureDependMultiYield03Data {
  std::int32_t nd = 3;
  double rho = 0.0, refShearModul = 0.0, refBulkModul = 0.0, frictionAng = 0.0, peakShearStra = 0.0, refPress = 0.0,
         pressDependCoe = 0.0, PTAng = 0.0;
  std::int32_t mType = 0;
  double ca = 0.0, cb = 0.0, cc = 0.0, cd = 0.0, ce = 0.0, da = 0.0, db = 0.0, dc = 0.0;
  std::int32_t noYieldSurf = 20;
  std::vector<double> pairs;
  double liquefac1 = 1.0, liquefac2 = 0.0, pa = 101.0, c = 1.73;
};

// nDMaterial ManzariDafalias (schema 1.22), OpenSees' Tcl names (nd is the dilatancy exponent, Rho the mass density);
// the integration options with OpenSees' defaults.
struct ManzariDafaliasData {
  double G0 = 0.0, nu = 0.0, e_init = 0.0, Mc = 0.0, c = 0.0, lambda_c = 0.0, e0 = 0.0, ksi = 0.0, P_atm = 0.0,
         m = 0.0, h0 = 0.0, Ch = 0.0, nb = 0.0, A0 = 0.0, nd = 0.0, z_max = 0.0, cz = 0.0, Rho = 0.0;
  std::int32_t IntScheme = 1, TanType = 0, JacoType = 1;
  double TolF = 1.0e-7, TolR = 1.0e-7;
};

// `section Elastic tag E A Iz Iy G J` (3D). Sections share the materials table in memory (an
// element group names one by tag); the schema keeps them in /sections (docs/design.md, "Beams",
// step 5).
struct ElasticSection3dData {
  double E = 0.0, A = 0.0, Iz = 0.0, Iy = 0.0, G = 0.0, J = 0.0;
};

// `section ElasticMembranePlateSection tag E nu h rho [Ep_mod]`: an elastic shell section; Ep_mod times E is the modulus in
// bending.
struct ElasticShellSectionData {
  double E = 0.0, nu = 0.0, h = 0.0, rho = 0.0, Ep_mod = 1.0;
};

// Concrete that cracks and crushes (docs/design.md, "Shells", step 6; OpenSees' `nDMaterial ASDConcrete3D`): a law in tension and
// one in compression, given by points (total strain, stress, damage; damage may be empty: 0), and the size of element whose
// fracture energy they are (0: used as they are in elements of any size).
struct ConcreteLawData {
  std::vector<double> strain, stress, damage;
};
struct PlasticDamageConcreteData {
  double E = 0.0, nu = 0.0, rho = 0.0, Kc = 2.0 / 3.0, cdf = 0.0;
  ConcreteLawData tension, compression;
  double lch_ref = 0.0;
};

inline constexpr int kUniaxialTypes = 8;    // the physics' kUniaxialTypes (asserted in the registry)
inline constexpr int kUniaxialParams = 10;  // the physics' kUniaxialMaxParam (asserted in the registry)
// A uniaxial material of a fiber: its type (femorax::UniaxialType: 0 Elastic, 1 Steel01, 2 Concrete02, 3 Steel02,
// 4 Concrete01, 5 ElasticPP, 6 ENT, 7 Hardening)
// and its parameters as the physics packs them (physics/materials/uniaxial/).
struct UniaxialData {
  std::int32_t type = 0;
  std::array<double, kUniaxialParams> v{};
};

// A uniaxial material as the file names it (/materials/uniaxial/<tag>, schema 1.4); fiber
// sections hold their own resolved copies.
struct UniaxialMaterial {
  std::int32_t tag = 0;
  UniaxialData data;
  Metadata meta;
};

// `section Fiber tag -GJ GJ { ... }` (3D), every patch and layer already a list of fibers, in the
// section's order. In memory the section holds its uniaxial parameter sets, resolved (the schema,
// docs/design.md "Fiber sections and uniaxial materials" step 5, will name them by tag).
// The largest fiber size class and the uniaxial parameter sets a section may hold (the registry
// asserts both against the physics).
inline constexpr int kMaxFibers = 256;
// The largest Fiber section inside an Aggregator or a Parallel section (fewer size classes are
// registered for those: each is one more instantiation of the beam kernels).
inline constexpr int kMaxCompositeFibers = 128;
inline constexpr int kMaxFiberMaterials = 4;
struct FiberSection3dData {
  double GJ = 0.0;
  bool centroid = true;                 // false: -noCentroid
  std::vector<double> fibers;           // [3 * n]: y, z, area
  std::vector<std::int32_t> material;   // [n]: index into materials
  std::vector<UniaxialData> materials;
};

// `section LayeredShell tag n mat1 h1 ...`: the layers of a shell from its bottom face to its top one, each of an elastic plate, of
// concrete, or of smeared bars at an angle (degrees from the section's first axis; OpenSees' PlateRebar). In memory the section
// holds its materials, resolved. The registry asserts the limits against the physics.
inline constexpr int kMaxShellLayers = 32;
inline constexpr int kMaxShellLayerMaterials = 8;
inline constexpr int kMaxShellConcretes = 2;
struct BarLayerData {
  UniaxialData steel;
  double angle = 0.0, rho = 0.0;
};
// Steel plates that yield (docs/design.md, "Cables, links and yielding steel"; OpenSees' J2PlateFibre).
struct PlasticSteelData {
  double E = 0.0, nu = 0.0, rho = 0.0;
  double fy = 0.0, Hiso = 0.0, Hkin = 0.0;
};
struct LayeredShellSectionData {
  std::vector<double> thickness;        // [n], bottom to top
  std::vector<std::int32_t> material;   // [n]: index into materials
  std::vector<std::variant<ElasticIsotropicData, PlasticDamageConcreteData, BarLayerData, PlasticSteelData>> materials;
};
// A material for the layers of a LayeredShell section only (/materials/nd types PlasticDamageConcrete and SmearedRebar,
// schema 1.25, and PlasticSteel, 1.26), as the file names it; the sections hold their own resolved copies.
inline constexpr int kMaxConcreteLawPoints = 15;  // besides the origin (the registry asserts it against the physics)
struct LayerMaterial {
  std::int32_t tag = 0;
  std::variant<PlasticDamageConcreteData, BarLayerData, PlasticSteelData> data;
  Metadata meta;
};

// Sections have a tag space of their own (OpenSees, Femora): `section Elastic 1` and
// `nDMaterial ElasticIsotropic 1` may both exist; look materials up by (kind, tag).
struct NDMaterial;
bool is_section(const NDMaterial& m);
bool is_shell_section(const NDMaterial& m);

// `section Aggregator tag mat1 code1 ... -section base` (docs/design.md, "Aggregator and Parallel
// sections"): the base section (a copy: Elastic or Fiber) and the added uniaxial materials with
// their response codes (OpenSees' SECTION_RESPONSE values: 3 Vy, 5 Vz, 6 T, ...), in the
// command's order. In memory the section holds its base and its materials, resolved.
struct AggregatorSectionData {
  std::shared_ptr<const NDMaterial> base;
  std::vector<UniaxialData> additions;
  std::vector<std::int32_t> codes;
};

// `section Parallel tag sec1 sec2 ...`: the sections that act together (copies, resolved), in the
// command's order.
struct ParallelSectionData {
  std::vector<std::shared_ptr<const NDMaterial>> sections;
};

// No material: the pile-soil spring's (its parameters are its element group's own).
struct NoMaterialData {};

struct NDMaterial {
  std::int32_t tag = 0;
  std::variant<ElasticIsotropicData, PressureDependMultiYieldData, PressureIndependMultiYieldData,
               ElasticSection3dData, FiberSection3dData, AggregatorSectionData, ParallelSectionData, NoMaterialData,
               DruckerPragerData, J2CyclicBoundingSurfaceData, PressureDependMultiYield02Data,
               PressureDependMultiYield03Data, ManzariDafaliasData, ElasticShellSectionData, LayeredShellSectionData>
      data;
  Metadata meta;
};

const char* material_type_name(const NDMaterial& m);
// Whether the material has stages (updateMaterialStage): the multi-yield soil materials.
bool has_material_stage(const NDMaterial& m);
// The stage a material starts in, as in OpenSees: 0 (elastic) for the multi-yield materials, 1 (its own law) for
// DruckerPrager, J2CyclicBoundingSurface and ManzariDafalias.
int initial_material_stage(const NDMaterial& m);

// ---------------------------------------------------------------------------
enum class ElementType { StdBrick, SSPbrick, DispBeamColumn, ForceBeamColumn, TrussSection, PileSpring, PML, EmbeddedNodeContact,
                         FourNodeTetrahedron, TenNodeTetrahedron, FourNodeShell, ThreeNodeShell, Cable, Link, NodeContact };
// The pile-soil spring (docs/design.md, "Embedded piles"): made by the compile step's setup, in memory only.
inline constexpr int kPileSpringNodes = 16;     // pile nodes of the spring element's smallest size class
inline constexpr int kPileSpringMaxNodes = 64;  // and of its largest (classes 16, 32, 64)
// The beam-column elements (two 6-DOF nodes, a section and a transformation).
inline bool is_beam(ElementType t) { return t == ElementType::DispBeamColumn || t == ElementType::ForceBeamColumn; }
// The elements whose "material" is a section (the sections' tag space).
constexpr bool is_shell(ElementType t) { return t == ElementType::FourNodeShell || t == ElementType::ThreeNodeShell; }
// Beams and trusses: lines, whose connected structures several processes keep in one piece.
// Elements between two nodes: lines in the output, never cut from what they connect to.
inline bool is_member(ElementType t) { return is_beam(t) || t == ElementType::TrussSection || t == ElementType::Cable || t == ElementType::Link; }
inline bool uses_section(ElementType t) { return is_beam(t) || t == ElementType::TrussSection || is_shell(t); }

// A node against another one or against the ground it lies in.
constexpr bool is_contact(ElementType t) { return t == ElementType::EmbeddedNodeContact || t == ElementType::NodeContact; }

// The solid elements with an nD material and 3-DOF nodes (docs/design.md, "Tetrahedra").
constexpr bool is_brick(ElementType t) { return t == ElementType::StdBrick || t == ElementType::SSPbrick; }
constexpr bool is_tetrahedron(ElementType t) {
  return t == ElementType::FourNodeTetrahedron || t == ElementType::TenNodeTetrahedron;
}

const char* to_string(ElementType t);
// What is wrong with a tetrahedron that has no positive volume at every integration point.
std::string no_positive_volume(ElementType type, Tag element);
int node_count(ElementType t);
struct ElementGroup;
// The nodes of each element of a group: node_count(type), or a pile spring's class.
int node_count(const ElementGroup& g);
// Whether a group's contacts are solved in the step, and so are not a batch of elements.
bool solved_in_step(const ElementGroup& g);

struct ElementGroup {
  std::string id;                       // group name in /elements
  ElementType type = ElementType::StdBrick;
  std::int32_t material = 0;            // tag of an NDMaterial
  std::array<double, 3> body_force{};   // b1 b2 b3
  bool lumped = false;                  // stdBrick -lumped, the tetrahedra; SSPbrick always lumps
  // The element's own parameters as bytes (the pile-soil spring's, made by the setup; in memory only).
  std::vector<unsigned char> element_params;
  // dispBeamColumn (docs/design.md, "Beams"): its geomTransf, the number of integration
  // points, and the mass: the section's geometry times `density` (mass per volume, with the
  // rotary inertia), or `mass_per_length` when it is >= 0 (OpenSees' -mass; the rotary inertia
  // then from mass_per_length / A); `consistent_mass` (-cMass) for implicit stages.
  struct Beam {
    std::int32_t transformation = 0;  // the /transformations tag (schema 1.1)
    int transf = 0;  // 0 Linear, 1 PDelta, 2 Corotational (read, not supported yet)
    std::array<double, 3> vecxz{0.0, 0.0, 1.0};
    std::array<double, 3> offset_i{}, offset_j{};
    int points = 5;
    double density = 0.0;
    double mass_per_length = -1.0;
    bool consistent_mass = false;
    int max_iterations = 10;  // forceBeamColumn: -iter maxIters tol (Femora's defaults)
    double tolerance = 1.0e-12;
  } beam;
  // trussSection (docs/design.md, "Truss"): `element trussSection tag i j secTag [-rho rho]
  // [-cMass flag] [-doRayleigh flag]`. node_ndf: the DOFs of its nodes (3 or 6, the same for
  // every node of the group).
  struct Truss {
    double rho = 0.0;  // mass per length
    bool consistent_mass = false;
    bool do_rayleigh = false;
    int node_ndf = 6;
  } truss;
  // FourNodeShell, ThreeNodeShell (docs/design.md, "Shells"): OpenSees' -local, the direction whose part in the shell is the
  // section's x axis; zeros: the element's default.
  struct Shell {
    std::array<double, 3> axis{};
  } shell;
  // A pile spring's size class (pile nodes; the element has twice as many nodes: the pile's, then
  // their shadows). Set by the compile step's setup.
  int pile_class = kPileSpringNodes;
  // PML (schema 1.20; OpenSees' `element PML` in 3D, PML3DVISCOUS; docs/design.md, "PML"): 8 nodes of
  // 9 DOFs, an ElasticIsotropic material, the layer's thickness, the mesh type and its 6 parameters
  // (General: Xref Yref Zref n1 n2 n3; Box: XC YC ZC L W H), the stretch profile from m, R and Cp (Cp < 0:
  // the material's P-wave speed) or given as alpha0 and beta0, and the extended Newmark parameters.
  struct Pml {
    double thickness = 0.0;
    int mesh_type = 1;  // 0 General, 1 Box
    std::array<double, 6> mesh_parameters{};
    double m = 2.0, R = 1.0e-8, Cp = -1.0;
    bool alpha_beta = false;  // alpha0 and beta0 given
    double alpha0 = 0.0, beta0 = 0.0;
    std::array<double, 4> newmark{0.5, 0.25, 1.0 / 12.0, 1.0 / 48.0};  // gamma beta eta keisi
  } pml;
  // EmbeddedNodeContact (schema 1.21; OpenSees pull request #1828): an embedded node and the four corners of
  // its host tetrahedron, all with 3 DOFs, a penalty Mohr-Coulomb contact. The material is a material without
  // data that the reader adds. Each element's contact normal (host towards the embedded node, normalized as
  // OpenSees does) is one of `orients`, by `orient_of` (one index per element).
  struct Contact {
    double Kn = 0.0, Kt = 0.0, mu = 0.0;
    int int_type = 0;  // 0 implicit, 1 IMPL-EX
    std::vector<std::array<double, 3>> orients;
    std::vector<std::int32_t> orient_of;
    // Contacts solved in the step (schema 1.27; docs/design.md, "Contacts solved in the step"): no penalty, Kn, Kt and int_type
    // unused. `solved`: an EmbeddedNodeContact group's; a NodeContact always is one: two nodes with 3 or more DOFs, the normal
    // from the first to the second, and how far they can close before they touch (one gap per element; none: the nodes'
    // distance along the normal).
    bool solved = false;
    std::vector<double> gaps;
  } contact;
  // Cable (docs/design.md, "Cables, links and yielding steel"): a straight bar that moves and turns without limit and, without
  // `compression`, carries tension only. `EA` of the cable without tension, `rho` its mass per length, `tension` what it
  // carries in the model's own geometry: one value, one per element, or none (0). A cable of unstretched length L between nodes
  // at the distance d has EA (d / L - 1): negative for one that is longer than d and hangs loose.
  // Its nodes all have node_ndf DOFs (3 or 6).
  struct Cable {
    double EA = 0.0, rho = 0.0;
    bool compression = false;
    std::vector<double> tension;
    int node_ndf = 6;
  } cable;
  // Link: springs between two nodes, one uniaxial law for each of the `directions` (0-2: displacement along the local axes,
  // 3-5: rotation about them), at the share `position` of the way from the first node to the second. The local axes: x, and
  // y in the plane of x and y.
  struct Link {
    std::array<double, 3> x{1.0, 0.0, 0.0}, y{0.0, 1.0, 0.0};
    double position = 0.5;
    std::vector<std::int32_t> directions;
    std::vector<UniaxialData> laws;
    int node_ndf = 6;
  } link;
  std::vector<Tag> tags;                // [M]
  std::vector<Tag> connectivity;        // [M * node_count(group)], node tags
  Metadata meta;
  std::size_t size() const { return tags.size(); }
};
// A link's local axes x, y, z in rows, right-handed and orthonormal. Throws ModelError when its x and y do not give any.
std::array<double, 9> link_axes(const ElementGroup& g);

// One row per DOF (1-based DOF numbers, as in OpenSees).
struct NodalMass {
  std::vector<Tag> node;
  std::vector<std::int32_t> dof;
  std::vector<double> value;
};

struct Fix {
  std::vector<Tag> node;
  std::vector<std::int32_t> dof;
};

// Exact linear constraints (docs/design.md, "Exact constraints u = T q"; schema 1.2): `rigidLink beam|bar master slave`, `rigidDiaphragm perp master slave...`, and the
// embedded node (the node, its host element's tag, whether its rotations are tied too).
struct RigidLink {
  std::string type = "beam";  // "beam" or "bar"
  Tag master = 0, slave = 0;
};
struct RigidDiaphragm {
  int perp = 3;  // the axis normal to the plane, 1-based
  Tag master = 0;
  std::vector<Tag> slaves;
};
struct EmbeddedNode {
  Tag node = 0, host = 0;  // host: an element tag (an 8-node brick so far), or -1
  bool rot = false;
  // With host = -1: four nodes spanning a tetrahedron around the node (OpenSees'
  // ASDEmbeddedNodeElement corners), whose barycentric coordinates are the weights.
  std::array<Tag, 4> corners{0, 0, 0, 0};
  // In memory only: the host's eight nodes, when the host itself is not in this model (another process's piece).
  std::vector<Tag> host_nodes{};
};

// A DOF whose value is a fixed weighted sum of other nodes' DOFs. In memory only (no schema): made by
// the compile step's setup of the pile-soil interface for the shadows of the pile nodes (docs/design.md,
// "Embedded piles", step 8): virtual nodes whose six values are the soil's mean motion.
struct WeightedDof {
  Tag node = 0;  // tag
  int dof = 0;   // 0-based
  struct Term {
    Tag node = 0;
    int dof = 0;
    double weight = 0.0;
  };
  std::vector<Term> terms;
  // Exact rows take the exact T^T M T mass block in explicit stages (the beam DOFs of OpenSees' embedded beam
  // interface, which carry the pile's mass); the others are lumped (the spring's massless shadows).
  bool exact = false;
};

// A pile-soil interface (docs/design.md, "Embedded piles"): the beam elements of its piles (each
// connected chain of them is one straight pile), the piles' radius, and optionally the bricks the
// piles may stand in (empty: every 8-node brick). In memory until the schema's text is approved.
// A pile-soil interface (schema 1.12, /interfaces/piles/<index>; docs/design.md, "Embedded piles"):
// the piles' beam elements, their outer radius, optionally the bricks they may lie in (empty: every
// brick). run_model sets it up (compile::add_pile_springs).
struct PileInterface {
  std::string name;
  std::vector<Tag> elements;
  double radius = 0.0;
  std::vector<Tag> bricks;
  // OpenSees' points of the tie (schema 1.15; Femora's defaults): n_peri around the pile in each ring, n_long
  // rings along each beam element.
  int n_peri = 8, n_long = 10;
};

struct EqualDof {
  std::vector<Tag> retained, constrained;
  std::vector<std::int32_t> dof;
  // equalDOF command of each row (schema 0.2), or empty: each (retained, constrained) pair
  // is then one command.
  std::vector<std::int32_t> command;
};

struct RayleighRegion {
  std::string id;  // group name; regions apply in file order, the last one wins
  double alphaM = 0.0, betaK = 0.0, betaKinit = 0.0, betaKcomm = 0.0;
  std::vector<Tag> elements;
  // Nodes whose nodal masses take alphaM besides the nodes of the region's elements (schema 1.9;
  // OpenSees' `region -node`, and the global `rayleigh` command with every node): a floor mass on
  // a diaphragm's master node, which no element touches.
  std::vector<Tag> nodes;
  Metadata meta;
};

// Uniform damping per element region (docs/design.md, "Frequency-independent damping"):
// Femora's `damping Uniform` attached with `region ... -damp`, /damping/uniform (schema 0.7).
struct UniformDampingRegion {
  std::string id;               // group name; regions apply in file order, the last one wins
  double ratio = 0.0;           // the damping ratio over the band
  double freq1 = 0.0, freq2 = 0.0;
  double activate_time = 0.0, deactivate_time = 1e20;
  std::optional<std::int32_t> factor_series;  // -fact: a time-series tag (not supported yet)
  std::string fit = "femorax";  // or "opensees"
  // Per-group ratios (docs/design.md, "Per-group ratios": Femora's -volume / -shear): the mean and
  // the deviatoric stress of solid elements damped at their own ratios; a group not given takes `ratio`.
  std::optional<double> ratio_volume, ratio_shear;
  std::vector<Tag> elements;
  Metadata meta;
};

// ---------------------------------------------------------------------------
struct PathSeries {
  std::int32_t tag = 0;
  double factor = 1.0;
  std::optional<double> dt;    // uniform spacing (OpenSees PathSeries) ...
  std::vector<double> time;    // ... or explicit times (OpenSees PathTimeSeries)
  std::vector<double> values;
  bool use_last = false;
  bool prepend_zero = false;
  Metadata meta;
};

// `timeSeries Constant tag [-factor f]` (value f) and `timeSeries Linear tag [-factor f]` (value
// f t), schema 1.8: the series of Plain patterns.
struct SimpleSeries {
  std::int32_t tag = 0;
  bool linear = false;
  double factor = 1.0;
  Metadata meta;
};

// `pattern Plain tag tsTag [-fact f] { load node v1 v2 ... }` (schema 1.8): nodal loads, one row
// per loaded DOF as /mass. The applied force is factor x series(t) x value; `load_const` holds
// it at its value of that moment (OpenSees' loadConst).
// An element load of a Plain pattern (schema 1.11; OpenSees' eleLoad -type -beamUniform /
// -beamPoint): on beams, in the member's local axes.
struct ElementLoad {
  std::string id;                       // the group's name in the file
  bool point = false;                   // false: beamUniform, true: beamPoint
  std::vector<Tag> elements;            // element tags (dispBeamColumn, forceBeamColumn)
  double y = 0.0, z = 0.0, x = 0.0;     // Wy, Wz, Wx (per length) or Py, Pz, Px
  double xL = 0.0;                      // beamPoint: the position from node i, 0 to 1
};

struct PlainPattern {
  std::int32_t tag = 0;
  std::int32_t series = 0;  // a SimpleSeries tag
  double factor = 1.0;
  std::vector<Tag> node;                // node tags
  std::vector<std::int32_t> dof;        // dof 1-based
  std::vector<double> value;
  std::vector<ElementLoad> element_loads;  // schema 1.11
  Metadata meta;
};

struct UniformExcitation {
  std::int32_t tag = 0;
  std::int32_t dof = 1;     // 1-based direction
  std::int32_t accel = 0;   // time series tag
  double vel0 = 0.0;
  double factor = 1.0;
  Metadata meta;
};

// The Domain Reduction Method input motion (schema 0.6): OpenSees' H5DRM pattern, Femora's
// model.pattern.h5drm. The DRM data (station coordinates, flags, displacement and
// acceleration histories) stays in its own HDF5 file.
struct H5DrmPattern {
  std::int32_t tag = 0;
  std::string file;  // as written in the model file
  std::string path;  // resolved: relative paths are relative to the model file's folder
  double factor = 1.0, crd_scale = 1.0, distance_tolerance = 1e-6;
  bool do_coordinate_transformation = false;
  double T[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double x0[3] = {0, 0, 0};
  Metadata meta;
};

// ---------------------------------------------------------------------------
enum class NodeResponse { Disp, Vel, Accel };

struct NodeRecorder {
  std::string file;
  NodeResponse response = NodeResponse::Disp;
  bool time = false;
  std::optional<double> dT;
  std::int32_t precision = 6;
  bool close_on_write = false;
  std::vector<Tag> nodes;
  std::vector<std::int32_t> dofs;
  std::vector<std::int32_t> time_series;  // empty, or one tag per DOF
};

struct VtkhdfRecorder {
  std::string file;
  std::optional<double> dT;
  std::optional<double> rTolDt;
  // subset of disp vel accel (node data) and, since 0.4, stress3D6 strain3D6 (element data:
  // the average over the element's integration points), in file order
  std::vector<std::string> responses;
  // What it records (schema 1.18): the elements of a /regions entry together with `elements`, each with its nodes;
  // or `nodes` only (points, node responses only); none of the three: the whole model.
  std::string region;                  // a Model::regions name, or empty
  std::vector<Tag> elements;           // since 0.1
  std::vector<Tag> nodes;              // since 1.18
};

struct Recorder {
  std::string name;
  std::variant<NodeRecorder, VtkhdfRecorder> data;
  Metadata meta;
};

// ---------------------------------------------------------------------------
enum class AnalysisType { Transient, Static };
enum class Integrator { ExplicitDifference, CentralDifference, Newmark, LoadControl };
enum class Algorithm { Linear, Newton, ModifiedNewton };
enum class Preconditioner { Auto, Jacobi };  // Auto: FemoraX chooses (Jacobi today)
enum class ConstraintHandler { Transformation, Plain };
// The convergence tests. UnbalanceRatio is FemoraX's own and not in the schema: the purpose stages' Newton test, the
// largest unbalanced force over the largest unbalanced force at the start of a step so far in the run (the measure
// dynamic relaxation converges on, so both solutions of a purpose stage mean the same equilibrium).
enum class TestType { NormUnbalance, NormDispIncr, EnergyIncr, UnbalanceRatio };
// How a Static stage's load steps reach equilibrium (schema 1.14): Newton-type iterations with the matrix-free
// Krylov solve, or dynamic relaxation (docs/design.md, "Dynamic relaxation for static stages").
enum class StaticSolution { Krylov, Relaxation };

const char* to_string(Integrator i);
bool is_explicit(Integrator i);

struct AnalysisStep {
  std::string name;
  AnalysisType type = AnalysisType::Transient;
  double dt = 0.0;                         // Transient only
  std::optional<std::int32_t> num_steps;  // exactly one of num_steps, final_time
  std::optional<double> final_time;
  Integrator integrator = Integrator::ExplicitDifference;
  double gamma = 0.0, beta = 0.0;          // Newmark
  std::string newmark_form = "D";
  // LoadControl (Static, schema 0.3): integrator LoadControl incr numIter minIncr maxIncr.
  double load_increment = 0.0;
  std::int32_t load_num_iter = 1;
  std::optional<double> load_min_increment, load_max_increment;
  Algorithm algorithm = Algorithm::Linear;
  // ModifiedNewton options (schema 0.3): -initial, -factoronce.
  bool modified_newton_initial = false, modified_newton_factor_once = false;
  // FemoraX solver options (schema 0.3, all optional; absent: FemoraX chooses).
  std::optional<double> solver_tolerance;
  std::optional<std::int32_t> solver_max_iterations;
  Preconditioner preconditioner = Preconditioner::Auto;
  ConstraintHandler constraint_handler = ConstraintHandler::Transformation;
  std::string numberer;                    // recorded, not used
  std::string system;                      // recorded, not used
  std::optional<TestType> test_type;
  std::optional<double> test_tol;
  std::optional<std::int32_t> test_max_iter;
  std::optional<std::int32_t> max_retries, num_sublevels, num_substeps;
  bool initialize = false;
  bool allow_unstable_dt = false;
  // Static stages (schema 1.14): the solution method and dynamic relaxation's settings: the largest unbalanced force
  // over the largest applied force at convergence, FLAC's local damping coefficient, the pseudo-time steps allowed
  // per load step.
  StaticSolution solution = StaticSolution::Krylov;
  double relaxation_tolerance = 1e-5;
  double relaxation_damping = 0.8;
  std::int64_t relaxation_max_steps = 1000000;
  // In memory only (tests): the pieces a relaxation load step starts in (docs/design.md, "General gravity"); 1, the
  // default, is one piece, cut into pieces when it stalls.
  std::int32_t relaxation_pieces = 1;
  // Relaxation's mass at the start of the stage, a factor on the density scaling's (in memory, tests: a mass too
  // light makes the pseudo motion diverge, and the stage doubles it until it does not).
  double relaxation_mass_factor = 1.0;
};

struct PatternStep { std::int32_t tag = 0; };
struct RecorderStep { std::string name; };
struct SetTimeStep { double time = 0.0; };
struct LoadConstStep { std::optional<double> time; };
struct WipeAnalysisStep {};
// updateMaterialStage -material <tag> -stage <stage>, for each listed material (schema 0.4;
// Femora's update_material_stage_to_elastic / _to_plastic actions).
struct UpdateMaterialStageStep {
  std::vector<std::int32_t> materials;
  std::int32_t stage = 0;  // 0 elastic, 1 plastic
};

// Staged construction (docs/design.md, "Activation and deactivation"; schema 1.16, process kinds activate and
// deactivate): the elements of a region (Model::regions) and / or a tag list activated (stress-free: their current
// shape is their reference, their material starts afresh) or deactivated (their forces released), between analysis
// stages.
struct ActivationStep {
  bool activate = true;                // false: deactivate
  std::string region;                  // a Model::regions name, or empty
  std::vector<Tag> elements;           // element tags
};

// Purpose stages (docs/design.md, "Stages by purpose"; schema 1.17, process kinds gravity, static and dynamic): what a
// stage is for, FemoraX choosing how (the detailed stages each runs as: purpose_stages.hpp).
// gravity: the model brought to rest under the loads active at this point (the elements' body forces and the active
// patterns at pseudo-time t + 1), by dynamic relaxation; with `plastic`, the materials with an elastic stage that are
// still elastic are balanced first, then switched to their own law and balanced again; then the loads are held
// (loadConst) and the time is set to 0.
struct GravityStep {
  bool plastic = true;
  double tolerance = 1e-5;  // the largest unbalanced force over the largest applied force
};
// static: the loads applied in `steps` equal steps of pseudo-time from t to t + 1 (LoadControl at 1 / steps), each
// solved by Newton with the matrix-free Krylov solve or by dynamic relaxation; the loads are held after it.
// `tolerance` (schema 1.19): the largest unbalanced force over the largest force applied so far at which a load step
// has converged; 0: the solution's default (Newton 1e-8, relaxation 1e-5).
struct StaticStep {
  std::int32_t steps = 1;
  StaticSolution solution = StaticSolution::Krylov;
  double tolerance = 0.0;
};
// dynamic: from the current time to final_time, explicit (ExplicitDifference at `safety` times the stable step FemoraX
// computes) or implicit (Newmark, average acceleration, with Newton at about dt).
enum class DynamicScheme { Explicit, Implicit };
struct DynamicStep {
  double final_time = 0.0;
  DynamicScheme scheme = DynamicScheme::Explicit;
  double dt = 0.0;      // implicit only
  double safety = 0.9;  // explicit only
};

struct ProcessStep {
  std::string id;     // group name in /process (order)
  std::string label;  // Femora's description, may be empty
  std::variant<AnalysisStep, PatternStep, RecorderStep, SetTimeStep, LoadConstStep,
               WipeAnalysisStep, UpdateMaterialStageStep, ActivationStep, GravityStep, StaticStep, DynamicStep>
      step;
};

// ---------------------------------------------------------------------------
struct Model {
  SchemaVersion version;
  int ndm = 3;
  std::string generator;
  std::string model_name;
  std::string units;

  Nodes nodes;
  std::vector<NDMaterial> materials;
  std::vector<UniaxialMaterial> uniaxial;  // /materials/uniaxial (schema 1.4), as read
  std::vector<LayerMaterial> layer_materials;  // of /materials/nd (schema 1.25, 1.26), as read
  std::vector<ElementGroup> elements;
  NodalMass mass;
  Fix fix;
  EqualDof equal_dof;
  std::vector<RigidLink> rigid_links;
  std::vector<RigidDiaphragm> rigid_diaphragms;
  std::vector<EmbeddedNode> embedded_nodes;
  std::vector<WeightedDof> weighted_dofs;  // in memory only
  std::vector<PileInterface> pile_interfaces;  // in memory only
  std::vector<RayleighRegion> rayleigh;
  std::vector<UniformDampingRegion> uniform;  // the last region of an element wins
  std::vector<PathSeries> time_series;
  std::vector<SimpleSeries> simple_series;  // schema 1.8
  std::vector<UniformExcitation> patterns;
  std::vector<PlainPattern> plain_patterns;  // schema 1.8
  std::vector<H5DrmPattern> drm_patterns;  // schema 0.6
  std::vector<Recorder> recorders;
  std::vector<ProcessStep> process;
  // Named element sets for process actions (staged construction; /regions, schema 1.16): name -> element tags.
  std::map<std::string, std::vector<Tag>> regions;

  // Non-fatal findings (for example overlapping damping regions), for the caller to print.
  std::vector<std::string> warnings;

  std::size_t element_count() const;
};

}  // namespace femorax::io
