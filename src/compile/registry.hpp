#pragma once

// Element and material registry (docs/design.md, "Registration"): the one place that maps
// model types onto physics types. Adding an element or material is its physics header plus
// one entry here (a small adapter from the model's data to its Params) and one line in the
// type list. Everything else (batches, lumped mass, kernels in every layout x scatter x
// geometry, benchmarks) is generic over the entries.
//
// Host code (it reads io::Model data); the kernels use the physics types it names.

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "io/h5.hpp"
#include "io/model.hpp"
#include "compile/concrete_laws.hpp"
#include "compile/uniform_damping_fit.hpp"
#include "physics/contracts.hpp"
#include "physics/damping/uniform_damped.hpp"
#include "physics/damping/uniform_damped_section.hpp"
#include "physics/elements/disp_beam_3d.hpp"
#include "physics/elements/force_beam_3d.hpp"
#include "physics/elements/truss_section_3d.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/elements/four_node_tetrahedron.hpp"
#include "physics/elements/ten_node_tetrahedron.hpp"
#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "physics/elements/pile_spring_element.hpp"
#include "physics/elements/pml_3d.hpp"
#include "physics/elements/embedded_node_contact.hpp"
#include "physics/elements/cable_3d.hpp"
#include "physics/elements/link_3d.hpp"
#include "physics/materials/no_material.hpp"
#include "physics/materials/pressure_depend_multi_yield.hpp"
#include "physics/materials/pressure_depend_multi_yield02.hpp"
#include "physics/materials/pressure_depend_multi_yield03.hpp"
#include "physics/materials/drucker_prager.hpp"
#include "physics/materials/j2_cyclic_bounding_surface.hpp"
#include "physics/materials/manzari_dafalias.hpp"
#include "physics/materials/pressure_independ_multi_yield.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/elastic_shell_section.hpp"
#include "physics/sections/fiber_section_3d.hpp"
#include "physics/sections/layered_shell_section.hpp"
#include "physics/sections/parallel_section.hpp"
#include "physics/sections/section_aggregator.hpp"

namespace femorax::registry {

template <class... T>
struct TypeList {};

// The I-th type of a TypeList (compile-time selection of an entry).
template <int I, class L>
struct TypeAt;
template <int I, class H, class... T>
struct TypeAt<I, TypeList<H, T...>> : TypeAt<I - 1, TypeList<T...>> {};
template <class H, class... T>
struct TypeAt<0, TypeList<H, T...>> {
  using type = H;
};

// --- Materials ---------------------------------------------------------------------------
struct ElasticIsotropicEntry {
  using Material = ElasticIsotropic;
  static constexpr const char* name = "ElasticIsotropic";
  static bool matches(const io::NDMaterial& m) {
    return std::holds_alternative<io::ElasticIsotropicData>(m.data);
  }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::ElasticIsotropicData>(m.data);
    return {d.E, d.nu, d.rho};
  }
};

// PressureDependMultiYield in surface buckets: the batch of a material is the smallest
// bucket that holds its surfaces. Another bucket is one more line in Materials below.
// `section Elastic` (3D): sections share the materials table in memory (io/model.hpp).
struct ElasticSection3dEntry {
  using Material = ElasticSection3d;
  static constexpr const char* name = "ElasticSection3d";
  static bool matches(const io::NDMaterial& m) { return std::holds_alternative<io::ElasticSection3dData>(m.data); }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::ElasticSection3dData>(m.data);
    return {d.E, d.A, d.Iz, d.Iy, d.G, d.J};
  }
};

// `section Fiber` (3D) in size classes: the batch of a section is the smallest class that holds
// its fibers (docs/design.md, "Fiber sections and uniaxial materials"). Another class is one more
// line in Materials below (and one more instantiation of every beam kernel).
inline constexpr int kFiberClasses[] = {32, 128, 256};
static_assert(kFiberClasses[2] == io::kMaxFibers && kFiberClasses[1] == io::kMaxCompositeFibers &&
              kFiberMaterials == io::kMaxFiberMaterials);
static_assert(kUniaxialMaxParam == io::kUniaxialParams && kUniaxialTypes == io::kUniaxialTypes);
template <int NF>
struct FiberSection3dEntry {
  using Material = FiberSection3d<NF>;
  static constexpr const char* name = "FiberSection3d";
  static bool matches(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::FiberSection3dData>(&m.data);
    if (!d) return false;
    const int n = static_cast<int>(d->material.size());
    for (const int c : kFiberClasses)
      if (n <= c) return c == NF;
    return false;
  }
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::FiberSection3dData>(m.data);
    if (d.materials.size() > static_cast<std::size_t>(kFiberMaterials))
      throw io::UnsupportedComponent("unsupported component: a fiber section with more than " +
                                     std::to_string(kFiberMaterials) + " uniaxial materials");
    typename Material::Params p{};
    p.numFibers = static_cast<int>(d.material.size());
    p.GJ = d.GJ;
    for (std::size_t k = 0; k < d.materials.size(); ++k) {
      p.materials[k].type = d.materials[k].type;
      for (int j = 0; j < kUniaxialMaxParam; ++j) p.materials[k].v[j] = d.materials[k].v[static_cast<std::size_t>(j)];
    }
    for (int i = 0; i < p.numFibers; ++i) {
      for (int j = 0; j < 3; ++j) p.matData[3 * i + j] = d.fibers[static_cast<std::size_t>(3 * i + j)];
      p.material[i] = d.material[static_cast<std::size_t>(i)];
    }
    if (d.centroid) Material::compute_centroid(p);
    return p;
  }
};

// `section Aggregator` (docs/design.md, "Aggregator and Parallel sections"): a base entry with
// added responses, compile-time as every section's codes. One entry per combination a model uses
// (each is one more instantiation of the beam kernels): the shears Vy and Vz, in that order, on the
// Elastic section and on the fiber classes so far; another combination is an unsupported pair.
template <class BaseEntry, SectionResponse... Codes>
struct SectionAggregatorEntry {
  using Material = SectionAggregator<typename BaseEntry::Material, Codes...>;
  static constexpr const char* name = "SectionAggregator";
  static bool matches(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::AggregatorSectionData>(&m.data);
    if (!d || !d->base || !BaseEntry::matches(*d->base)) return false;
    constexpr SectionResponse want[sizeof...(Codes)] = {Codes...};
    if (d->codes.size() != sizeof...(Codes) || d->additions.size() != sizeof...(Codes)) return false;
    for (std::size_t k = 0; k < sizeof...(Codes); ++k)
      if (position(*d, want[k]) < 0) return false;
    return true;
  }
  // Where the section names a response: the entry takes its responses in any order of the
  // command (the entry's own order decides the layout; the physics is the same).
  static int position(const io::AggregatorSectionData& d, SectionResponse code) {
    for (std::size_t k = 0; k < d.codes.size(); ++k)
      if (d.codes[k] == static_cast<std::int32_t>(code)) return static_cast<int>(k);
    return -1;
  }
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::AggregatorSectionData>(m.data);
    typename Material::Params p{};
    p.base = BaseEntry::params(*d.base);
    constexpr SectionResponse want[sizeof...(Codes)] = {Codes...};
    for (std::size_t k = 0; k < sizeof...(Codes); ++k) {
      const auto& a = d.additions[static_cast<std::size_t>(position(d, want[k]))];
      p.add[k].type = a.type;
      for (int j = 0; j < kUniaxialMaxParam; ++j) p.add[k].v[j] = a.v[static_cast<std::size_t>(j)];
    }
    return p;
  }
};

// `section Parallel` of two sections (docs/design.md, "Aggregator and Parallel sections"): one
// entry per pair of section entries a model uses (each is one more instantiation of the beam
// kernels). The command's order does not matter to the match; the entry's order is the order of
// the sum (OpenSees adds in the command's order: the last bits may differ).
template <class EntryA, class EntryB>
struct ParallelSectionEntry {
  using Material = ParallelSection<typename EntryA::Material, typename EntryB::Material>;
  static constexpr const char* name = "ParallelSection";
  // Which of the two sections is EntryA's: 0, 1, or -1 when the pair does not match.
  static int first(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::ParallelSectionData>(&m.data);
    if (!d || d->sections.size() != 2 || !d->sections[0] || !d->sections[1]) return -1;
    if (EntryA::matches(*d->sections[0]) && EntryB::matches(*d->sections[1])) return 0;
    if (EntryA::matches(*d->sections[1]) && EntryB::matches(*d->sections[0])) return 1;
    return -1;
  }
  static bool matches(const io::NDMaterial& m) { return first(m) >= 0; }
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::ParallelSectionData>(m.data);
    const auto a = static_cast<std::size_t>(first(m));
    typename Material::Params p{};
    Material::template section_params<0>(p) = EntryA::params(*d.sections[a]);
    Material::template section_params<1>(p) = EntryB::params(*d.sections[1 - a]);
    return p;
  }
};

template <int NS>
struct PressureDependMultiYieldEntry {
  using Material = PressureDependMultiYield<NS>;
  static constexpr const char* name = NS == 20 ? "PressureDependMultiYield20" : "PressureDependMultiYield40";
  static int surfaces(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::PressureDependMultiYieldData>(&m.data);
    if (!d) return -1;
    return d->noYieldSurf < 0 ? -d->noYieldSurf : d->noYieldSurf;
  }
  static bool matches(const io::NDMaterial& m);  // defined below the type list
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::PressureDependMultiYieldData>(m.data);
    if (d.nd != 3) throw io::UnsupportedComponent("unsupported component: PressureDependMultiYield nd = 2");
    PressureDependMultiYieldInput in{};
    in.rho = d.rho;
    in.refShearModul = d.refShearModul;
    in.refBulkModul = d.refBulkModul;
    in.frictionAng = d.frictionAng;
    in.peakShearStra = d.peakShearStra;
    in.refPress = d.refPress;
    in.pressDependCoe = d.pressDependCoe;
    in.phaseTransformAng = d.PTAng;
    in.contractionParam1 = d.contrac;
    in.dilationParam1 = d.dilat1;
    in.dilationParam2 = d.dilat2;
    in.liquefactionParam1 = d.liquefac1;
    in.liquefactionParam2 = d.liquefac2;
    in.liquefactionParam4 = d.liquefac3;
    in.numberOfYieldSurf = surfaces(m);
    in.gredu = d.noYieldSurf < 0 ? d.pairs.data() : nullptr;
    in.e = d.e;
    in.volLimit1 = d.cs1;
    in.volLimit2 = d.cs2;
    in.volLimit3 = d.cs3;
    in.atm = d.pa;
    in.cohesi = d.c;
    in.hv = 0.0;  // Femora never sets hv, pv (OpenSees' defaults)
    in.pv = 1.0;
    typename Material::Params p{};
    const int r = Material::setup(in, p);
    const std::string where = "/materials/nd/" + std::to_string(m.tag);
    switch (r) {
      case Material::Ok: return p;
      case Material::InvalidFrictionAngle:
        throw io::ModelError(where + ": the G/Gmax curve and refPress give sin(friction angle) outside [0, 1] "
                             "(OpenSees: \"Invalid friction angle, please modify ref. pressure or G/Gmax curve\")");
      case Material::NegativeModulus:
        throw io::ModelError(where + ": the G/Gmax curve gives a yield surface with a plastic modulus <= 0 "
                             "(OpenSees: \"has plastic modulus < 0. Please modify G/Gmax curve\")");
      case Material::TooFewPairs:
        throw io::ModelError(where + ": a user-defined backbone needs at least two (gamma, G/Gmax) pairs");
      default:
        throw io::ModelError(where + ": invalid PressureDependMultiYield parameters");
    }
  }
};

// PressureDependMultiYield02 (schema 1.22) in the same surface buckets.
template <int NS>
struct PressureDependMultiYield02Entry {
  using Material = PressureDependMultiYield02<NS>;
  static constexpr const char* name = NS == 20 ? "PressureDependMultiYield02_20" : "PressureDependMultiYield02_40";
  static int surfaces(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::PressureDependMultiYield02Data>(&m.data);
    if (!d) return -1;
    return d->noYieldSurf < 0 ? -d->noYieldSurf : d->noYieldSurf;
  }
  static bool matches(const io::NDMaterial& m) {
    const int n = surfaces(m);
    if (n < 0) return false;
    if constexpr (NS == 20) return n <= 20;
    else return n > 20 && n <= NS;
  }
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::PressureDependMultiYield02Data>(m.data);
    if (d.nd != 3) throw io::UnsupportedComponent("unsupported component: PressureDependMultiYield02 nd = 2");
    PressureDependMultiYield02Input in{};
    in.rho = d.rho;
    in.refShearModul = d.refShearModul;
    in.refBulkModul = d.refBulkModul;
    in.frictionAng = d.frictionAng;
    in.peakShearStra = d.peakShearStra;
    in.refPress = d.refPress;
    in.pressDependCoe = d.pressDependCoe;
    in.phaseTransformAng = d.PTAng;
    in.contractionParam1 = d.contrac1;
    in.contractionParam3 = d.contrac3;
    in.dilationParam1 = d.dilat1;
    in.dilationParam3 = d.dilat3;
    in.numberOfYieldSurf = surfaces(m);
    in.gredu = d.noYieldSurf < 0 ? d.pairs.data() : nullptr;
    in.contractionParam2 = d.contrac2;
    in.dilationParam2 = d.dilat2;
    in.liquefactionParam1 = d.liquefac1;
    in.liquefactionParam2 = d.liquefac2;
    in.e = d.e;
    in.volLimit1 = d.cs1;
    in.volLimit2 = d.cs2;
    in.volLimit3 = d.cs3;
    in.atm = d.pa;
    in.cohesi = d.c;
    in.hv = 0.0;  // not in the schema (OpenSees' defaults)
    in.pv = 1.0;
    typename Material::Params p{};
    const int r = Material::setup(in, p);
    const std::string where = "/materials/nd/" + std::to_string(m.tag);
    switch (r) {
      case Material::Ok: return p;
      case Material::InvalidFrictionAngle:
        throw io::ModelError(where + ": the G/Gmax curve and refPress give sin(friction angle) outside [0, 1] "
                             "(OpenSees: \"Invalid friction angle, please modify ref. pressure or G/Gmax curve\")");
      case Material::NegativeModulus:
        throw io::ModelError(where + ": the G/Gmax curve gives a yield surface with a plastic modulus <= 0 "
                             "(OpenSees: \"has plastic modulus < 0. Please modify G/Gmax curve\")");
      case Material::TooFewPairs:
        throw io::ModelError(where + ": a user-defined backbone needs at least two (gamma, G/Gmax) pairs");
      default:
        throw io::ModelError(where + ": invalid PressureDependMultiYield02 parameters");
    }
  }
};

// PressureDependMultiYield03 (schema 1.22) in the same surface buckets.
template <int NS>
struct PressureDependMultiYield03Entry {
  using Material = PressureDependMultiYield03<NS>;
  static constexpr const char* name = NS == 20 ? "PressureDependMultiYield03_20" : "PressureDependMultiYield03_40";
  static int surfaces(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::PressureDependMultiYield03Data>(&m.data);
    if (!d) return -1;
    return d->noYieldSurf < 0 ? -d->noYieldSurf : d->noYieldSurf;
  }
  static bool matches(const io::NDMaterial& m) {
    const int n = surfaces(m);
    if (n < 0) return false;
    if constexpr (NS == 20) return n <= 20;
    else return n > 20 && n <= NS;
  }
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::PressureDependMultiYield03Data>(m.data);
    if (d.nd != 3) throw io::UnsupportedComponent("unsupported component: PressureDependMultiYield03 nd = 2");
    PressureDependMultiYield03Input in{};
    in.rho = d.rho;
    in.refShearModul = d.refShearModul;
    in.refBulkModul = d.refBulkModul;
    in.frictionAng = d.frictionAng;
    in.peakShearStra = d.peakShearStra;
    in.refPress = d.refPress;
    in.pressDependCoe = d.pressDependCoe;
    in.phaseTransformAng = d.PTAng;
    in.mType = d.mType;
    in.ca = d.ca;
    in.cb = d.cb;
    in.cc = d.cc;
    in.cd = d.cd;
    in.ce = d.ce;
    in.da = d.da;
    in.db = d.db;
    in.dc = d.dc;
    in.numberOfYieldSurf = surfaces(m);
    in.gredu = d.noYieldSurf < 0 ? d.pairs.data() : nullptr;
    in.liquefactionParam1 = d.liquefac1;
    in.liquefactionParam2 = d.liquefac2;
    in.atm = d.pa;
    in.cohesi = d.c;
    typename Material::Params p{};
    const int r = Material::setup(in, p);  // keeps tangentFromUpdated = 0: the fixed tangent (docs/deviations.md)
    const std::string where = "/materials/nd/" + std::to_string(m.tag);
    switch (r) {
      case Material::Ok: return p;
      case Material::InvalidFrictionAngle:
        throw io::ModelError(where + ": the G/Gmax curve and refPress give sin(friction angle) outside [0, 1] "
                             "(OpenSees: \"Invalid friction angle, please modify ref. pressure or G/Gmax curve\")");
      case Material::NegativeModulus:
        throw io::ModelError(where + ": the G/Gmax curve gives a yield surface with a plastic modulus <= 0 "
                             "(OpenSees: \"has plastic modulus < 0. Please modify G/Gmax curve\")");
      case Material::TooFewPairs:
        throw io::ModelError(where + ": a user-defined backbone needs at least two (gamma, G/Gmax) pairs");
      default:
        throw io::ModelError(where + ": invalid PressureDependMultiYield03 parameters");
    }
  }
};

// DruckerPrager (schema 1.22): the corrected return mapping (docs/deviations.md).
struct DruckerPragerEntry {
  using Material = DruckerPrager;
  static constexpr const char* name = "DruckerPrager";
  static bool matches(const io::NDMaterial& m) { return std::holds_alternative<io::DruckerPragerData>(m.data); }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::DruckerPragerData>(m.data);
    DruckerPragerInput in{d.k, d.G, d.sigmaY, d.rho, d.rhoBar, d.Kinf, d.Ko, d.delta1, d.delta2, d.H, d.theta};
    in.massDen = d.density;
    in.atm = d.atmPressure;
    Material::Params p{};
    if (Material::setup(in, p) != Material::Ok)
      throw io::ModelError("/materials/nd/" + std::to_string(m.tag) + ": invalid DruckerPrager parameters");
    return p;
  }
};

// J2CyclicBoundingSurface (schema 1.22): OpenSees' bugs fixed (docs/deviations.md).
struct J2CyclicBoundingSurfaceEntry {
  using Material = J2CyclicBoundingSurface;
  static constexpr const char* name = "J2CyclicBoundingSurface";
  static bool matches(const io::NDMaterial& m) {
    return std::holds_alternative<io::J2CyclicBoundingSurfaceData>(m.data);
  }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::J2CyclicBoundingSurfaceData>(m.data);
    const J2CyclicBoundingSurfaceInput in{d.G, d.K, d.Su, d.Den, d.h, d.m, d.h0, d.chi, d.beta};
    Material::Params p{};
    if (Material::setup(in, p) != Material::Ok)
      throw io::ModelError("/materials/nd/" + std::to_string(m.tag) + ": invalid J2CyclicBoundingSurface parameters");
    return p;
  }
};

// ManzariDafalias (schema 1.22): OpenSees' modified Euler scheme with the elastic tangent; alpha in an elastic
// sub-step follows the yield function's stress ratio (docs/deviations.md).
struct ManzariDafaliasEntry {
  using Material = ManzariDafalias;
  static constexpr const char* name = "ManzariDafalias";
  static bool matches(const io::NDMaterial& m) { return std::holds_alternative<io::ManzariDafaliasData>(m.data); }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::ManzariDafaliasData>(m.data);
    ManzariDafaliasInput in{d.G0, d.nu,  d.e_init, d.Mc, d.c,  d.lambda_c, d.e0,    d.ksi, d.P_atm,
                            d.m,  d.h0,  d.Ch,     d.nb, d.A0, d.nd,       d.z_max, d.cz,  d.Rho};
    in.IntScheme = d.IntScheme;
    in.TanType = d.TanType;
    in.JacoType = d.JacoType;
    in.TolF = d.TolF;
    in.TolR = d.TolR;
    Material::Params p{};
    if (Material::setup(in, p) != Material::Ok)
      throw io::ModelError("/materials/nd/" + std::to_string(m.tag) + ": invalid ManzariDafalias parameters");
    return p;
  }
};

// PressureIndependMultiYield in the same surface buckets.
template <int NS>
struct PressureIndependMultiYieldEntry {
  using Material = PressureIndependMultiYield<NS>;
  static constexpr const char* name = NS == 20 ? "PressureIndependMultiYield20" : "PressureIndependMultiYield40";
  static int surfaces(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::PressureIndependMultiYieldData>(&m.data);
    if (!d) return -1;
    return d->noYieldSurf < 0 ? -d->noYieldSurf : d->noYieldSurf;
  }
  static bool matches(const io::NDMaterial& m);  // defined below the type list
  static typename Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::PressureIndependMultiYieldData>(m.data);
    if (d.nd != 3) throw io::UnsupportedComponent("unsupported component: PressureIndependMultiYield nd = 2");
    PressureIndependMultiYieldInput in{};
    in.rho = d.rho;
    in.refShearModul = d.refShearModul;
    in.refBulkModul = d.refBulkModul;
    in.cohesi = d.cohesi;
    in.peakShearStra = d.peakShearStra;
    in.frictionAng = d.frictionAng;
    in.refPress = d.refPress;
    in.pressDependCoe = d.pressDependCoe;
    in.numberOfYieldSurf = surfaces(m);
    in.gredu = d.noYieldSurf < 0 ? d.pairs.data() : nullptr;
    typename Material::Params p{};
    const int r = Material::setup(in, p);
    const std::string where = "/materials/nd/" + std::to_string(m.tag);
    switch (r) {
      case Material::Ok: return p;
      case Material::InvalidFrictionAngle:
        throw io::ModelError(where + ": the G/Gmax curve and refPress give sin(friction angle) outside [0, 1] "
                             "(OpenSees: \"Invalid friction angle, please modify ref. pressure or G/Gmax curve\")");
      case Material::NegativeModulus:
        throw io::ModelError(where + ": the G/Gmax curve gives a yield surface with a plastic modulus <= 0 "
                             "(OpenSees: \"has plastic modulus < 0. Please modify G/Gmax curve\")");
      case Material::TooFewPairs:
        throw io::ModelError(where + ": a user-defined backbone needs at least two (gamma, G/Gmax) pairs");
      default:
        throw io::ModelError(where + ": invalid PressureIndependMultiYield parameters");
    }
  }
};

// --- Elements ------------------------------------------------------------------------------
struct StdBrickEntry {
  template <class Mat>
  using Element = StdBrick<Mat>;
  static constexpr io::ElementType type = io::ElementType::StdBrick;
  static constexpr MaterialKind kind = MaterialKind::NDMaterial3D;  // checked before Element<Mat> is formed
  static constexpr const char* name = "stdBrick";
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup& g,
                                              const typename Mat::Params& mp) {
    return {mp, {g.body_force[0], g.body_force[1], g.body_force[2]}, g.lumped ? 1 : 0};
  }
};

// The tetrahedra (docs/design.md, "Tetrahedra"): the stdBrick's parameters.
struct FourNodeTetrahedronEntry {
  template <class Mat>
  using Element = FourNodeTetrahedron<Mat>;
  static constexpr io::ElementType type = io::ElementType::FourNodeTetrahedron;
  static constexpr MaterialKind kind = MaterialKind::NDMaterial3D;
  static constexpr const char* name = "FourNodeTetrahedron";
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup& g, const typename Mat::Params& mp) {
    return {mp, {g.body_force[0], g.body_force[1], g.body_force[2]}, g.lumped ? 1 : 0};
  }
};

struct TenNodeTetrahedronEntry {
  template <class Mat>
  using Element = TenNodeTetrahedron<Mat>;
  static constexpr io::ElementType type = io::ElementType::TenNodeTetrahedron;
  static constexpr MaterialKind kind = MaterialKind::NDMaterial3D;
  static constexpr const char* name = "TenNodeTetrahedron";
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup& g, const typename Mat::Params& mp) {
    return {mp, {g.body_force[0], g.body_force[1], g.body_force[2]}, g.lumped ? 1 : 0};
  }
};

struct SSPbrickEntry {
  template <class Mat>
  using Element = SSPbrick<Mat>;
  static constexpr io::ElementType type = io::ElementType::SSPbrick;
  static constexpr MaterialKind kind = MaterialKind::NDMaterial3D;
  static constexpr const char* name = "SSPbrick";
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup& g,
                                              const typename Mat::Params& mp) {
    return {mp, {g.body_force[0], g.body_force[1], g.body_force[2]}};
  }
};

// dispBeamColumn with NIP integration points (one entry per bucket; the group's point count
// picks it, accepts()). The mass per length and the rotary inertia from the density (or the
// group's mass per length) and the section's geometry (docs/design.md, "Beams").
template <int NIP>
struct DispBeam3dEntry {
  template <class Sec>
  using Element = DispBeam3d<Sec, NIP>;
  static constexpr io::ElementType type = io::ElementType::DispBeamColumn;
  static constexpr MaterialKind kind = MaterialKind::Section3d;
  static constexpr const char* name = NIP == 2   ? "dispBeamColumn2"
                                      : NIP == 3 ? "dispBeamColumn3"
                                      : NIP == 4 ? "dispBeamColumn4"
                                                 : "dispBeamColumn5";
  static bool accepts(const io::ElementGroup& g) { return g.beam.points == NIP; }
  template <class Sec>
  static typename Element<Sec>::Params params(const io::ElementGroup& g, const typename Sec::Params& sp) {
    typename Element<Sec>::Params p{};
    p.mat = sp;
    p.transf.type = g.beam.transf == 1 ? CrdTransfType::PDelta : CrdTransfType::Linear;
    for (int i = 0; i < 3; ++i) {
      p.transf.vecxz[i] = g.beam.vecxz[static_cast<std::size_t>(i)];
      p.transf.nodeIOffset[i] = g.beam.offset_i[static_cast<std::size_t>(i)];
      p.transf.nodeJOffset[i] = g.beam.offset_j[static_cast<std::size_t>(i)];
    }
    const SectionProperties sec = Sec::properties(sp);
    double rho = g.beam.density;
    if (g.beam.mass_per_length >= 0.0) rho = sec.A > 0.0 ? g.beam.mass_per_length / sec.A : 0.0;
    p.rhoA = g.beam.mass_per_length >= 0.0 ? g.beam.mass_per_length : rho * sec.A;
    p.rot[0] = rho * (sec.Iy + sec.Iz);
    p.rot[1] = rho * sec.Iy;
    p.rot[2] = rho * sec.Iz;
    p.cMass = g.beam.consistent_mass ? 1 : 0;
    return p;
  }
};

// The force-based beam (docs/design.md, "Beams: the force-based beam"): Lobatto 3 to 7 points,
// the element iteration's maxIters and tol from the group; the mass as the displacement beam's.
template <int NIP>
struct ForceBeam3dEntry {
  template <class Sec>
  using Element = ForceBeam3d<Sec, NIP>;
  static constexpr io::ElementType type = io::ElementType::ForceBeamColumn;
  static constexpr MaterialKind kind = MaterialKind::Section3d;
  static constexpr const char* name = NIP == 3   ? "forceBeamColumn3"
                                      : NIP == 4 ? "forceBeamColumn4"
                                      : NIP == 5 ? "forceBeamColumn5"
                                      : NIP == 6 ? "forceBeamColumn6"
                                                 : "forceBeamColumn7";
  static bool accepts(const io::ElementGroup& g) { return g.beam.points == NIP; }
  template <class Sec>
  static typename Element<Sec>::Params params(const io::ElementGroup& g, const typename Sec::Params& sp) {
    typename Element<Sec>::Params p{};
    const auto d = DispBeam3dEntry<2>::template params<Sec>(g, sp);  // the shared beam data
    p.mat = d.mat;
    p.transf = d.transf;
    p.rhoA = d.rhoA;
    for (int i = 0; i < 3; ++i) p.rot[i] = d.rot[i];
    p.cMass = d.cMass;
    p.maxIters = g.beam.max_iterations;
    p.tol = g.beam.tolerance;
    return p;
  }
};

// The registered entries: one line each.
// Uniform damping (docs/design.md): the material of an element in a Uniform damping region is
// wrapped, UniformDamped<Base, NF>, in the smallest filter bucket NF that holds the region's
// fit. Another material or bucket is one more line in Materials below. The multi-yield
// materials are wrapped in their 20-surface bucket only so far (each entry is one more
// instantiation of every kernel); a damped one with more surfaces is an unsupported pair.
// A region's fits: one for every group, or (per-group ratios, solid elements) the shear group's and the
// volume group's; filters() is the larger count, which picks the region's filter bucket.
struct UniformDampingFits {
  bool split = false;
  double ratio_shear = 0.0, ratio_volume = 0.0;
  UniformDampingFilters shear, volume;
  int filters() const { return shear.nFilter > volume.nFilter ? shear.nFilter : volume.nFilter; }
};
template <class BaseEntry, int NF>
struct UniformDampedEntry {
  // A soil material is wrapped as a material (its stresses are filtered), a section as a section (its resultants: beams,
  // force beams and trusses; "Uniform damping on beams and braces"); a shell filters its nodal forces ("Shells", step 7).
  static constexpr auto wrapped = [] {
    using Mat = typename BaseEntry::Material;
    if constexpr (Mat::KIND == MaterialKind::Section3d) return std::type_identity<UniformDampedSection<Mat, NF>>{};
    else if constexpr (Mat::KIND == MaterialKind::ShellSection) return std::type_identity<UniformDampedShellSection<Mat, NF>>{};
    else return std::type_identity<UniformDamped<Mat, NF>>{};
  }();
  using Material = typename decltype(wrapped)::type;
  static constexpr int filters = NF;
  static constexpr const char* name = BaseEntry::name;
  static bool matches(const io::NDMaterial& m) { return BaseEntry::matches(m); }
  static bool fitted(const io::NDMaterial& m)
    requires requires { BaseEntry::fitted(m); }
  {
    return BaseEntry::fitted(m);
  }
  // size: the element's, for an entry that is fitted to it.
  static typename Material::Params params(const io::NDMaterial& m, const io::UniformDampingRegion& r,
                                          const UniformDampingFits& fits, double size = 0.0) {
    typename Material::Params p{};
    if constexpr (requires { BaseEntry::params(m, size); }) p.mat = BaseEntry::params(m, size);
    else p.mat = BaseEntry::params(m);
    p.fl = fits.shear;
    p.eta = uniform_damping_eta(fits.ratio_shear);
    p.ta = r.activate_time;
    p.td = r.deactivate_time;
    if constexpr (requires { p.split; }) {
      if (fits.split) {
        p.split = true;
        p.flv = fits.volume;
        p.etav = uniform_damping_eta(fits.ratio_volume);
      }
    } else if (fits.split) {
      throw io::UnsupportedComponent("unsupported component: Uniform damping region \"" + r.id +
                                     "\" gives per-group ratios (ratio_volume / ratio_shear) to an element with a section "
                                     "(beams, braces, shells): their groups (axial, bending, ...) are not built yet");
    }
    return p;
  }
};
template <class M>
inline constexpr bool is_damped_entry = requires { M::filters; };

// `section ElasticMembranePlateSection` (docs/design.md, "Shells").
struct ElasticShellSectionEntry {
  using Material = ElasticShellSection;
  static constexpr const char* name = "ElasticShellSection";
  static bool matches(const io::NDMaterial& m) { return std::holds_alternative<io::ElasticShellSectionData>(m.data); }
  static Material::Params params(const io::NDMaterial& m) {
    const auto& d = std::get<io::ElasticShellSectionData>(m.data);
    return {d.E, d.nu, d.h, d.rho, d.Ep_mod};
  }
};

// `section LayeredShell` (docs/design.md, "Shells", step 6): NL the size class, the smallest that holds the layers. A concrete
// whose fracture energy belongs to a size of element is fitted to each element's own (fitted: one parameter set per size).
inline constexpr int kShellLayerClasses[] = {16, 32};
static_assert(kShellLayerClasses[1] == io::kMaxShellLayers && kLayerMaterials == io::kMaxShellLayerMaterials &&
              kLayerConcretes == io::kMaxShellConcretes && kHardeningPoints == io::kMaxConcreteLawPoints + 1);
template <int NL>
typename LayeredShellSection<NL>::Params layered_shell_params(const io::NDMaterial& m, double size) {
  const auto& d = std::get<io::LayeredShellSectionData>(m.data);
  typename LayeredShellSection<NL>::Params p{};
  int concretes = 0;
  for (std::size_t k = 0; k < d.materials.size(); ++k) {
    LayerMaterial& to = p.materials[k];
    if (const auto* e = std::get_if<io::ElasticIsotropicData>(&d.materials[k])) {
      to.type = static_cast<int>(LayerType::Elastic);
      to.E = e->E, to.nu = e->nu, to.rho = e->rho;
    } else if (const auto* b = std::get_if<io::BarLayerData>(&d.materials[k])) {
      to.type = static_cast<int>(LayerType::Rebar);
      to.rho = b->rho;
      set_bar_angle(to, b->angle);
      to.bar.type = b->steel.type;
      for (int j = 0; j < kUniaxialMaxParam; ++j) to.bar.v[j] = b->steel.v[static_cast<std::size_t>(j)];
    } else if (const auto* s = std::get_if<io::PlasticSteelData>(&d.materials[k])) {
      to.type = static_cast<int>(LayerType::Steel);
      to.E = s->E, to.nu = s->nu, to.rho = s->rho;
      to.fy = s->fy, to.Hiso = s->Hiso, to.Hkin = s->Hkin;
    } else {
      const auto& c = std::get<io::PlasticDamageConcreteData>(d.materials[k]);
      to.type = static_cast<int>(LayerType::Concrete);
      to.E = c.E, to.nu = c.nu, to.rho = c.rho;
      to.concrete = concretes;
      PlasticDamageConcrete::Params& q = p.concretes[concretes++];
      q.E = c.E, q.nu = c.nu, q.rho = c.rho, q.Kc = c.Kc, q.cdf = c.cdf;
      const auto law = [](const io::ConcreteLawData& l) { return compile::ConcreteLaw{l.strain, l.stress, l.damage}; };
      compile::set_concrete_laws(q, {law(c.tension), law(c.compression), c.lch_ref}, c.lch_ref > 0.0 ? size : 0.0);
    }
  }
  LayeredShellSection<NL>::set_layers(p, static_cast<int>(d.thickness.size()), d.thickness.data());
  for (std::size_t i = 0; i < d.material.size(); ++i) p.material[i] = d.material[i];
  return p;
}
template <int NL>
struct LayeredShellSectionEntry {
  using Material = LayeredShellSection<NL>;
  static constexpr const char* name = NL == 16 ? "LayeredShellSection16" : "LayeredShellSection32";
  static bool matches(const io::NDMaterial& m) {
    const auto* d = std::get_if<io::LayeredShellSectionData>(&m.data);
    if (!d) return false;
    for (const int c : kShellLayerClasses)
      if (static_cast<int>(d->material.size()) <= c) return c == NL;
    return false;
  }
  static bool fitted(const io::NDMaterial& m) {
    for (const auto& x : std::get<io::LayeredShellSectionData>(m.data).materials)
      if (const auto* c = std::get_if<io::PlasticDamageConcreteData>(&x); c != nullptr && c->lch_ref > 0.0) return true;
    return false;
  }
  // size: the element's crack band (0: not fitted).
  static typename Material::Params params(const io::NDMaterial& m, double size = 0.0) {
    return layered_shell_params<NL>(m, size);
  }
};

// No material: the pile-soil spring's partner (one entry; the spring's parameters are its group's).
struct NoMaterialEntry {
  using Material = NoMaterial;
  static constexpr const char* name = "None";
  static bool matches(const io::NDMaterial& m) { return std::holds_alternative<io::NoMaterialData>(m.data); }
  static Material::Params params(const io::NDMaterial&) { return {}; }
};

using Materials = TypeList<ElasticIsotropicEntry, ElasticSection3dEntry, FiberSection3dEntry<32>, FiberSection3dEntry<128>, FiberSection3dEntry<256>,
                           SectionAggregatorEntry<ElasticSection3dEntry, SectionResponse::VY, SectionResponse::VZ>,
                           SectionAggregatorEntry<FiberSection3dEntry<32>, SectionResponse::VY, SectionResponse::VZ>,
                           SectionAggregatorEntry<FiberSection3dEntry<128>, SectionResponse::VY, SectionResponse::VZ>,
                           ParallelSectionEntry<ElasticSection3dEntry, FiberSection3dEntry<32>>,
                           ParallelSectionEntry<ElasticSection3dEntry, FiberSection3dEntry<128>>,
                           PressureDependMultiYieldEntry<20>, PressureDependMultiYieldEntry<40>,
                           PressureIndependMultiYieldEntry<20>, PressureIndependMultiYieldEntry<40>,
                           PressureDependMultiYield02Entry<20>, PressureDependMultiYield02Entry<40>,
                           PressureDependMultiYield03Entry<20>, PressureDependMultiYield03Entry<40>,
                           DruckerPragerEntry, J2CyclicBoundingSurfaceEntry, ManzariDafaliasEntry,
                           UniformDampedEntry<ElasticIsotropicEntry, 8>, UniformDampedEntry<ElasticIsotropicEntry, 32>,
                           UniformDampedEntry<PressureDependMultiYieldEntry<20>, 8>,
                           UniformDampedEntry<PressureDependMultiYieldEntry<20>, 32>,
                           UniformDampedEntry<PressureIndependMultiYieldEntry<20>, 8>,
                           UniformDampedEntry<PressureIndependMultiYieldEntry<20>, 32>,
                           UniformDampedEntry<PressureDependMultiYield02Entry<20>, 8>,
                           UniformDampedEntry<PressureDependMultiYield02Entry<20>, 32>,
                           UniformDampedEntry<PressureDependMultiYield03Entry<20>, 8>,
                           UniformDampedEntry<PressureDependMultiYield03Entry<20>, 32>,
                           UniformDampedEntry<DruckerPragerEntry, 8>, UniformDampedEntry<DruckerPragerEntry, 32>,
                           UniformDampedEntry<J2CyclicBoundingSurfaceEntry, 8>,
                           UniformDampedEntry<J2CyclicBoundingSurfaceEntry, 32>,
                           UniformDampedEntry<ManzariDafaliasEntry, 8>, UniformDampedEntry<ManzariDafaliasEntry, 32>,
                           UniformDampedEntry<ElasticSection3dEntry, 8>, UniformDampedEntry<FiberSection3dEntry<32>, 8>,
                           UniformDampedEntry<FiberSection3dEntry<128>, 8>,
                           UniformDampedEntry<FiberSection3dEntry<256>, 8>, NoMaterialEntry, ElasticShellSectionEntry,
                           LayeredShellSectionEntry<16>, LayeredShellSectionEntry<32>, UniformDampedEntry<ElasticShellSectionEntry, 8>,
                           UniformDampedEntry<LayeredShellSectionEntry<16>, 8>, UniformDampedEntry<LayeredShellSectionEntry<32>, 8>>;

// The smallest bucket that holds the material's surfaces.
template <int NS>
bool PressureDependMultiYieldEntry<NS>::matches(const io::NDMaterial& m) {
  const int n = surfaces(m);
  if (n < 0) return false;
  if constexpr (NS == 20) return n <= 20;
  else return n > 20 && n <= NS;
}
template <int NS>
bool PressureIndependMultiYieldEntry<NS>::matches(const io::NDMaterial& m) {
  const int n = surfaces(m);
  if (n < 0) return false;
  if constexpr (NS == 20) return n <= 20;
  else return n > 20 && n <= NS;
}
// trussSection on nodes with NDF DOFs (docs/design.md, "Truss"): the group's node DOFs pick the
// entry. Paired with the plain sections only (takes: a truss uses the axial response, so a section
// made of sections or with added responses gains nothing and would cost its kernels).
template <int NDF>
struct TrussSection3dEntry {
  template <class Sec>
  using Element = TrussSection3d<Sec, NDF>;
  static constexpr io::ElementType type = io::ElementType::TrussSection;
  static constexpr MaterialKind kind = MaterialKind::Section3d;
  static constexpr const char* name = NDF == 3 ? "trussSection3" : "trussSection6";
  template <class Sec>
  static constexpr bool takes = !requires { Sec::NADD; } && !requires { Sec::NSEC; };
  static bool accepts(const io::ElementGroup& g) { return g.truss.node_ndf == NDF; }
  template <class Sec>
  static typename Element<Sec>::Params params(const io::ElementGroup& g, const typename Sec::Params& sp) {
    typename Element<Sec>::Params p{};
    p.mat = sp;
    p.rho = g.truss.rho;
    p.cMass = g.truss.consistent_mass ? 1 : 0;
    p.doRayleigh = g.truss.do_rayleigh ? 1 : 0;
    return p;
  }
};

// The pile-soil spring (docs/design.md, "Embedded piles", step 8): one element a pile, made by the
// compile step's setup; its parameters are the group's bytes (the setup's PileSpring Params).
template <int NN>
struct PileSpringEntry {
  template <class Mat>
  using Element = PileSpringElement<NN>;
  static bool accepts(const io::ElementGroup& g) { return g.pile_class == NN; }
  static constexpr io::ElementType type = io::ElementType::PileSpring;
  static constexpr MaterialKind kind = MaterialKind::None;
  static constexpr const char* name = "pileSpring";
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup& g, const typename Mat::Params&) {
    typename Element<Mat>::Params p{};
    if (g.element_params.size() != sizeof(p))
      throw io::ModelError("pile interface: the spring parameters of group " + g.id + " have the wrong size");
    std::memcpy(&p, g.element_params.data(), sizeof(p));
    return p;
  }
};

// PML (schema 1.20; docs/design.md, "PML"): OpenSees' `element PML` in 3D (PML3DVISCOUS), with an
// ElasticIsotropic layer only (takes), as OpenSees. alpha_0 and beta_0 from m, R and Cp unless given.
struct Pml3dEntry {
  template <class Mat>
  using Element = Pml3d;
  static constexpr io::ElementType type = io::ElementType::PML;
  static constexpr MaterialKind kind = MaterialKind::NDMaterial3D;
  static constexpr const char* name = "PML";
  template <class Mat>
  static constexpr bool takes = std::is_same_v<Mat, ElasticIsotropic>;
  template <class Mat>
  static Pml3d::Params params(const io::ElementGroup& g, const typename Mat::Params& mp) {
    Pml3d::Params p{};
    p.mat = mp;
    const auto& pm = g.pml;
    p.PML_L = pm.thickness;
    p.meshType = pm.mesh_type;
    for (int i = 0; i < 6; ++i) p.mesh[i] = pm.mesh_parameters[static_cast<std::size_t>(i)];
    p.m = pm.m;
    if (pm.alpha_beta) {
      p.alpha0 = pm.alpha0;
      p.beta0 = pm.beta0;
    } else {
      const double Cp = pm.Cp > 0.0 ? pm.Cp : Pml3d::p_wave_speed(mp);
      Pml3d::alpha_beta(pm.thickness, pm.m, pm.R, Cp, p.alpha0, p.beta0);
    }
    p.gamma = pm.newmark[0];
    p.beta = pm.newmark[1];
    p.eta = pm.newmark[2];
    p.keisi = pm.newmark[3];
    return p;
  }
};

// EmbeddedNodeContact (schema 1.21; OpenSees pull request #1828): an embedded node against its host
// tetrahedron, with the material without data the reader adds. The group gives Kn, Kt, mu and the
// integration; each element's normal enters its parameter set (compile/batches.cpp).
struct EmbeddedNodeContactEntry {
  template <class Mat>
  using Element = EmbeddedNodeContact;
  static constexpr io::ElementType type = io::ElementType::EmbeddedNodeContact;
  static constexpr MaterialKind kind = MaterialKind::None;
  static constexpr const char* name = "EmbeddedNodeContact";
  template <class Mat>
  static EmbeddedNodeContact::Params params(const io::ElementGroup& g, const typename Mat::Params&) {
    EmbeddedNodeContact::Params p{};
    p.Kn = g.contact.Kn;
    p.Kt = g.contact.Kt;
    p.mu = g.contact.mu;
    p.use_implex = g.contact.int_type;
    return p;
  }
};

// Cables and links on nodes with NDF DOFs (docs/design.md, "Cables, links and yielding steel"), with the material without data.
// A cable's tension in the model's geometry enters its parameter set (compile/batches.cpp).
template <int NDF>
struct Cable3dEntry {
  template <class Mat>
  using Element = Cable3d<NDF>;
  static constexpr io::ElementType type = io::ElementType::Cable;
  static constexpr MaterialKind kind = MaterialKind::None;
  static constexpr const char* name = NDF == 3 ? "Cable3" : "Cable6";
  static bool accepts(const io::ElementGroup& g) { return g.cable.node_ndf == NDF; }
  template <class Mat>
  static typename Cable3d<NDF>::Params params(const io::ElementGroup& g, const typename Mat::Params&) {
    typename Cable3d<NDF>::Params p{};
    p.EA = g.cable.EA;
    p.rho = g.cable.rho;
    p.compression = g.cable.compression ? 1 : 0;
    return p;
  }
};
template <int NDF>
struct Link3dEntry {
  template <class Mat>
  using Element = Link3d<NDF>;
  static constexpr io::ElementType type = io::ElementType::Link;
  static constexpr MaterialKind kind = MaterialKind::None;
  static constexpr const char* name = NDF == 3 ? "Link3" : "Link6";
  static bool accepts(const io::ElementGroup& g) { return g.link.node_ndf == NDF; }
  template <class Mat>
  static typename Link3d<NDF>::Params params(const io::ElementGroup& g, const typename Mat::Params&) {
    typename Link3d<NDF>::Params p{};
    const auto T = io::link_axes(g);
    for (int i = 0; i < 9; ++i) p.T[i / 3][i % 3] = T[static_cast<std::size_t>(i)];
    p.position = g.link.position;
    p.springs = static_cast<int>(g.link.directions.size());
    if (p.springs > Link3d<NDF>::MAX_SPRINGS || g.link.laws.size() != g.link.directions.size())
      throw io::ModelError("link group " + g.id + ": one law per direction, at most " + std::to_string(NDF));
    for (int s = 0; s < p.springs; ++s) {
      const auto i = static_cast<std::size_t>(s);
      p.direction[s] = g.link.directions[i];
      p.law[s].type = g.link.laws[i].type;
      for (int j = 0; j < kUniaxialMaxParam; ++j) p.law[s].v[j] = g.link.laws[i].v[static_cast<std::size_t>(j)];
    }
    return p;
  }
};

// The shells (OpenSees' ASDShellQ4 and ASDShellT3; docs/design.md, "Shells").
template <template <class> class Shell, io::ElementType Type>
struct ShellEntry {
  template <class Sec>
  using Element = Shell<Sec>;
  static constexpr io::ElementType type = Type;
  static constexpr MaterialKind kind = MaterialKind::ShellSection;
  static constexpr const char* name = Type == io::ElementType::FourNodeShell ? "FourNodeShell" : "ThreeNodeShell";
  template <class Sec>
  static typename Element<Sec>::Params params(const io::ElementGroup& g, const typename Sec::Params& sp) {
    typename Element<Sec>::Params p{};
    p.mat = sp;
    for (int i = 0; i < 3; ++i) p.axis[i] = g.shell.axis[static_cast<std::size_t>(i)];
    return p;
  }
};

using Elements = TypeList<StdBrickEntry, SSPbrickEntry, DispBeam3dEntry<2>, DispBeam3dEntry<3>, DispBeam3dEntry<4>,
                          DispBeam3dEntry<5>, ForceBeam3dEntry<3>, ForceBeam3dEntry<4>, ForceBeam3dEntry<5>,
                          ForceBeam3dEntry<6>, ForceBeam3dEntry<7>, TrussSection3dEntry<3>, TrussSection3dEntry<6>, PileSpringEntry<16>,
                          PileSpringEntry<32>, PileSpringEntry<64>, Pml3dEntry,
                          EmbeddedNodeContactEntry, FourNodeTetrahedronEntry, TenNodeTetrahedronEntry,
                          ShellEntry<FourNodeShell, io::ElementType::FourNodeShell>,
                          ShellEntry<ThreeNodeShell, io::ElementType::ThreeNodeShell>, Cable3dEntry<3>, Cable3dEntry<6>,
                          Link3dEntry<3>, Link3dEntry<6>>;

// Whether an element entry is paired with a material entry at all (an entry may narrow its
// materials with `takes`; every other pair of matching kinds is formed).
template <class E, class M>
constexpr bool entry_takes() {
  if constexpr (requires { E::template takes<typename M::Material>; }) return E::template takes<typename M::Material>;
  else return true;
}

// --- Dispatch ------------------------------------------------------------------------------
// Pair index: element entry index * number of materials + material entry index.
template <class L>
struct Size;
template <class... T>
struct Size<TypeList<T...>> {
  static constexpr int value = sizeof...(T);
};
inline constexpr int num_materials = Size<Materials>::value;
inline constexpr int num_elements = Size<Elements>::value;

// Calls f.template operator()<ElementEntry, MaterialEntry, pair index>() for every
// registered pair whose material kinds match.
template <class F, class E, class... Ms, std::size_t... I>
void for_materials(F& f, int e_index, TypeList<Ms...>, std::index_sequence<I...>) {
  (
      [&] {
        using M = Ms;
        // The kinds first: an element is never formed with a material of another kind.
        if constexpr (E::kind == M::Material::KIND && entry_takes<E, M>()) {
          if constexpr (CompatiblePair<typename E::template Element<typename M::Material>, typename M::Material>)
            f.template operator()<E, M>(e_index * num_materials + static_cast<int>(I));
        }
      }(),
      ...);
}
template <class F, class... Es, std::size_t... I>
void for_elements(F& f, TypeList<Es...>, std::index_sequence<I...>) {
  (for_materials<F, Es>(f, static_cast<int>(I), Materials{},
                        std::make_index_sequence<num_materials>{}),
   ...);
}
template <class F>
void for_each_pair(F&& f) {
  for_elements(f, Elements{}, std::make_index_sequence<num_elements>{});
}

// The pair index of (element type, material), or -1 if no registered pair matches. filters:
// 0 for an element without Uniform damping; else the region's fitted filter count, which
// picks the smallest damped bucket that holds it.
inline int pair_index(const io::ElementGroup& g, const io::NDMaterial& m, int filters = 0) {
  int found = -1, bucket = 1 << 30;
  for_each_pair([&]<class E, class M>(int index) {
    if (E::type != g.type || !M::matches(m)) return;
    if constexpr (requires { E::accepts(g); }) {
      if (!E::accepts(g)) return;
    }
    if constexpr (is_damped_entry<M>) {
      if (filters > 0 && filters <= M::filters && M::filters < bucket) {
        found = index;
        bucket = M::filters;
      }
    } else {
      if (filters == 0) found = index;
    }
  });
  return found;
}

// The filters of a Uniform damping region at a ratio (the region's own by default): FemoraX's fit
// (the default) or OpenSees'. A ratio of 0 has no filters (no damping in that group).
inline UniformDampingFilters uniform_damping_filters(const io::UniformDampingRegion& r, double ratio) {
  UniformDampingFilters fl;
  if (ratio == 0.0) return fl;
  const bool ok = r.fit == "opensees" ? uniform_damping_fit(r.freq1, r.freq2, 0.05, fl)
                                      : uniform_damping_fit_femorax(ratio, r.freq1, r.freq2, 0.05, fl);
  if (!ok) {
    throw io::ModelError("Uniform damping region \"" + r.id + "\": no filter fit within " +
                         std::to_string(kUniformDampingMaxFilters) + " filters for the band " + std::to_string(r.freq1) +
                         "-" + std::to_string(r.freq2) + " Hz" +
                         (r.fit == "opensees" ? std::string()
                                              : " at the ratio " + std::to_string(ratio) +
                                                    " with fit = \"femorax\" (no weights give the ratio over the band "
                                                    "with a positive stiffness; lower the ratio, narrow the band, or use "
                                                    "fit = \"opensees\")"));
  }
  return fl;
}
inline UniformDampingFilters uniform_damping_filters(const io::UniformDampingRegion& r) {
  return uniform_damping_filters(r, r.ratio);
}

inline UniformDampingFits uniform_damping_fits(const io::UniformDampingRegion& r) {
  UniformDampingFits f;
  f.split = r.ratio_volume.has_value() || r.ratio_shear.has_value();
  f.ratio_shear = r.ratio_shear.value_or(r.ratio);
  f.shear = uniform_damping_filters(r, f.ratio_shear);
  if (f.split) {
    f.ratio_volume = r.ratio_volume.value_or(r.ratio);
    f.volume = uniform_damping_filters(r, f.ratio_volume);
  }
  return f;
}

// Typed element parameters stored as bytes in a parameter set (Params are trivially
// copyable by contract), so the compile step's batches stay generic.
struct ParamBlob {
  std::vector<unsigned char> bytes;
  template <class P>
  static ParamBlob of(const P& p) {
    static_assert(std::is_trivially_copyable_v<P>);
    ParamBlob b;
    b.bytes.resize(sizeof(P));
    std::memcpy(b.bytes.data(), &p, sizeof(P));
    return b;
  }
  template <class P>
  P as() const {
    static_assert(std::is_trivially_copyable_v<P>);
    P p;
    std::memcpy(&p, bytes.data(), sizeof(P));
    return p;
  }
};

}  // namespace femorax::registry
