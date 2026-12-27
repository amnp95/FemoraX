#include "io/support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <map>
#include <unordered_map>
#include <variant>
#include <vector>

#include "io/h5.hpp"

namespace femorax::io {

namespace {

constexpr const char* kOpenSeesHint = " Run this model with the OpenSees backend.";

[[noreturn]] void unsupported(const std::string& msg) {
  throw UnsupportedComponent("unsupported component: " + msg + "." + kOpenSeesHint);
}

// Cable groups (docs/design.md, "Cables, links and yielding steel").
void check_cables(const ElementGroup& g) {
  const std::string where = "cable group " + g.id;
  const auto& c = g.cable;
  if (c.node_ndf != 3 && c.node_ndf != 6) throw ModelError(where + ": its nodes must have 3 or 6 DOFs");
  if (!(c.EA > 0.0) || !std::isfinite(c.EA)) throw ModelError(where + ": EA must be positive");
  // The stable step takes the cable's own mass; without it a node that other elements give mass would look fixed to it.
  if (!(c.rho > 0.0) || !std::isfinite(c.rho)) throw ModelError(where + ": rho, the mass per length, must be positive");
  if (c.tension.size() > 1 && c.tension.size() != g.size()) throw ModelError(where + ": one tension, or one per element");
  for (const double t : c.tension)
    if (!std::isfinite(t) || !(c.EA + t > 0.0))
      throw ModelError(where + ": a tension of " + std::to_string(t) + " leaves it without stiffness (EA + tension must be positive)");
}

// Link groups. The laws a link takes are at their stiffest when untouched, which the stable step of explicit stages rests on;
// materials that open and close (ENT, the concretes) also gain energy at each closing.
void check_links(const Model& m, const ElementGroup& g) {
  const std::string where = "link group " + g.id;
  const auto& l = g.link;
  if (l.node_ndf != 3 && l.node_ndf != 6) throw ModelError(where + ": its nodes must have 3 or 6 DOFs");
  const auto T = link_axes(g);
  if (l.directions.empty() || l.directions.size() != l.laws.size()) throw ModelError(where + ": one law per direction");
  if (!(l.position >= 0.0 && l.position <= 1.0)) throw ModelError(where + ": position must be between 0 and 1");
  bool translates[3] = {}, seen[6] = {};
  for (const auto d : l.directions) {
    if (d < 0 || d >= l.node_ndf || seen[d])
      throw ModelError(where + ": direction " + std::to_string(d + 1) + " is given twice or is not one of its nodes'");
    seen[d] = true;
    if (d < 3) translates[d] = true;
  }
  for (const auto& u : l.laws) {
    if (u.type != 0 && u.type != 1 && u.type != 3 && u.type != 5 && u.type != 7)
      unsupported(where + " with a uniaxial material that is not Elastic, ElasticPP, Steel01, Steel02 or Hardening");
    if (u.type == 0 && u.v[0] != u.v[1]) unsupported(where + " with an Elastic material of another modulus in compression");
  }
  if (l.node_ndf == 6) return;
  // Nodes without rotations cannot balance the moment of a force across the line between them.
  std::unordered_map<Tag, std::size_t> row;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) row[m.nodes.tags[i]] = i;
  for (std::size_t e = 0; e < g.size(); ++e) {
    double d[3], n = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      d[i] = m.nodes.coords[3 * row.at(g.connectivity[2 * e + 1]) + i] - m.nodes.coords[3 * row.at(g.connectivity[2 * e]) + i];
      n += d[i] * d[i];
    }
    for (std::size_t a = 0; a < 3; ++a) {
      if (!translates[a] || n == 0.0) continue;
      double along = 0.0;
      for (std::size_t i = 0; i < 3; ++i) along += T[3 * a + i] * d[i];
      if (std::fabs(along) < (1.0 - 1e-9) * std::sqrt(n))
        throw ModelError(where + ": element " + std::to_string(g.tags[e]) + " has a spring across the line between its nodes, which "
                         "have no rotations to balance it: put the nodes at one place, or use nodes with 6 DOFs");
    }
  }
}

// What a step is, when contacts solved in the step (docs/design.md) cannot run in it; null when they can.
const char* without_solved_contacts(const ProcessStep& s) {
  if (const auto* p = std::get_if<StaticStep>(&s.step))
    return p->solution == StaticSolution::Krylov ? "a static step solved by Newton" : nullptr;
  if (const auto* d = std::get_if<DynamicStep>(&s.step))
    return d->scheme == DynamicScheme::Implicit ? "an implicit dynamic step" : nullptr;
  const auto* a = std::get_if<AnalysisStep>(&s.step);
  if (!a || a->integrator == Integrator::ExplicitDifference) return nullptr;
  if (a->integrator == Integrator::CentralDifference) return "an explicit stage with CentralDifference";
  if (a->integrator == Integrator::LoadControl) return a->solution == StaticSolution::Relaxation ? nullptr : "a static stage solved by Newton";
  return "an implicit stage";
}
}  // namespace

void check_supported(const Model& m, const Capabilities& caps) {
  // Pile-soil interfaces (schema 1.12): OpenSees' EmbeddedBeamInterfaceP in exact form, set up by run_model
  // (FemoraX's measured spring instead with caps.pile_spring, a developer option). Its own refusals (a pile in no
  // brick, a beam of another type) come from the setup.
  (void)caps;
  // Embedded nodes (schema 1.2): the host is an 8-node brick so far (or four corners).
  if (!m.embedded_nodes.empty()) {
    std::unordered_map<Tag, ElementType> type_of;
    for (const auto& g : m.elements)
      for (const auto t : g.tags) type_of[t] = g.type;
    for (const auto& e : m.embedded_nodes) {
      if (e.host == -1) continue;
      const auto it = type_of.find(e.host);
      if (it != type_of.end() && it->second != ElementType::StdBrick && it->second != ElementType::SSPbrick)
        unsupported("embedded node " + std::to_string(e.node) + " in element " + std::to_string(e.host) + " (" +
                    to_string(it->second) + "): the host must be an 8-node brick (stdBrick, SSPbrick) so far");
    }
  }
  for (const auto& s : m.time_series) {
    if (!s.dt && (s.use_last || s.prepend_zero)) {
      unsupported("Path time series " + std::to_string(s.tag) + " with a time array and " +
                  (s.use_last ? "use_last" : "prepend_zero") + ": OpenSees (PathTimeSeries) silently " +
                  "ignores that flag for -time/-fileTime series, so the two programs would differ. Remove " +
                  "the flag, or give the series a uniform dt");
    }
  }
  for (const auto& r : m.recorders) {
    if (const auto* n = std::get_if<NodeRecorder>(&r.data); n && !n->time_series.empty()) {
      unsupported("Node recorder " + r.name + " with -timeSeries (absolute response) is not available yet");
    }
  }
  // Uniform damping (docs/design.md, "Frequency-independent damping").
  for (const auto& r : m.uniform) {
    const std::string where = "/damping/uniform/" + r.id;
    if (!caps.uniform_damping) unsupported("Uniform damping (" + where + ") is not available yet");
    if (r.factor_series) {
      unsupported("Uniform damping with a time-series factor (-fact, " + where +
                  ") is not available yet; remove the factor or use activate_time / deactivate_time");
    }
  }
  if (!m.uniform.empty()) {
    // The multi-yield materials are wrapped in their 20-surface bucket only (compile/registry.hpp).
    // Sections have a tag space of their own: by (section?, tag).
    std::map<std::pair<bool, std::int32_t>, const NDMaterial*> material_of_tag;
    for (const auto& mat : m.materials) material_of_tag[{is_section(mat), mat.tag}] = &mat;
    std::unordered_map<Tag, const NDMaterial*> material_of_element;
    for (const auto& g : m.elements)
      for (const auto e : g.tags) material_of_element[e] = material_of_tag.at({uses_section(g.type), g.material});
    for (const auto& r : m.uniform)
      for (const auto e : r.elements) {
        const NDMaterial& mat = *material_of_element.at(e);
        if (std::holds_alternative<NoMaterialData>(mat.data))
          unsupported("Uniform damping (/damping/uniform/" + r.id + ") on element " + std::to_string(e) + ", a cable, a link or a "
                      "contact: they have none so far; leave them out of the region");
        if ((r.ratio_volume || r.ratio_shear) && is_section(mat)) {
          unsupported("Uniform damping (/damping/uniform/" + r.id + ") with per-group ratios (ratio_volume / "
                      "ratio_shear) on a beam, brace or shell (element " + std::to_string(e) + "): the groups of beams "
                      "(axial, bending, torsion) and shells (membrane, bending, transverse shear) are not built yet");
        }
        // Beams and braces: the damped sections are the Elastic and the Fiber section
        // (compile/registry.hpp; docs/design.md, "Uniform damping on beams and braces").
        if (std::holds_alternative<AggregatorSectionData>(mat.data) ||
            std::holds_alternative<ParallelSectionData>(mat.data)) {
          unsupported("Uniform damping (/damping/uniform/" + r.id + ") on an element with an Aggregator or a " +
                      "Parallel section (section " + std::to_string(mat.tag) + ", element " + std::to_string(e) +
                      "): damped sections are the Elastic and the Fiber section so far");
        }
        int surfaces = 0;
        if (const auto* d = std::get_if<PressureDependMultiYieldData>(&mat.data)) surfaces = d->noYieldSurf;
        if (const auto* d = std::get_if<PressureIndependMultiYieldData>(&mat.data)) surfaces = d->noYieldSurf;
        if (std::abs(surfaces) > 20) {
          unsupported("Uniform damping (/damping/uniform/" + r.id + ") on " + material_type_name(mat) +
                      " with " + std::to_string(std::abs(surfaces)) + " yield surfaces (material " +
                      std::to_string(mat.tag) + "): damped multi-yield materials are built for at most 20 " +
                      "surfaces so far");
        }
      }
  }
  // Element loads on beams (docs/design.md, "Element loads on beams"): at most kLoadPatterns
  // patterns with element loads, an element's loads from one pattern, one point load per element.
  {
    constexpr int kLoadPatterns = 4;  // physics/contracts.hpp, kLoadSlots
    int with_loads = 0;
    std::unordered_map<Tag, std::int32_t> pattern_of, points;
    for (const auto& p : m.plain_patterns) {
      if (p.element_loads.empty()) continue;
      if (++with_loads > kLoadPatterns)
        unsupported("more than " + std::to_string(kLoadPatterns) + " Plain patterns with element loads (pattern " +
                    std::to_string(p.tag) + "); put the element loads in fewer patterns");
      for (const auto& l : p.element_loads)
        for (const auto e : l.elements) {
          const auto [it, fresh] = pattern_of.emplace(e, p.tag);
          if (!fresh && it->second != p.tag)
            unsupported("element " + std::to_string(e) + " has element loads from the patterns " +
                        std::to_string(it->second) + " and " + std::to_string(p.tag) +
                        ": one pattern per element so far");
          if (l.point && ++points[e] > 1)
            unsupported("element " + std::to_string(e) + " has more than one beamPoint load (pattern " +
                        std::to_string(p.tag) + "): one point load per element so far");
        }
    }
  }
  for (const auto& p : m.drm_patterns) {
    const std::string where = "/patterns/" + std::to_string(p.tag);
    if (!caps.h5drm) unsupported("the H5DRM pattern (" + where + ") is not available yet (milestone 4)");
    if (p.factor != 1.0) {
      unsupported("H5DRM factor " + std::to_string(p.factor) + " (" + where +
                  "): OpenSees stores the factor but never applies it (H5DRMLoadPattern), so a factor other "
                  "than 1 would make the two programs differ. Scale the DRM file instead");
    }
  }
  for (const auto& mat : m.materials) {
    if (const auto* fs = std::get_if<FiberSection3dData>(&mat.data)) {
      const std::string where = "fiber section " + std::to_string(mat.tag);
      if (fs->material.empty() || fs->fibers.size() != 3 * fs->material.size())
        unsupported(where + " has no fibers, or its fiber table and material indices differ in length");
      if (fs->material.size() > static_cast<std::size_t>(kMaxFibers))
        unsupported(where + " has " + std::to_string(fs->material.size()) + " fibers: at most " +
                    std::to_string(kMaxFibers) + " per section are supported (use fewer fibers, or the OpenSees backend)");
      if (fs->materials.size() > static_cast<std::size_t>(kMaxFiberMaterials))
        unsupported(where + " uses " + std::to_string(fs->materials.size()) + " uniaxial materials: at most " +
                    std::to_string(kMaxFiberMaterials) + " per section are supported");
      for (const auto k : fs->material)
        if (k < 0 || static_cast<std::size_t>(k) >= fs->materials.size())
          unsupported(where + " names a uniaxial material it does not hold");
      for (const auto& u : fs->materials)
        if (u.type < 0 || u.type >= kUniaxialTypes)
          unsupported(where + " has a uniaxial material of an unknown type");
    }
    if (const auto* ls = std::get_if<LayeredShellSectionData>(&mat.data)) {
      const std::string where = "layered shell section " + std::to_string(mat.tag);
      const auto at_most = [&](std::size_t n, int most, const char* what) {
        if (n > static_cast<std::size_t>(most))
          unsupported(where + " has " + std::to_string(n) + " " + what + ": at most " + std::to_string(most) + " are supported");
      };
      if (ls->material.empty() || ls->material.size() != ls->thickness.size())
        unsupported(where + " has no layers, or its thicknesses and material indices differ in length");
      at_most(ls->material.size(), kMaxShellLayers, "layers");
      at_most(ls->materials.size(), kMaxShellLayerMaterials, "materials");
      std::size_t concretes = 0;
      for (const auto& x : ls->materials) {
        concretes += std::holds_alternative<PlasticDamageConcreteData>(x) ? 1 : 0;
        if (const auto* bar = std::get_if<BarLayerData>(&x); bar && (bar->steel.type < 0 || bar->steel.type >= kUniaxialTypes))
          unsupported(where + " has a uniaxial material of an unknown type");
      }
      at_most(concretes, kMaxShellConcretes, "concretes");
      for (const auto k : ls->material)
        if (k < 0 || static_cast<std::size_t>(k) >= ls->materials.size())
          unsupported(where + " names a material it does not hold");
    }
    // Aggregator and Parallel sections (schema 1.6): what the build has kernels for
    // (docs/design.md, "Aggregator and Parallel sections").
    if (const auto* ag = std::get_if<AggregatorSectionData>(&mat.data)) {
      const std::string where = "section Aggregator " + std::to_string(mat.tag);
      const auto* fb = ag->base ? std::get_if<FiberSection3dData>(&ag->base->data) : nullptr;
      if (!ag->base || !(std::holds_alternative<ElasticSection3dData>(ag->base->data) || fb))
        unsupported(where + ": its base section must be an Elastic or a Fiber section");
      if (fb && fb->material.size() > static_cast<std::size_t>(kMaxCompositeFibers))
        unsupported(where + ": its Fiber base section has " + std::to_string(fb->material.size()) +
                    " fibers: at most " + std::to_string(kMaxCompositeFibers) + " are supported inside an Aggregator");
      if (fb && fb->materials.size() > static_cast<std::size_t>(kMaxFiberMaterials))
        unsupported(where + ": its Fiber base section uses " + std::to_string(fb->materials.size()) +
                    " uniaxial materials: at most " + std::to_string(kMaxFiberMaterials) + " per section are supported");
      const bool vy = std::find(ag->codes.begin(), ag->codes.end(), 3) != ag->codes.end();
      const bool vz = std::find(ag->codes.begin(), ag->codes.end(), 5) != ag->codes.end();
      if (ag->codes.size() != 2 || !vy || !vz)
        unsupported(where + ": the added responses must be Vy and Vz, both (another combination is not available "
                            "yet; an elastic material with a large stiffness makes a direction rigid in shear)");
      for (const auto& u : ag->additions) {
        if (u.type < 0 || u.type >= kUniaxialTypes) unsupported(where + " has a uniaxial material of an unknown type");
        // OpenSees calls an addition's setTrialStrain, a fiber's setTrial: they differ for Concrete01.
        if (u.type == 4) unsupported(where + ": Concrete01 as an added response is not supported");
      }
    }
    if (const auto* par = std::get_if<ParallelSectionData>(&mat.data)) {
      const std::string where = "section Parallel " + std::to_string(mat.tag);
      int elastic = 0, fiber = 0;
      for (const auto& part : par->sections) {
        if (!part) continue;
        elastic += std::holds_alternative<ElasticSection3dData>(part->data);
        if (const auto* fb = std::get_if<FiberSection3dData>(&part->data)) {
          ++fiber;
          if (fb->material.size() > static_cast<std::size_t>(kMaxCompositeFibers) ||
              fb->materials.size() > static_cast<std::size_t>(kMaxFiberMaterials))
            unsupported(where + ": its Fiber section has more than " + std::to_string(kMaxCompositeFibers) + " fibers or " +
                        std::to_string(kMaxFiberMaterials) + " uniaxial materials");
        }
      }
      if (par->sections.size() != 2 || elastic != 1 || fiber != 1)
        unsupported(where + ": only an Elastic section acting with a Fiber section is available so far");
    }
    const bool pdmy = std::holds_alternative<PressureDependMultiYieldData>(mat.data);
    const bool pimy = std::holds_alternative<PressureIndependMultiYieldData>(mat.data);
    if ((pdmy && !caps.pressure_depend_multi_yield) || (pimy && !caps.pressure_independ_multi_yield)) {
      unsupported(std::string("nD material ") + material_type_name(mat) + " (/materials/nd/" +
                  std::to_string(mat.tag) + ") is not available yet (milestone 2)");
    }
    if ((std::holds_alternative<DruckerPragerData>(mat.data) && !caps.drucker_prager) ||
        (std::holds_alternative<J2CyclicBoundingSurfaceData>(mat.data) && !caps.j2_cyclic_bounding_surface) ||
        (std::holds_alternative<PressureDependMultiYield02Data>(mat.data) && !caps.pressure_depend_multi_yield02) ||
        (std::holds_alternative<PressureDependMultiYield03Data>(mat.data) && !caps.pressure_depend_multi_yield03) ||
        (std::holds_alternative<ManzariDafaliasData>(mat.data) && !caps.manzari_dafalias)) {
      unsupported(std::string("nD material ") + material_type_name(mat) + " (/materials/nd/" +
                  std::to_string(mat.tag) + ") is not available in this build yet");
    }
  }
  // PressureIndependMultiYield: nothing that reads its initial tangent after the switch to
  // the plastic stage, which OpenSees scales per point (docs/deviations.md): betaKinit
  // damping on its elements and ModifiedNewton -initial. (The schema keeps the number of
  // surfaces below 40, within FemoraX's buckets.)
  std::vector<std::int32_t> pimy_tags;
  for (const auto& mat : m.materials)
    if (std::holds_alternative<PressureIndependMultiYieldData>(mat.data)) pimy_tags.push_back(mat.tag);
  if (!pimy_tags.empty()) {
    std::vector<std::int32_t> pimy_elements;
    for (const auto& g : m.elements)
      if (std::find(pimy_tags.begin(), pimy_tags.end(), g.material) != pimy_tags.end())
        pimy_elements.insert(pimy_elements.end(), g.tags.begin(), g.tags.end());
    std::sort(pimy_elements.begin(), pimy_elements.end());
    for (const auto& r : m.rayleigh) {
      if (r.betaKinit == 0.0) continue;
      for (const auto e : r.elements)
        if (std::binary_search(pimy_elements.begin(), pimy_elements.end(), e)) {
          unsupported("betaKinit damping on PressureIndependMultiYield elements (element " + std::to_string(e) +
                      "): OpenSees scales that material's initial tangent per point at the switch to the "
                      "plastic stage, and FemoraX does not keep it");
        }
    }
    for (const auto& s : m.process) {
      const auto* a = std::get_if<AnalysisStep>(&s.step);
      if (a && a->algorithm == Algorithm::ModifiedNewton && a->modified_newton_initial) {
        unsupported("ModifiedNewton -initial (/process/" + s.id +
                    ") with PressureIndependMultiYield: OpenSees scales that material's initial tangent per "
                    "point at the switch to the plastic stage, and FemoraX does not keep it");
      }
    }
  }
  for (const auto& r : m.recorders) {
    if (const auto* v = std::get_if<VtkhdfRecorder>(&r.data); v && !caps.vtkhdf_element_responses) {
      for (const auto& resp : v->responses)
        if (resp == "stress3D6" || resp == "strain3D6") {
          unsupported("VTKHDF response \"" + resp + "\" (/recorders/" + r.name + ") is not available yet (milestone 2)");
        }
    }
  }
  for (const auto& g : m.elements) {
    if (std::find(caps.elements.begin(), caps.elements.end(), g.type) == caps.elements.end()) {
      unsupported(std::string("element type \"") + to_string(g.type) + "\" (/elements/" + g.id +
                  ") is not available in this build");
    }
    if (g.type == ElementType::DispBeamColumn) {
      if (g.beam.transf == 2)
        unsupported("the Corotational transformation (element group " + g.id +
                    "): not available yet (Linear and PDelta are)");
      if (g.beam.points < 2 || g.beam.points > 5)
        unsupported("dispBeamColumn with " + std::to_string(g.beam.points) + " integration points (element group " +
                    g.id + "): 2 to 5 are supported; for more accuracy use more elements");
    }
    if (g.type == ElementType::TrussSection) {
      if (g.truss.node_ndf != 3 && g.truss.node_ndf != 6)
        unsupported("trussSection on nodes with " + std::to_string(g.truss.node_ndf) + " DOFs (element group " + g.id +
                    "): 3 or 6 are supported");
      for (const auto& mat : m.materials)
        if (is_section(mat) && mat.tag == g.material &&
            !(std::holds_alternative<ElasticSection3dData>(mat.data) || std::holds_alternative<FiberSection3dData>(mat.data)))
          unsupported("trussSection with section " + std::to_string(g.material) + " (element group " + g.id +
                      "): an Elastic or a Fiber section is supported (a truss uses the axial response only)");
    }
    if (g.type == ElementType::Cable) check_cables(g);
    if (g.type == ElementType::Link) check_links(m, g);
    if (uses_section(g.type))
      for (const auto& mat : m.materials)
        if (is_section(mat) && mat.tag == g.material &&
            is_shell(g.type) != is_shell_section(mat))
          unsupported(std::string(to_string(g.type)) + " with section " + std::to_string(g.material) + " (" +
                      material_type_name(mat) + ", element group " + g.id + "): " +
                      (is_shell(g.type) ? "shells take an ElasticMembranePlate or a LayeredShell section"
                                        : "a shell section belongs to shells"));
    if (g.type == ElementType::PML) {
      for (const auto& mat : m.materials)
        if (!is_section(mat) && mat.tag == g.material && !std::holds_alternative<ElasticIsotropicData>(mat.data))
          unsupported("PML with material " + std::to_string(g.material) + " (" + material_type_name(mat) +
                      ", element group " + g.id + "): a PML layer is linear; ElasticIsotropic is supported, as in "
                      "OpenSees");
    }
    if (g.type == ElementType::ForceBeamColumn) {
      if (g.beam.transf == 2)
        unsupported("the Corotational transformation (element group " + g.id +
                    "): not available yet (Linear and PDelta are)");
      if (g.beam.points < 3 || g.beam.points > 7)
        unsupported("forceBeamColumn with " + std::to_string(g.beam.points) + " integration points (element group " +
                    g.id + "): 3 to 7 Lobatto points are supported");
    }
  }

  // Explicit stages use every element's lumped mass, also where the model asks for a consistent one (the run lumps
  // it for those stages: docs/design.md, "Structures: mass and damping standard"; OpenSees would solve with the
  // consistent mass, docs/deviations.md).
  const bool contacts = std::any_of(m.elements.begin(), m.elements.end(), [](const ElementGroup& g) { return solved_in_step(g); });
  for (const auto& s : m.process) {
    const std::string where = "/process/" + s.id;
    if (const char* stage = contacts ? without_solved_contacts(s) : nullptr)
      unsupported("contacts solved in the step (NodeContact, or EmbeddedNodeContact with 'solved') in " + where + ", " + stage +
                  ": they run in gravity steps, static ones solved by relaxation and explicit ones with ExplicitDifference");
    // The purpose stages (schema 1.17): gravity and static run as static stages, dynamic as an explicit or implicit
    // one (io/purpose_stages.hpp).
    if ((std::holds_alternative<GravityStep>(s.step) || std::holds_alternative<StaticStep>(s.step)) && !caps.implicit)
      unsupported(std::string(std::holds_alternative<GravityStep>(s.step) ? "a gravity" : "a static") + " step (" +
                  where + ") needs the static stages of milestone 1b");
    if (const auto* d = std::get_if<DynamicStep>(&s.step)) {
      if (d->scheme == DynamicScheme::Implicit) {
        if (!caps.implicit) unsupported("an implicit dynamic step (" + where + ") is available from milestone 1b");
      }
      continue;
    }
    if (std::holds_alternative<UpdateMaterialStageStep>(s.step) && !caps.material_stages) {
      unsupported("update_material_stage (" + where + ") is not available yet (milestone 2)");
    }
    if (std::holds_alternative<LoadConstStep>(s.step) && !caps.implicit) {
      unsupported("load_const (" + where + ") is available from milestone 1b");
    }
    const auto* a = std::get_if<AnalysisStep>(&s.step);
    if (!a) continue;

    if (!is_explicit(a->integrator)) {
      if (!caps.implicit) {
        unsupported(std::string(to_string(a->integrator)) + " (" + where +
                    ") is available from milestone 1b");
      }
      continue;
    }

    // Explicit stages.
    if (a->algorithm != Algorithm::Linear) {
      throw ModelError(where + ": " + to_string(a->integrator) +
                       " requires the Linear algorithm, as in OpenSees");
    }
    if (a->integrator == Integrator::CentralDifference) {
      for (const auto& g : m.elements)
        if (g.type == ElementType::PML)
          unsupported("CentralDifference (" + where + ") with PML elements (element group " + g.id +
                      "): the PML's explicit scheme runs with ExplicitDifference (docs/design.md, \"PML\")");
      for (const auto& r : m.rayleigh) {
        if (r.betaK != 0.0 || r.betaKinit != 0.0 || r.betaKcomm != 0.0) {
          unsupported("CentralDifference (" + where + ") with stiffness-proportional damping in "
                      "/damping/rayleigh/" + r.id + ": OpenSees solves a non-diagonal system "
                      "here, which FemoraX does not solve yet; use "
                      "ExplicitDifference, or mass-proportional damping only");
        }
      }
    }
  }
}

}  // namespace femorax::io
