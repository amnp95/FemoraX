#pragma once

#include <vector>

#include "io/model.hpp"

namespace femorax::io {

// What this build can run. The model reader checks a file against the schema; this
// checks a valid model against the build, so the schema can describe more than one
// milestone (schema v0 covers 1a and 1b).
struct Capabilities {
  std::vector<ElementType> elements = {ElementType::StdBrick, ElementType::SSPbrick, ElementType::DispBeamColumn,
                                       ElementType::ForceBeamColumn, ElementType::TrussSection, ElementType::PileSpring,
                                       ElementType::PML, ElementType::EmbeddedNodeContact,
                                       ElementType::FourNodeTetrahedron, ElementType::TenNodeTetrahedron,
                                       ElementType::FourNodeShell, ElementType::ThreeNodeShell, ElementType::Cable,
                                       ElementType::Link, ElementType::NodeContact};
  bool implicit = true;  // Newmark, LoadControl, Newton, ModifiedNewton, load_const (1b)
  // Milestone 2 (schema 0.4), switched on as each part is ported and verified:
  bool pressure_depend_multi_yield = true;
  bool pressure_independ_multi_yield = true;
  bool material_stages = true;            // the update_material_stage action
  // Schema 1.22, switched on as each is registered and verified:
  bool drucker_prager = true;
  bool j2_cyclic_bounding_surface = true;
  bool pressure_depend_multi_yield02 = true;
  bool pressure_depend_multi_yield03 = true;
  bool manzari_dafalias = true;
  bool vtkhdf_element_responses = true;   // VTKHDF stress3D6, strain3D6
  // Milestone 4 (schema 0.6), switched on when it runs:
  bool h5drm = true;                      // the H5DRM pattern
  // Schema 0.7:
  bool uniform_damping = true;            // /damping/uniform (without factor_series)
  // Schema 1.12: /interfaces/piles means OpenSees' EmbeddedBeamInterfaceP (what Femora writes), not
  // ported yet, so an interface is unsupported. FemoraX's measured spring (docs/design.md, "Embedded
  // piles") runs it instead only when a developer asks for it (the app: FEMORAX_PILE_SPRING=1).
  bool pile_spring = false;
};

// Throws UnsupportedComponent naming the first thing the build cannot run, or ModelError
// for combinations OpenSees itself does not allow (an explicit integrator with an
// algorithm other than Linear). Rules: schema/v0/README.md, "Rules for explicit stages".
void check_supported(const Model& model, const Capabilities& caps);

}  // namespace femorax::io
