#pragma once

// The hardening laws of PlasticDamageConcrete (physics/materials/plastic_damage_concrete.hpp), made on the host.
//
// Port of OpenSees SRC/material/nD/ASDConcrete3DMaterial.cpp, commit 7c26b36b711664930be16e585a7daa82d6a5a918: the class
// HardeningLaw (constructor, adjust, computeFractureEnergy, regularize) and the laws that the command makes from -fc and -ft.

#include <vector>

#include "physics/materials/plastic_damage_concrete.hpp"

namespace femorax::compile {

// A law as the user gives it: total strains, stresses and damages, any signs.
struct ConcreteLaw {
  std::vector<double> strain, stress, damage;
};

struct ConcreteLaws {
  ConcreteLaw tension, compression;
  double lch_ref = 1.0;  // the element size the energies below the laws belong to
};

// The laws of `-fc fc <-ft ft>` (stress in MPa, length in mm: the fracture energy 0.073 fc^0.18 N/mm has those units); ft = 0:
// fc / 10; lch_ref = 0: the largest size the laws allow over 100.
ConcreteLaws concrete_laws_from_strength(double E, double fc, double ft = 0.0, double lch_ref = 0.0);

// The law made valid as OpenSees does: positive values, a first point at zero, a first slope of E, strains that grow, slopes of
// at most E, damages and plastic strains that do not fall. Throws std::invalid_argument for a law of nothing but zeros, lists
// of different lengths or more than kHardeningPoints points. With size > 0 and a law that softens, the part after the peak is stretched so that
// the energy below it times size is what it was at lch_ref.
HardeningLaw concrete_law(double E, const ConcreteLaw& law, double size = 0.0, double lch_ref = 1.0);

// Both laws and the ratio of the strengths; size: the element's (0: as given).
void set_concrete_laws(PlasticDamageConcrete::Params& p, const ConcreteLaws& laws, double size = 0.0);

}  // namespace femorax::compile
