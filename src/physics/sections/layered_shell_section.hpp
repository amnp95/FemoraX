#pragma once

// LayeredShellSection: a shell section made of layers through its thickness, each of an elastic plate, of concrete that cracks
// and crushes, of smeared reinforcement bars (a reinforced-concrete wall or slab: cover, bars, core, bars, cover), or of steel
// that yields (materials/plastic_steel.hpp: a steel plate, cut into layers so that it can yield in bending).
//
// Port of OpenSees SRC/material/section/LayeredShellFiberSection.cpp (`section LayeredShell tag n mat1 h1 ...`; Yuli Huang,
// Xinzheng Lu) with SRC/material/nD/ElasticIsotropicPlateFiber.cpp, PlateRebarMaterial.cpp (`nDMaterial PlateRebar tag mat
// angle`) and, for concrete, PlateFiberMaterial.cpp around ASDConcrete3D (plastic_damage_concrete.hpp), OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918. Layers from the bottom face (z = -h / 2) to the top one,
// one point at the middle of each: a layer's strains are the membrane strains less z times the curvatures and the section's
// transverse shears, all layers the same. The moments have the sign of the contract (contracts.hpp, ShellSection): minus
// OpenSees'.
// FemoraX's own (docs/deviations.md, "Shells"):
// - the shear correction 5/6 (Params::shear, its root on the strain and on the stress): a section of one elastic material then
//   has ElasticShellSection's shear stiffness; OpenSees' layered section has it commented out (shear = 1 gives OpenSees');
// - the rotary inertia, and a density for the bars (OpenSees' have none).
//
// Each layer's material is chosen at run time, as a fiber's (fiber_section_3d.hpp): the section holds up to kLayerMaterials
// parameter sets and an index per layer, and up to kLayerConcretes concretes, whose laws are long. NL is the size class (the most
// layers), numLayers of them are used. State: layer i's kLayerState doubles at i * kLayerState, then the section's deformations,
// at which a concrete's committed stiffness is formed again. The layer loop is an inner loop that adds NTERM terms a layer in the layers' order.

#include <cmath>

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"
#include "physics/materials/plastic_damage_concrete.hpp"
#include "physics/materials/plastic_steel.hpp"
#include "physics/materials/uniaxial/uniaxial.hpp"

namespace femorax {

enum class LayerType : int { Elastic = 0, Rebar = 1, Concrete = 2, Steel = 3 };

inline constexpr int kLayerMaterials = 8;  // parameter sets per section
inline constexpr int kLayerConcretes = 2;  // of them concretes
inline constexpr int kLayerState = kUniaxialState;
static_assert(kLayerState >= PlasticDamageConcrete::NLAYER && kLayerState >= PlasticSteel::NLAYER);

struct LayerMaterial {
  int type = 0;               // LayerType
  double rho = 0.0;
  double E = 0.0, nu = 0.0;   // Elastic, Concrete
  double c = 1.0, s = 0.0;    // Rebar: the bars' direction from the section's x axis towards its y axis
  UniaxialParams bar;         // Rebar
  int concrete = 0;           // Concrete: its place among the section's concretes
  PlasticSteel::Params steel;  // Steel (its E, nu and rho are the layer's too: set_steel)
};
FEMORAX_HD inline void set_steel(LayerMaterial& m, const PlasticSteel::Params& steel) {
  m.type = static_cast<int>(LayerType::Steel);
  m.E = steel.E, m.nu = steel.nu, m.rho = steel.rho;
  m.steel = steel;
}

// The bars' direction from an angle in degrees, 0 and 90 exact as in OpenSees.
FEMORAX_HD inline void set_bar_angle(LayerMaterial& m, double degrees) {
  const double r = degrees * 4.0 * std::asin(1.0) / 360.0;
  m.c = degrees == 0.0 ? 1.0 : degrees == 90.0 ? 0.0 : std::cos(r);
  m.s = degrees == 0.0 ? 0.0 : degrees == 90.0 ? 1.0 : std::sin(r);
}

// A layer's strains, stresses and stiffness are in the order 11 22 12 31 23 here (engineering shears): the section's.
struct ElasticLayer {
  FEMORAX_HD static void tangent(const LayerMaterial& m, double D[5][5]) {
    const double d00 = m.E / (1.0 - m.nu * m.nu), d01 = m.nu * d00, d22 = 0.5 * (d00 - d01);
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) D[i][j] = 0.0;
    D[0][0] = D[1][1] = d00;
    D[0][1] = D[1][0] = d01;
    D[2][2] = D[3][3] = D[4][4] = d22;
  }
  FEMORAX_HD static void stress(const double D[5][5], const double eps[5], double sig[5]) {
    sig[0] = D[0][0] * eps[0] + D[0][1] * eps[1];
    sig[1] = D[0][1] * eps[0] + D[0][0] * eps[1];
    for (int i = 2; i < 5; ++i) sig[i] = D[i][i] * eps[i];
  }
};

struct RebarLayer {
  FEMORAX_HD static double strain(const LayerMaterial& m, const double eps[5]) {
    return eps[0] * m.c * m.c + eps[1] * m.s * m.s + eps[2] * m.c * m.s;
  }
  FEMORAX_HD static void stress(const LayerMaterial& m, double bar, double sig[5]) {
    sig[0] = bar * m.c * m.c;
    sig[1] = bar * m.s * m.s;
    sig[2] = bar * m.c * m.s;
    sig[3] = sig[4] = 0.0;
  }
  FEMORAX_HD static void tangent(const LayerMaterial& m, double bar, double D[5][5]) {
    const double c = m.c, s = m.s;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) D[i][j] = 0.0;
    D[0][0] = bar * c * c * c * c;
    D[0][1] = D[1][0] = D[2][2] = bar * c * c * s * s;
    D[0][2] = D[2][0] = bar * c * c * c * s;
    D[1][1] = bar * s * s * s * s;
    D[1][2] = D[2][1] = bar * c * s * s * s;
  }
};

template <SectionStiffness Want = SectionStiffness::Reported>
FEMORAX_HD inline void layer_update(const LayerMaterial& m, const PlasticDamageConcrete::Params* concretes,
                                    Strided<const double> committed, Strided<double> trial, const double eps[5], double sig[5],
                                    double D[5][5], bool again = false) {
  if (static_cast<LayerType>(m.type) == LayerType::Concrete) {
    PlasticDamageConcrete::update_layer<Want>(concretes[m.concrete], committed, trial, eps, sig, D, again);
  } else if (static_cast<LayerType>(m.type) == LayerType::Rebar) {
    double stress, tangent;
    uniaxial_update(m.bar, committed, trial, RebarLayer::strain(m, eps), stress, tangent);
    RebarLayer::stress(m, stress, sig);
    RebarLayer::tangent(m, tangent, D);
  } else if (static_cast<LayerType>(m.type) == LayerType::Steel) {
    PlasticSteel::update_layer<Want>(m.steel, committed, trial, eps, sig, D);
  } else {
    ElasticLayer::tangent(m, D);
    ElasticLayer::stress(D, eps, sig);
  }
}
// A concrete's and a steel's E, nu and rho are the layer's too: untouched, it is an elastic plate.
FEMORAX_HD inline void layer_initial_tangent(const LayerMaterial& m, double D[5][5]) {
  if (static_cast<LayerType>(m.type) == LayerType::Rebar) RebarLayer::tangent(m, uniaxial_initial_tangent(m.bar), D);
  else ElasticLayer::tangent(m, D);
}
// The stress and the stiffness of a committed state, whose strains are eps.
FEMORAX_HD inline void layer_committed_stress(const LayerMaterial& m, const PlasticDamageConcrete::Params* concretes,
                                              Strided<const double> committed, const double eps[5], double sig[5]) {
  double D[5][5], scratch[kLayerState];
  if (static_cast<LayerType>(m.type) == LayerType::Concrete)
    PlasticDamageConcrete::committed_layer(concretes[m.concrete], committed, eps, sig, D);
  else if (static_cast<LayerType>(m.type) == LayerType::Steel)
    PlasticSteel::committed_layer(m.steel, committed, eps, sig, D);
  else layer_update(m, concretes, committed, Strided<double>{scratch, 1}, eps, sig, D);
}
FEMORAX_HD inline void layer_committed_tangent(const LayerMaterial& m, const PlasticDamageConcrete::Params* concretes,
                                               Strided<const double> committed, const double eps[5], double D[5][5]) {
  if (static_cast<LayerType>(m.type) == LayerType::Concrete) {
    double sig[5];
    PlasticDamageConcrete::committed_layer(concretes[m.concrete], committed, eps, sig, D);
  } else if (static_cast<LayerType>(m.type) == LayerType::Rebar) {
    RebarLayer::tangent(m, uniaxial_committed_tangent(m.bar, committed), D);
  } else if (static_cast<LayerType>(m.type) == LayerType::Steel) {
    double sig[5];
    PlasticSteel::committed_layer(m.steel, committed, eps, sig, D);
  } else {
    ElasticLayer::tangent(m, D);
  }
}

template <int NL>
struct LayeredShellSection {
  static constexpr MaterialKind KIND = MaterialKind::ShellSection;
  static constexpr int NSTRAIN = 8;
  static constexpr int MAX_LAYERS = NL, MAX_FIBERS = NL;  // MAX_FIBERS: what the launch layer's lanes share
  // The layers' states, the section's deformations, and whether the point has ever left the elastic range of a section of plates.
  static constexpr int AT_STRAIN = NL * kLayerState, TOUCHED = AT_STRAIN + NSTRAIN, NSTATE = TOUCHED + 1;
  // The terms a layer adds: its stiffness over the thickness (S0), z times the rows or columns of the membrane (S1), z^2 times
  // the membrane block (S2), and the eight resultants. The derivative by the membrane strains takes 15 of S0 and 9 of S1.
  static constexpr int NTERM = 25 + 21 + 9 + 8, NTERM_MEMBRANE = 9;
  static constexpr int NWORK = NTERM * NL;
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::General;  // a concrete's secant stiffness is not symmetric
  static constexpr bool CONSTANT_TANGENT = false;
  static constexpr bool STABILITY_CONSTANT = true;  // no layer gets stiffer than untouched: the stable step is the first one
  static constexpr bool UNCOUPLED = false;

  struct Params {
    int numLayers = 0;
    double shear = 0.9128709291752769;  // the root of the shear correction, 5/6
    double z[NL] = {}, t[NL] = {};      // each layer's middle and thickness
    int material[NL] = {};
    LayerMaterial materials[kLayerMaterials] = {};
    PlasticDamageConcrete::Params concretes[kLayerConcretes] = {};
    // Sections of elastic and steel plates only (finish): the untouched section's stiffness, C00, C01 and G of the layers summed
    // over the thickness times z^0, z^1 and z^2, and that of the transverse shears; and the layers that yield first.
    int plates = 0, checks = 0;
    int check[2 * kLayerMaterials] = {};
    double plate[3][3] = {}, plate_shear = 0.0;
    double mass = 0.0, inertia = 0.0;  // per area (finish)
  };

  // The layers from their thicknesses, bottom to top, with OpenSees' operations.
  FEMORAX_HD static void set_layers(Params& p, int n, const double* thickness) {
    double h = 0.0, at = 0.0;
    for (int i = 0; i < n; ++i) h = h + thickness[i];
    const double h1 = 1.0 / h;
    p.numLayers = n;
    for (int i = 0; i < n; ++i) {
      at = at + thickness[i];
      p.z[i] = 0.5 * h * (at * h1 - 1.0);
      at = at + thickness[i];
      p.t[i] = 0.5 * h * (2.0 * thickness[i] / h);
    }
  }

  // What the update takes from the other parameters, once they are all set. An untouched steel's stress
  // is linear over the thickness and its yield function convex: of the layers of one steel the lowest or the highest yields first.
  FEMORAX_HD static void finish(Params& p) {
    p.plates = 1, p.checks = 0, p.plate_shear = p.mass = p.inertia = 0.0;
    for (int k = 0; k < 9; ++k) p.plate[k / 3][k % 3] = 0.0;
    for (int i = 0; i < p.numLayers; ++i) {
      const LayerMaterial& m = p.materials[p.material[i]];
      const auto type = static_cast<LayerType>(m.type);
      if (type != LayerType::Elastic && type != LayerType::Steel) p.plates = 0;
      double D[5][5], w = p.t[i];
      p.mass += m.rho * w;
      p.inertia += m.rho * w * (p.z[i] * p.z[i] + w * w / 12.0);
      layer_initial_tangent(m, D);
      p.plate_shear += p.shear * p.shear * D[3][3] * w;
      for (int k = 0; k < 3; ++k, w *= p.z[i]) {
        p.plate[k][0] += D[0][0] * w;
        p.plate[k][1] += D[0][1] * w;
        p.plate[k][2] += D[2][2] * w;
      }
      if (type != LayerType::Steel) continue;
      bool lowest = true, highest = true;
      for (int j = 0; j < i; ++j) lowest = lowest && p.material[j] != p.material[i];
      for (int j = i + 1; j < p.numLayers; ++j) highest = highest && p.material[j] != p.material[i];
      if (lowest || highest) p.check[p.checks++] = i;
    }
  }

  // Whether a small batch gains from lanes that share the layers (exec, FiberLayout). Not one of plates: elastic, a thread
  // needs no layer at all, and 1,000 quads that yield (H200) take 0.35 ms with a thread each and 0.27 with 32 lanes each.
  static bool lanes_pay(const Params& p) { return p.plates == 0; }

  // Whether the point has always been elastic and stays so at the deformations e, a section of plates. The resultants are then
  // the untouched section's, and the trial state its zeros.
  FEMORAX_HD static bool untouched(const Params& p, Strided<const double> committed, Strided<double> trial, const double* e,
                                   double* s) {
    if (p.plates == 0 || committed[TOUCHED] != 0.0) return false;
    for (int k = 0; k < p.checks; ++k) {
      double eps[5];
      layer_strain(p, p.check[k], e, eps);
      if (!PlasticSteel::stays_elastic(p.materials[p.material[p.check[k]]].steel, eps)) return false;
    }
    if (trial[TOUCHED] != 0.0)
      for (int k = 0; k < NSTATE; ++k) trial[k] = 0.0;
    const auto& a = p.plate;
    s[0] = a[0][0] * e[0] + a[0][1] * e[1] - a[1][0] * e[3] - a[1][1] * e[4];
    s[1] = a[0][1] * e[0] + a[0][0] * e[1] - a[1][1] * e[3] - a[1][0] * e[4];
    s[2] = a[0][2] * e[2] - a[1][2] * e[5];
    s[3] = a[2][0] * e[3] + a[2][1] * e[4] - a[1][0] * e[0] - a[1][1] * e[1];
    s[4] = a[2][1] * e[3] + a[2][0] * e[4] - a[1][1] * e[0] - a[1][0] * e[1];
    s[5] = a[2][2] * e[5] - a[1][2] * e[2];
    s[6] = p.plate_shear * e[6];
    s[7] = p.plate_shear * e[7];
    return true;
  }

  FEMORAX_HD static Strided<const double> layer(Strided<const double> s, int i) {
    return {s.base + static_cast<std::ptrdiff_t>(i) * kLayerState * s.stride, s.stride};
  }
  FEMORAX_HD static Strided<double> layer(Strided<double> s, int i) {
    return {s.base + static_cast<std::ptrdiff_t>(i) * kLayerState * s.stride, s.stride};
  }

  // Layer i's strains from the section's deformations.
  FEMORAX_HD static void layer_strain(const Params& p, int i, const double e[8], double eps[5]) {
    for (int k = 0; k < 3; ++k) eps[k] = e[k] - p.z[i] * e[3 + k];
    eps[3] = p.shear * e[6];
    eps[4] = p.shear * e[7];
  }

  // Whether entry (i, j) of a layer's stiffness has a membrane strain on a side: it then also acts through z.
  FEMORAX_HD static constexpr bool through_z(int i, int j) { return i < 3 || j < 3; }

  // Layer i's stiffness terms from its stiffness D.
  FEMORAX_HD static void stiffness_terms(const Params& p, int i, const double D[5][5], double* t) {
    const double z = p.z[i], w = p.t[i];
    int k0 = 0, k1 = 25, k2 = 46;
    for (int a = 0; a < 5; ++a)
      for (int b = 0; b < 5; ++b) {
        double d = D[a][b] * w;
        if (a >= 3) d *= p.shear;
        if (b >= 3) d *= p.shear;
        t[k0++] = d;
        if (through_z(a, b)) t[k1++] = z * d;
        if (a < 3 && b < 3) t[k2++] = z * z * d;
      }
  }
  // The section's stiffness from the summed terms.
  FEMORAX_HD static void assemble(const double* sum, double (*ks)[NSTRAIN]) {
    // Row a of the layer's strains is row a of the section's (a < 3, and 3 + a through -z) or row 3 + a (the shears).
    int k0 = 0, k1 = 25, k2 = 46;
    for (int a = 0; a < 5; ++a)
      for (int b = 0; b < 5; ++b) {
        const int i = a < 3 ? a : 3 + a, j = b < 3 ? b : 3 + b;
        ks[i][j] = sum[k0++];
        if (through_z(a, b)) {
          const double s1 = sum[k1++];
          if (b < 3) ks[i][3 + b] = -s1;
          if (a < 3) ks[3 + a][j] = -s1;
        }
        if (a < 3 && b < 3) ks[3 + a][3 + b] = sum[k2++];
      }
  }

  // setTrialSectionDeformation, getStressResultant and getSectionTangent in one pass over the layers. work: NWORK doubles of
  // the caller's for the lane layout; unused, and may be null, with plain loops. Want and again: contracts.hpp,
  // section_update_for; ks is left as it is without a stiffness.
  template <SectionStiffness Want, class Inner>
  FEMORAX_HD static void update_for(const Inner& ctx, const Params& p, Strided<const double> committed, Strided<double> trial,
                                    const double* e, double* s, double (*ks)[NSTRAIN], double* work, bool again) {
    constexpr int NK = Want == SectionStiffness::None ? 0 : Want == SectionStiffness::Derivative ? NTERM_MEMBRANE : NTERM - NSTRAIN;
    double sum[NK + NSTRAIN];
    inner_reduce_n<NK + NSTRAIN>(
        ctx, p.numLayers,
        [&](int i, double* t) {
          const double z = p.z[i], w = p.t[i];
          double eps[5], sig[5], D[5][5];
          layer_strain(p, i, e, eps);
          layer_update<Want>(p.materials[p.material[i]], p.concretes, layer(committed, i), layer(trial, i), eps, sig, D, again);
          if constexpr (Want == SectionStiffness::Derivative)
            for (int k = 0; k < NK; ++k) t[k] = D[k / 3][k % 3] * w;
          else if constexpr (NK > 0) stiffness_terms(p, i, D, t);
          for (int a = 0; a < 3; ++a) {
            t[NK + a] = sig[a] * w;
            t[NK + 3 + a] = z * sig[a] * w;
          }
          t[NK + 6] = p.shear * sig[3] * w;
          t[NK + 7] = p.shear * sig[4] * w;
        },
        work, sum);
    if constexpr (Want == SectionStiffness::Derivative)
      for (int k = 0; k < NK; ++k) ks[k / 3][k % 3] = sum[k];
    else if constexpr (NK > 0) assemble(sum, ks);
    else (void)ks;
    for (int a = 0; a < 3; ++a) {
      s[a] = sum[NK + a];
      s[3 + a] = -sum[NK + 3 + a];
    }
    s[6] = sum[NK + 6];
    s[7] = sum[NK + 7];
    for (int k = 0; k < NSTRAIN; ++k) trial[AT_STRAIN + k] = e[k];
    trial[TOUCHED] = 1.0;
  }
  template <class Inner>
  FEMORAX_HD static void update(const Inner& ctx, const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double* e, double* s, double (*ks)[NSTRAIN], double* work) {
    update_for<SectionStiffness::Reported>(ctx, p, committed, trial, e, s, ks, work, false);
  }
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial, const double* e,
                                double* s, double (*ks)[NSTRAIN]) {
    update(SerialInner{}, p, committed, trial, e, s, ks, nullptr);
  }

  FEMORAX_HD static void add_stiffness(const Params& p, int i, const double D[5][5], double* sum) {
    double t[NTERM];
    stiffness_terms(p, i, D, t);
    for (int k = 0; k < NTERM - 8; ++k) sum[k] += t[k];
  }
  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) {
    double sum[NTERM] = {}, D[5][5];
    for (int i = 0; i < p.numLayers; ++i) {
      layer_initial_tangent(p.materials[p.material[i]], D);
      add_stiffness(p, i, D, sum);
    }
    assemble(sum, ks);
  }
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*ks)[NSTRAIN]) {
    double sum[NTERM] = {}, D[5][5], e[NSTRAIN], eps[5];
    for (int k = 0; k < NSTRAIN; ++k) e[k] = committed[AT_STRAIN + k];
    for (int i = 0; i < p.numLayers; ++i) {
      layer_strain(p, i, e, eps);
      layer_committed_tangent(p.materials[p.material[i]], p.concretes, layer(committed, i), eps, D);
      add_stiffness(p, i, D, sum);
    }
    assemble(sum, ks);
  }
  // What a recorder reads: the resultants of the committed state, whose deformations are e.
  FEMORAX_HD static void recorded_resultant(const Params& p, Strided<const double> committed, const double* e, double* s) {
    for (int k = 0; k < NSTRAIN; ++k) s[k] = 0.0;
    for (int i = 0; i < p.numLayers; ++i) {
      const double z = p.z[i], w = p.t[i];
      double eps[5], sig[5];
      layer_strain(p, i, e, eps);
      layer_committed_stress(p.materials[p.material[i]], p.concretes, layer(committed, i), eps, sig);
      for (int a = 0; a < 3; ++a) {
        s[a] += sig[a] * w;
        s[3 + a] -= z * sig[a] * w;
      }
      s[6] += p.shear * sig[3] * w;
      s[7] += p.shear * sig[4] * w;
    }
  }
  FEMORAX_HD static void initial_state(const Params&, Strided<double> state) {
    for (int k = 0; k < NSTATE; ++k) state[k] = 0.0;
  }

  FEMORAX_HD static double mass_per_area(const Params& p) { return p.mass; }
  FEMORAX_HD static double rotary_inertia(const Params& p) { return p.inertia; }
};

static_assert(ShellSection<LayeredShellSection<32>>);

}  // namespace femorax
