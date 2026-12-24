#pragma once

// PressureDependMultiYield03, three-dimensional form: the multi-yield surface plasticity for
// pressure-sensitive soils of PressureDependMultiYield02 (Yang, Elgamal and Parra), revised by
// Khosravifar, Elgamal, Lu and Li (2018), "A 3D model for earthquake-induced liquefaction
// triggering and post-liquefaction response", Soil Dynamics and Earthquake Engineering 110,
// 43-52 (doi:10.1016/j.soildyn.2018.04.008): the yield surface's friction slope from the
// test type mType, and the contraction scaled by a factor C of the static shear ratio at the
// switch to plasticity (CSR0) and its change since then (the K-alpha and overburden effects).
//
// Port of OpenSees SRC/material/nD/soil/PressureDependMultiYield03.cpp (with T2Vector.cpp and
// MultiYieldSurface.cpp: physics/common/t2_vector.hpp), OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea, written on a copy of FemoraX's port of
// PressureDependMultiYield (pressure_depend_multi_yield.hpp), whose structure it keeps.
// Function and variable names follow the original (getStress, setTrialStress,
// stressCorrection, getPlasticPotential, ContractionFactorC, updatePPZ, PivotStrainRate,
// cumuDilateStrainOcta, ...), and every operation keeps its order, so the two can be read side
// by side and agree bit for bit on host compilers that do not contract multiply-adds.
//
// What PressureDependMultiYield03 changes against PressureDependMultiYield (all ported):
// - setUpSurfaces: the friction slope Mnys and the phase-transformation ratio from mType
//   (1 triaxial extension, 2 direct shear, any other value triaxial compression); user
//   surfaces ignore mType. PTAng above the friction angle is not reset (OpenSees' reset is
//   commented out), except for user surfaces.
// - getPlasticPotential: PressureDependMultiYield02's flow rules (contraction from the change
//   of stress ratio since the sub-increment's start, updatedTrialStress; dilation with the
//   pressure exponent dc), the contraction times ContractionFactorC; no lock stress, no
//   reversal stress, no pressureD in the flow rule (pressureD is still updated, unused).
// - updatePPZ / PPZTranslation: PressureDependMultiYield02's, with the damage of the maximum
//   confinement (maxPress) and the pivot strain rate (PivotStrainRate).
// - getLoadingFunc changes the plastic potential the stress correction then uses (a pointer
//   argument in OpenSees; PressureDependMultiYield's takes it by value).
// - getTangent: from the trial state (trialStress, activeSurfaceNum, the trial surfaces).
// - setSubStrainRate: no shortcut on the outermost surface; a sub-increment per 1e-5 of
//   octahedral strain (1e-4 in PressureDependMultiYield).
// - Fixed constants: e 0.6, cs1 0.9, cs2 0.02, cs3 0.7, hv 0 (so the volumetric-plasticity
//   terms never act and are left out), pv 1.
//
// What changes against OpenSees, and why (docs/deviations.md, "PressureDependMultiYield03"):
// - As in PressureDependMultiYield's port: the per-material static arrays are the Params, the
//   static workspaces are locals, the surfaces a fixed-size array (NS a compile-time bucket),
//   pa (pAtm) per material (OpenSees: one static pAtm, the last constructed material's),
//   elast2Plast on a copy of the committed state inside update, recursion as loops, exit() as
//   NaN stress.
// - damage (the confinement damage of updatePPZ) and updatedTrialStress are OpenSees members
//   that are neither committed nor reverted: a discarded trial (a Newton iterate that is not
//   kept) leaves its values for the next call. Here both are state with committed semantics
//   (DAMAGE, UPDATEDVOL): equal to OpenSees whenever no discarded trial changed them.
// - getTangent in the plastic stage takes its elastic moduli from getModulusFactor of
//   updatedTrialStress, which getStress sets only inside its sub-increment loop. After an
//   update that takes the elastic path (no surface crossed: most unloading steps), OpenSees'
//   tangent therefore uses the confinement of an earlier step (or of a discarded trial, or,
//   before the first plastic step, of a zero stress: about 0.14 times the moduli at 101 kPa),
//   while the stress uses the committed confinement: the tangent is not the derivative of the
//   stress. Here the elastic path uses the committed stress (what the loop would set for a
//   single increment), which is the exact derivative. Params::tangentFromUpdated = 1 restores
//   OpenSees' tangent (the comparison tests only; the stress is the same either way).
// - ContractionFactorC (a fix, docs/deviations.md): the static shear ratio CSR is the shear on
//   the horizontal plane, sqrt(tau23^2 + tau13^2) with z vertical (the K-alpha ratio of the 2D
//   original, whose tau12 is that shear), over the mean stress at the switch. OpenSees' 3D form
//   adds tau12^2, the shear on a vertical plane, which makes the response depend on how the
//   model is turned in plan. Params::cFactorAllShears = 1 restores OpenSees' sum (the
//   comparison tests only).
// - Load stages 2 and 3 (elastic with the initial pressure; 3: zero bulk modulus in
//   compression, used by u-p elements) are not supported: every stage other than 1 is the
//   elastic stage 0, as in PressureDependMultiYield's port.
//
// State per point (STATE layout below): committed and trial buffers of NSTATE doubles,
// 77 + 6 NS. update writes every trial value, so commit is a swap of the buffers and revert
// costs nothing (OpenSees' getStress restarts from the committed state).
//
// Strain order: OpenSees', 11 22 33 12 23 31 with engineering shear strains; stresses in the
// same order. Compression is negative.

#include <cfloat>
#include <cmath>
#include <limits>

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/common/t2_vector.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

// The constructor's arguments (OpenSees order and the Tcl parser's defaults), the same for
// every surface bucket.
struct PressureDependMultiYield03Input {
  double rho, refShearModul, refBulkModul, frictionAng, peakShearStra, refPress, pressDependCoe,
      phaseTransformAng;
  int mType;  // 1 triaxial extension, 2 direct shear, otherwise triaxial compression
  double ca, cb, cc, cd, ce, da, db, dc;
  int numberOfYieldSurf = 20;      // positive; with gredu, the number of user surfaces
  const double* gredu = nullptr;   // nullptr, or numberOfYieldSurf (gamma, G/Gmax) pairs
  double liquefactionParam1 = 1.0, liquefactionParam2 = 0.0, atm = 101.0, cohesi = 1.73;
};

template <int NS>
struct PressureDependMultiYield03 {
  static_assert(NS >= 1 && NS <= 100, "a bucket of 1 to 100 yield surfaces");
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;
  static constexpr int MAX_SURFACES = NS;
  // Symmetric (OpenSees' non-symmetric form is commented out in getTangent: D(i,j) =
  // -coeff2 w_i w_j + isotropic terms, equal to D(j,i) up to the order of a product);
  // positive semi-definite: the outermost surface has plastic modulus 0.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  static constexpr bool CONSTANT_TANGENT = false;

  // --- State layout (offsets in one buffer) -------------------------------------------
  struct STATE {
    static constexpr int STRESS = 0;            // currentStress / trialStress (T2, 10)
    static constexpr int STRAIN = 10;           // currentStrain (6: t2; trial: the strain at commit)
    static constexpr int PPZPIVOT = 16;         // T2
    static constexpr int PPZCENTER = 26;        // T2
    static constexpr int PIVOTSTRAINRATE = 36;  // PivotStrainRate (6)
    static constexpr int STRESS0 = 42;          // stress0, the stress at the switch (6)
    static constexpr int ACTIVE = 48;           // activeSurfaceNum / committedActiveSurf
    static constexpr int PRESSURED = 49;
    static constexpr int ONPPZ = 50;
    static constexpr int PPZSIZE = 51;
    static constexpr int CUMUDILATE = 52;       // cumuDilateStrainOcta
    static constexpr int MAXCUMUDILATE = 53;    // maxCumuDilateStrainOcta
    static constexpr int CUMUTRANSLATE = 54;    // cumuTranslateStrainOcta
    static constexpr int PREPPZ = 55;           // prePPZStrainOcta
    static constexpr int OPPOPREPPZ = 56;       // oppoPrePPZStrainOcta
    static constexpr int MAXPRESS = 57;
    static constexpr int E2P = 58;
    static constexpr int DAMAGE = 59;           // damage (committed here; see the header)
    static constexpr int UPDATEDVOL = 60;       // updatedTrialStress.volume() (the same)
    static constexpr int CENTERS = 61;          // surface i (1..NS): CENTERS + 6 (i - 1)
    // The generation of the buffer's surfaces and plastic values (not OpenSees'): the centers, the history values
    // (below) and [PRESSURED, MAXPRESS), which only the corrector and a load reversal's updateInnerSurface change. An
    // update that runs the corrector or writes a center sets the trial's generation to the committed's plus one, any
    // other to the committed's. Both buffers start from initial_state (generation 1; a buffer of zeros has 0, so it
    // copies), and commit swaps them, so a trial whose generation equals the committed one holds the committed values
    // already: an elastic update then copies nothing and reads only the stress, the strain, ACTIVE, MAXPRESS, E2P,
    // DAMAGE and UPDATEDVOL. The same values in every case. The update reads the generation before its first write and
    // writes it last: a lane-parallel update (not done: the header) would need the lanes to agree on it before any
    // lane writes.
    static constexpr int GEN = CENTERS + 6 * NS;
    // The surfaces and history values in which the buffer differs from the generation before it (soil::MovedSurfaces):
    // an update whose trial is one generation behind or ahead copies those only.
    static constexpr int MOVED = GEN + 1;
  };
  static constexpr int NSTATE = STATE::MOVED + 1;
  // The history values, which few updates change (a dilation step's PPZPivot, PPZCenter, PivotStrainRate; the switch's
  // stress0): they stay in the trial buffer, read where they are used, and are copied from the committed one only when
  // they moved, like the surfaces. A yielding step then neither moves them nor holds them in registers.
  static constexpr int HISTORY = 4;
  static constexpr int kPivot = 0, kCenter = 1, kPivotRate = 2, kStress0 = 3;
  FEMORAX_HD static int history_offset(int k) {
    return STATE::PPZPIVOT + (k < 3 ? soil::T2::SIZE * k : 2 * soil::T2::SIZE + 6);
  }
  using Moved = soil::MovedSurfaces<NS, HISTORY>;

  struct Params {
    int loadStage;      // 0 elastic, 1 plastic (updateMaterialStage)
    int numOfSurfaces;  // <= NS
    int mType;
    // 1: getTangent's elastic moduli from updatedTrialStress after the elastic path, as
    // OpenSees (comparison tests only; see the header). 0 (setup's value): the committed
    // stress, the derivative of the stress.
    int tangentFromUpdated;
    // 1: ContractionFactorC's shear ratio from tau12, tau23 and tau13, as OpenSees (comparison
    // tests only; see the header). 0 (setup's value): tau23 and tau13, the shear on the
    // horizontal plane (z vertical).
    int cFactorAllShears;
    double rho, refShearModulus, refBulkModulus, frictionAngle, peakShearStrain;
    double refPressure;  // negative (compression), as OpenSees stores it
    double cohesion, pressDependCoeff, phaseTransfAngle;
    double contractParam1, contractParam2, contractParam3, contractParam4, contractParam5;  // ca..ce
    double dilateParam1, dilateParam2, dilateParam3;                                        // da..dc
    double liquefyParam1, liquefyParam2, einit, volLimit1, volLimit2, volLimit3, pAtm;
    double residualPress, stressRatioPT, strainPTOcta;  // from setUpSurfaces
    double size[NS + 1];     // surface sizes; [0] = 0 (OpenSees' unused surface)
    double modulus[NS + 1];  // plastic shear moduli; [0] = 0
  };

  using Input = PressureDependMultiYield03Input;

  enum Setup : int {
    Ok = 0,
    TooManySurfaces = 1,       // numberOfYieldSurf > NS (choose a larger bucket)
    InvalidFrictionAngle = 2,  // user surfaces: sin(phi) outside [0, 1] (OpenSees exits)
    NegativeModulus = 3,       // user surfaces: a plastic modulus <= 0 (OpenSees exits)
    TooFewPairs = 4,           // user surfaces: fewer than 2 pairs (OpenSees reads garbage)
    BadInput = 5,              // a value OpenSees treats as fatal
  };

  // Constructor checks plus setUpSurfaces. Values OpenSees resets with a warning are reset
  // the same way (negative cohesion to 0.3, negative pressDependCoe to 0.5, numberOfYieldSurf
  // <= 0 to 10).
  FEMORAX_HD static int setup(const Input& in, Params& p) {
    double cohesi = in.cohesi, pressDependCoe = in.pressDependCoe;
    int numberOfYieldSurf = in.numberOfYieldSurf;
    if (in.refShearModul <= 0 || in.refBulkModul <= 0 || in.frictionAng <= 0. || in.frictionAng >= 90. ||
        in.phaseTransformAng <= 0. || in.peakShearStra <= 0 || in.refPress <= 0 || in.rho < 0)
      return BadInput;
    if (cohesi < 0) cohesi = 0.3;
    if (pressDependCoe < 0) pressDependCoe = 0.5;
    if (numberOfYieldSurf <= 0) numberOfYieldSurf = 10;
    if (numberOfYieldSurf > NS) return TooManySurfaces;
    if (in.gredu != nullptr && numberOfYieldSurf < 2) return TooFewPairs;

    p.loadStage = 0;
    p.numOfSurfaces = numberOfYieldSurf;
    p.mType = in.mType;
    p.tangentFromUpdated = 0;
    p.cFactorAllShears = 0;
    p.rho = in.rho;
    p.refShearModulus = in.refShearModul;
    p.refBulkModulus = in.refBulkModul;
    p.frictionAngle = in.frictionAng;
    p.peakShearStrain = in.peakShearStra;
    p.refPressure = -in.refPress;  // compression is negative
    p.cohesion = cohesi;
    p.pressDependCoeff = pressDependCoe;
    p.phaseTransfAngle = in.phaseTransformAng;
    p.contractParam1 = in.ca;
    p.contractParam2 = in.cb;
    p.contractParam3 = in.cc;
    p.contractParam4 = in.cd;
    p.contractParam5 = in.ce;
    p.dilateParam1 = in.da;
    p.dilateParam2 = in.db;
    p.dilateParam3 = in.dc;
    p.liquefyParam1 = in.liquefactionParam1;
    p.liquefyParam2 = in.liquefactionParam2;
    p.einit = 0.6;  // PressureDependMultiYield03's fixed constants (ei, cs1, cs2, cs3)
    p.volLimit1 = 0.9;
    p.volLimit2 = 0.02;
    p.volLimit3 = 0.7;
    p.pAtm = in.atm;
    // OpenSees leaves strainPTOcta unset if no surface pair brackets the PT ratio (PTAng below
    // the first surface or above the last); it only sets prePPZStrainOcta, which no stress
    // reads.
    p.strainPTOcta = 0.;
    for (int i = 0; i <= NS; ++i) p.size[i] = p.modulus[i] = 0.0;
    return setUpSurfaces(in.gredu, p);
  }

  // Default state of a new point (the constructor's member values).
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> s) {
    (void)p;
    for (int k = 0; k < NSTATE; ++k) s[k] = 0.0;
    s[STATE::ONPPZ] = -1;
    s[STATE::GEN] = 1.0;  // not 0: a buffer of zeros is not taken for one that holds these surfaces
    s[STATE::MOVED] = static_cast<double>(Moved::all());
  }

  FEMORAX_HD static double density(const Params& p) { return p.rho; }

  // getInitialTangent at the reference state (stage 0, factor 1): what SSPbrick's
  // stabilization reads when the element is created and what betaKinit damping uses.
  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) { elastic_tangent(p, 1.0, D); }

  // The tangent at the committed state (betaKcomm damping): getTangent after commitState,
  // when the trial values equal the committed ones (trialStress = currentStress,
  // activeSurfaceNum = committedActiveSurf, the trial surfaces the committed ones). Before
  // the first plastic update (E2P = 0) the reference elastic tangent, as
  // PressureDependMultiYield's port.
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    if (p.loadStage != 1 || committed[STATE::E2P] == 0.0) {
      elastic_tangent(p, 1.0, D);
      return;
    }
    Point<SerialInner> w(p, SerialInner{}, committed, Strided<double>{});
    w.load_committed();
    w.activeSurfaceNum = w.committedActiveSurf;
    w.centers_from_committed = true;
    w.trialStress = w.currentStress;
    w.strainRate.zero();
    w.modulusFactor = w.getModulusFactor(w.currentStress);
    w.getTangent(D);
  }

  // The stable step's tangent (contracts.hpp, stability_tangent): the elastic moduli at the
  // committed confinement, refShearModul and refBulkModul times getModulusFactor of the
  // committed stress, the stiffest response the next step can show (unloading is elastic).
  // Stage 0 is linear elastic with the reference moduli. Not an OpenSees function.
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    elastic_tangent(p, stability_scale(p, committed), D);
  }
  // The same tangent as a factor of the reference elastic tangent (contracts.hpp,
  // ScaledStability).
  FEMORAX_HD static void stability_reference(const Params& p, double (*D)[NSTRAIN]) { elastic_tangent(p, 1.0, D); }
  FEMORAX_HD static double stability_scale(const Params& p, Strided<const double> committed) {
    if (p.loadStage != 1) return 1.0;
    const Point<SerialInner> w(p, SerialInner{}, committed, Strided<double>{});
    soil::T2 stress;
    stress.load(committed, STATE::STRESS);
    return w.getModulusFactor(stress);
  }

  // What a recorder reads after a commit (element output): getStress, which redoes the
  // update from the committed state with a zero strain increment (commitState zeroes
  // strainRate), and getStrain, the committed strain. `scratch` receives the trial state of
  // that update (NSTATE values); eps (the strain of the displacement) is not used.
  FEMORAX_HD static void recorded_stress(const Params& p, Strided<const double> committed, Strided<double> scratch,
                                         const double eps[NSTRAIN], double sig[NSTRAIN]) {
    (void)eps;
    double e[NSTRAIN], D[NSTRAIN][NSTRAIN];
    soil::T2 strain;
    strain.load_t2(committed, STATE::STRAIN);
    strain.t2_engr(e);
    scratch[STATE::GEN] = -1.0;  // the scratch holds no surfaces: the update copies them (generations are >= 0)
    scratch[STATE::MOVED] = static_cast<double>(Moved::all());
    update(p, committed, scratch, e, sig, D);
  }
  FEMORAX_HD static void recorded_strain(const Params& p, Strided<const double> committed, const double eps[NSTRAIN],
                                         double out[NSTRAIN]) {
    (void)p;
    (void)eps;
    soil::T2 strain;
    strain.load_t2(committed, STATE::STRAIN);
    strain.t2_engr(out);
  }

  // ContractionFactorC at a committed state: the factor the next update's contraction is
  // scaled by, from the committed stress's shear ratio against stress0's. Before the switch
  // to plasticity stress0 is zero and the value means nothing (the elastic stage does not use
  // it). For tests and output.
  FEMORAX_HD static double contraction_factor(const Params& p, Strided<const double> committed) {
    Point<SerialInner> w(p, SerialInner{}, committed, Strided<double>{});
    w.centers_from_committed = true;  // stress0 too
    w.load_committed();
    return w.ContractionFactorC();
  }

  // setTrialStrain(eps) + getStress() + getTangent(): sig and D at the trial strain, trial
  // state written in full.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double eps[NSTRAIN], double sig[NSTRAIN], double (*D)[NSTRAIN]) {
    update_with(SerialInner{}, p, committed, trial, eps, sig, D);
  }

  template <class Ctx>
  FEMORAX_HD static void update_with(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                     Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                     double (*D)[NSTRAIN]) {
    Point<Ctx> w(p, ctx, committed, trial);
    if (w.predict(eps)) w.correct();
    w.finish(sig, D);
  }

  // The same work split for the launch layer's compacted plastic-corrector pass
  // (docs/design.md, "Hard parts"), as PressureDependMultiYield's: predict runs the elastic
  // predictor; for a point that stays elastic it finishes the update (sig, D, trial state)
  // and returns false; for a point that needs the sub-increment loop it returns true and
  // leaves the point to correct, which runs the predictor again (the same function, so the
  // bits are those of update) and then the loop. The trial buffer of a point that predict
  // sends on is complete only after correct.
  template <class Ctx>
  FEMORAX_HD static bool predict(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    Point<Ctx> w(p, ctx, committed, trial);
    const bool plastic = w.predict(eps);
    if (!plastic) w.finish(sig, D);
    return plastic;
  }
  template <class Ctx>
  FEMORAX_HD static void correct(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    Point<Ctx> w(p, ctx, committed, trial);
    if (w.predict(eps, true)) w.correct();
    w.finish(sig, D);
  }

 private:
  FEMORAX_HD static void elastic_tangent(const Params& p, double factor, double (*D)[NSTRAIN]) {
    const double refShearModulus = p.refShearModulus, refBulkModulus = p.refBulkModulus;
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) {
        D[i][j] = 0.;
        if (i == j) D[i][j] += refShearModulus * factor;
        if (i < 3 && j < 3 && i == j) D[i][j] += refShearModulus * factor;
        if (i < 3 && j < 3) D[i][j] += (refBulkModulus - 2. * refShearModulus / 3.) * factor;
      }
  }

  // setUpSurfaces (automatic surfaces by mType, or the user's G/Gmax curve).
  FEMORAX_HD static int setUpSurfaces(const double* gredu, Params& p) {
    double residualPress = 0.0;
    const double refPressure = p.refPressure;
    const double refShearModulus = p.refShearModulus;
    const int numOfSurfaces = p.numOfSurfaces;
    double frictionAngle = p.frictionAngle;
    const double cohesion = p.cohesion;
    const double peakShearStrain = p.peakShearStrain;
    double phaseTransfAngle = p.phaseTransfAngle;
    double stressRatioPT = 0.0;
    const int mType = p.mType;
    const double pAtm = p.pAtm;
    const double pi = soil::pi;

    double refStrain, peakShear, coneHeight;
    double stress1, stress2, strain1, strain2, size, elasto_plast_modul, plast_modul;
    double ratio1, ratio2;

    if (gredu == nullptr) {
      double sinPhi = std::sin(frictionAngle * pi / 180.);
      double Mnys = 6. * sinPhi / (3. - sinPhi);  // Triaxial Compression (default)
      double sinPhiPT = std::sin(phaseTransfAngle * pi / 180.);
      stressRatioPT = 6. * sinPhiPT / (3. - sinPhiPT);
      if (mType == 1) {  // Triaxial Extension
        Mnys = 6. * sinPhi / (3. + sinPhi);
        stressRatioPT = 6. * sinPhiPT / (3. + sinPhiPT);
      } else if (mType == 2) {  // Direct Shear
        Mnys = std::sqrt(3.) * sinPhi;
        stressRatioPT = std::sqrt(3.) * sinPhiPT;
      }
      // tao = cohesion * sqrt(8)/3.
      residualPress = 2 * cohesion / Mnys;
      // a small nonzero residualPress for numerical purpose only
      if (residualPress < 0.0001 * pAtm) residualPress = 0.0001 * pAtm;
      coneHeight = -(refPressure - residualPress);
      peakShear = std::sqrt(2.) * coneHeight * Mnys / 3.;
      refStrain = (peakShearStrain * peakShear) / (refShearModulus * peakShearStrain - peakShear);

      double stressInc = peakShear / numOfSurfaces;

      for (int ii = 1; ii <= numOfSurfaces; ii++) {
        stress1 = ii * stressInc;
        stress2 = stress1 + stressInc;
        ratio1 = 3. * stress1 / std::sqrt(2.) / coneHeight;
        ratio2 = 3. * stress2 / std::sqrt(2.) / coneHeight;
        strain1 = stress1 * refStrain / (refShearModulus * refStrain - stress1);
        strain2 = stress2 * refStrain / (refShearModulus * refStrain - stress2);

        if (ratio1 <= stressRatioPT && ratio2 >= stressRatioPT) {
          double ratio = (ratio2 - stressRatioPT) / (ratio2 - ratio1);
          p.strainPTOcta = strain2 - ratio * (strain2 - strain1);
        }

        size = ratio1;
        elasto_plast_modul = 2. * (stress2 - stress1) / (strain2 - strain1);
        if ((2. * refShearModulus - elasto_plast_modul) <= 0) plast_modul = soil::UP_LIMIT;
        else plast_modul = (2. * refShearModulus * elasto_plast_modul) / (2. * refShearModulus - elasto_plast_modul);
        if (plast_modul < 0) plast_modul = 0;
        if (plast_modul > soil::UP_LIMIT) plast_modul = soil::UP_LIMIT;
        if (ii == numOfSurfaces) plast_modul = 0;
        p.size[ii] = size;
        p.modulus[ii] = plast_modul;
      }
    } else {  // user defined surfaces
      int ii = 2 * (numOfSurfaces - 1);
      double tmax = refShearModulus * gredu[ii] * gredu[ii + 1];
      double Mnys = -(std::sqrt(3.) * tmax - 2. * cohesion) / refPressure;
      residualPress = 2 * cohesion / Mnys;
      if (residualPress < 0.0001 * pAtm) residualPress = 0.0001 * pAtm;
      coneHeight = -(refPressure - residualPress);

      double sinPhi = 3 * Mnys / (6 + Mnys);
      if (sinPhi < 0. || sinPhi > 1.) return InvalidFrictionAngle;

      frictionAngle = std::asin(sinPhi) * 180 / pi;
      if (phaseTransfAngle > frictionAngle) phaseTransfAngle = frictionAngle;
      double sinPhiPT = std::sin(phaseTransfAngle * pi / 180.);
      stressRatioPT = 6. * sinPhiPT / (3. - sinPhiPT);

      for (int i = 1; i < numOfSurfaces; i++) {
        int jj = 2 * (i - 1);
        strain1 = gredu[jj];
        stress1 = refShearModulus * gredu[jj + 1] * strain1;
        strain2 = gredu[jj + 2];
        stress2 = refShearModulus * gredu[jj + 3] * strain2;

        ratio1 = std::sqrt(3.) * stress1 / coneHeight;
        ratio2 = std::sqrt(3.) * stress2 / coneHeight;
        if (ratio1 <= stressRatioPT && ratio2 >= stressRatioPT) {
          double ratio = (ratio2 - stressRatioPT) / (ratio2 - ratio1);
          // gamma_oct = sqrt(6)/3*gamma12
          p.strainPTOcta = std::sqrt(6.) / 3 * (strain2 - ratio * (strain2 - strain1));
        }

        size = ratio1;
        elasto_plast_modul = 2. * (stress2 - stress1) / (strain2 - strain1);

        if ((2. * refShearModulus - elasto_plast_modul) <= 0) plast_modul = soil::UP_LIMIT;
        else plast_modul = (2. * refShearModulus * elasto_plast_modul) / (2. * refShearModulus - elasto_plast_modul);
        if (plast_modul <= 0) return NegativeModulus;
        if (plast_modul > soil::UP_LIMIT) plast_modul = soil::UP_LIMIT;
        p.size[i] = size;
        p.modulus[i] = plast_modul;

        if (i == (numOfSurfaces - 1)) {
          plast_modul = 0;
          size = ratio2;
          p.size[i + 1] = size;
          p.modulus[i + 1] = plast_modul;
        }
      }
    }
    p.residualPress = residualPress;
    p.frictionAngle = frictionAngle;
    p.phaseTransfAngle = phaseTransfAngle;
    p.stressRatioPT = stressRatioPT;
    return Ok;
  }

  // ---------------------------------------------------------------------------------------
  // One point's update: OpenSees' member functions, with the instance's members as locals.
  // Surface centers: the trial buffer (theSurfaces) is worked in place; committedSurfaces
  // are the committed buffer (read only), except during elast2Plast (see the header).
  // ---------------------------------------------------------------------------------------
  template <class Ctx>
  struct Point {
    const Params& p;
    Ctx ctx;
    Strided<const double> C;
    Strided<double> T;
    bool ok = true;                      // false after an impossible state (OpenSees exits)
    bool centers_from_committed = false;  // committed_tangent: read centers from C
    std::uint64_t moved = 0;              // the surfaces of T that changed in this update (STATE::MOVED)
    double gen_c = 0.0, gen_t = 0.0;      // C's and T's generations, read once by the predictor
    bool corrected = false;               // the corrector ran: the plastic values are the point's (STATE::GEN)

    // Committed values (currentStress, ...) and trial values (trialStress, ...).
    soil::T2 currentStress, currentStrain;
    int committedActiveSurf = 0, e2p = 0;
    double maxPress = 0.;

    soil::T2 trialStress;
    int activeSurfaceNum = 0, onPPZ = -1;
    double pressureD = 0., PPZSize = 0., cumuDilateStrainOcta = 0., maxCumuDilateStrainOcta = 0.,
           cumuTranslateStrainOcta = 0., prePPZStrainOcta = 0., oppoPrePPZStrainOcta = 0.;
    double damage = 0.;

    // updatedTrialStress: set at the start of every sub-increment; its volume is kept in the
    // state (UPDATEDVOL) for OpenSees' tangent (Params::tangentFromUpdated).
    soil::T2 updatedTrialStress;
    double updatedVolume = 0.;
    bool updatedSet = false;  // set in this call

    // OpenSees' static workspaces that carry values within one call.
    soil::T2 strainRate, subStrainRate, trialStrain;
    double modulusFactor = 0.;

    FEMORAX_HD Point(const Params& p_, const Ctx& ctx_, Strided<const double> C_, Strided<double> T_)
        : p(p_), ctx(ctx_), C(C_), T(T_) {}

    // --- surfaces ---------------------------------------------------------------------
    FEMORAX_HD void center(int i, double* out) const {
      if (i == 0) {
        soil::vzero(out);
        return;
      }
      const int k = STATE::CENTERS + 6 * (i - 1);
      if (centers_from_committed) {
        for (int c = 0; c < 6; ++c) out[c] = C[k + c];
      } else {
        for (int c = 0; c < 6; ++c) out[c] = T[k + c];
      }
    }
    FEMORAX_HD void setCenter(int i, const double* v) {
      const int k = STATE::CENTERS + 6 * (i - 1);
      for (int c = 0; c < 6; ++c) T[k + c] = v[c];
      moved |= Moved::one(i);
    }

    // The trial value of history tensor h (PPZPivot, PPZCenter), and the changes of the history values.
    FEMORAX_HD soil::T2 history(int h) const {
      soil::T2 v;
      v.load(T, history_offset(h));
      return v;
    }
    FEMORAX_HD void setHistory(int h, const soil::T2& v) {
      v.store(T, history_offset(h));
      moved |= Moved::extra(h);
    }
    FEMORAX_HD void setHistory6(int h, const double* v) {
      const int k = history_offset(h);
      for (int c = 0; c < 6; ++c) T[k + c] = v[c];
      moved |= Moved::extra(h);
    }
    // strainRate.dev . PivotStrainRate, the committed one's
    FEMORAX_HD double pivotRateDot() const {
      double rate[6];
      for (int c = 0; c < 6; ++c) rate[c] = C[STATE::PIVOTSTRAINRATE + c];
      return soil::ddot(strainRate.dev, rate);
    }
    // stress0 of the point: the trial buffer's, or the committed one's for contraction_factor.
    FEMORAX_HD double stress0(int i) const {
      return centers_from_committed ? C[STATE::STRESS0 + i] : T[STATE::STRESS0 + i];
    }

    FEMORAX_HD void load_committed() {
      currentStress.load(C, STATE::STRESS);
      currentStrain.load_t2(C, STATE::STRAIN);
      committedActiveSurf = static_cast<int>(C[STATE::ACTIVE]);
      e2p = static_cast<int>(C[STATE::E2P]);
      maxPress = C[STATE::MAXPRESS];
      damage = C[STATE::DAMAGE];
      updatedVolume = C[STATE::UPDATEDVOL];
      activeSurfaceNum = committedActiveSurf;
    }

    // The plastic values, which only the corrector reads (an elastic update leaves them; STATE::GEN). The trial
    // plastic values start as the committed ones (getStress copies them).
    FEMORAX_HD void load_plastic() {
      pressureD = C[STATE::PRESSURED];
      onPPZ = static_cast<int>(C[STATE::ONPPZ]);
      PPZSize = C[STATE::PPZSIZE];
      cumuDilateStrainOcta = C[STATE::CUMUDILATE];
      maxCumuDilateStrainOcta = C[STATE::MAXCUMUDILATE];
      cumuTranslateStrainOcta = C[STATE::CUMUTRANSLATE];
      prePPZStrainOcta = C[STATE::PREPPZ];
      oppoPrePPZStrainOcta = C[STATE::OPPOPREPPZ];
    }

    // setTrialStrain: strainRate = strain - currentStrain (engineering, stored as tensor).
    FEMORAX_HD void setTrialStrain(const double* strain) {
      double workV6[6], cs[6];
      soil::vcopy(workV6, strain);
      currentStrain.t2_engr(cs);
      soil::vsub_eq(workV6, cs);
      strainRate.set(workV6, 1);
    }

    // updatedTrialStress = stress (the start of a sub-increment).
    FEMORAX_HD void setUpdated(const soil::T2& stress) {
      updatedTrialStress = stress;
      updatedVolume = stress.volume();
      updatedSet = true;
    }

    // --- predict / correct ------------------------------------------------------------
    // Everything of getStress up to the elastic-or-plastic decision. Returns true if the
    // sub-increment loop must run.
    // copy_centers: copy even when the trial's generation says it holds the committed centers (the compacted path's
    // corrector, whose predictor pass may have moved a center without finishing).
    FEMORAX_HD bool predict(const double* eps, bool copy_centers = false) {
      load_committed();
      setTrialStrain(eps);
      const int loadStage = p.loadStage;
      const int numOfSurfaces = p.numOfSurfaces;
      // theSurfaces = committedSurfaces (OpenSees: in getStress, after elast2Plast; here
      // first, so that elast2Plast works on the copy: see the header).
      // Skipped when the trial holds them already (STATE::GEN).
      gen_c = C[STATE::GEN];
      gen_t = T[STATE::GEN];
      const std::uint64_t copy =
          copy_centers ? Moved::all() : Moved::to_copy(gen_c, gen_t, C, T, STATE::MOVED);
      if (copy != 0) {
        inner_for(ctx, numOfSurfaces, [&](int s) {
          if (!Moved::has(copy, s + 1)) return;
          const int k = STATE::CENTERS + 6 * s;
          soil::copy_values<6>(C, T, k);
        });
        for (int h = 0; h < HISTORY; ++h) {
          if (!Moved::has_extra(copy, h)) continue;
          if (h < 2) soil::copy_values<soil::T2::SIZE>(C, T, history_offset(h));
          else soil::copy_values<6>(C, T, history_offset(h));
        }
      }
      if (loadStage == 1 && e2p == 0) {
        elast2Plast();
        setHistory6(kStress0, currentStress.t2);  // stress0 = currentStress.t2Vector()
      }

      if (loadStage != 1) {  // linear elastic: getTangent, then currentStress + D rate
        double D[6][6];
        elastic_tangent(p, 1.0, D);
        double workV6[6], rate[6];
        soil::vcopy(workV6, currentStress.t2);
        strainRate.t2_engr(rate);
        // addMatrixVector(1.0, theTangent, rate, 1.0): column by column
        for (int i = 0; i < 6; i++)
          for (int j = 0; j < 6; j++) workV6[j] += D[j][i] * rate[i];
        trialStress.set(workV6);
        return false;
      }
      activeSurfaceNum = committedActiveSurf;
      subStrainRate = strainRate;
      setTrialStress(currentStress, getModulusFactor(currentStress));
      if (activeSurfaceNum > 0 && isLoadReversal(currentStress)) {
        updateInnerSurface();
        activeSurfaceNum = 0;
      }
      if (activeSurfaceNum == 0 && !isCrossingNextSurface()) {
        double workV6[6];
        soil::vcopy(workV6, currentStrain.t2);
        soil::add_vector(workV6, 1.0, strainRate.t2, 1.0);
        trialStrain.set(workV6);
        return false;
      }
      return true;
    }

    // The sub-increment loop of getStress.
    FEMORAX_HD void correct() {
      load_plastic();
      corrected = true;
      int is;
      int numSubIncre = setSubStrainRate();
      for (int i = 0; i < numSubIncre; i++) {
        double workV6[6];
        soil::vcopy(workV6, currentStrain.t2);
        soil::add_vector(workV6, 1.0, subStrainRate.t2, (i + 1));
        trialStrain.set(workV6);

        if (i == 0) {
          setUpdated(currentStress);
          setTrialStress(currentStress, modulusFactor);  // the predictor's
          is = isLoadReversal(currentStress);
        } else {
          setUpdated(trialStress);
          soil::T2 workT2V;
          workT2V.set(trialStress.t2);
          setTrialStress(trialStress, getModulusFactor(trialStress));
          is = isLoadReversal(workT2V);
        }
        if (activeSurfaceNum > 0 && is) {
          updateInnerSurface();
          activeSurfaceNum = 0;
        }
        if (activeSurfaceNum == 0 && !isCrossingNextSurface()) continue;
        if (activeSurfaceNum == 0) activeSurfaceNum++;
        stressCorrection(0);
        updateActiveSurface();

        const double refBulkModulus = p.refBulkModulus;
        // modulusFactor was calculated in setTrialStress
        double B = refBulkModulus * modulusFactor;
        pressureD += 3. * subStrainRate.volume() - (trialStress.volume() - updatedTrialStress.volume()) / B;
        if (pressureD < 0.) pressureD = 0.;
      }
    }

    // --- finish: the tangent, the trial buffer, the outputs ---------------------------
    FEMORAX_HD void finish(double* sig, double (*D)[NSTRAIN]) {
      getTangent(D);
      for (int i = 0; i < 6; ++i) sig[i] = trialStress.t2[i];
      if (!ok) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < 6; ++i) sig[i] = nan;
      }
      // commitState: currentStress = trialStress; currentStrain += strainRate; in the
      // plastic stage the plastic values and maxPress.
      double workV6[6];
      soil::vcopy(workV6, currentStrain.t2);
      soil::vadd_eq(workV6, strainRate.t2);
      soil::T2 strainAtCommit;
      strainAtCommit.set(workV6);
      trialStress.store(T, STATE::STRESS);
      strainAtCommit.store_t2(T, STATE::STRAIN);
      const bool changed = moved != 0 || corrected;
      const double gen = changed ? gen_c + 1.0 : gen_c;
      if (changed || gen != gen_t) {  // an elastic point whose trial holds its values writes nothing
        T[STATE::GEN] = gen;
        T[STATE::MOVED] = changed ? static_cast<double>(moved) : C[STATE::MOVED];
      }
      if (corrected) {
        store_trial_values();
      } else {
        // The plastic values stay the committed ones (an elastic update), copied unless the trial holds them
        // (STATE::GEN); the centers were copied in predict.
        if (gen_t != gen_c) {
          soil::copy_values<STATE::MAXPRESS - STATE::PRESSURED>(C, T, STATE::PRESSURED);
        }
        T[STATE::ACTIVE] = p.loadStage == 1 ? static_cast<double>(activeSurfaceNum) : C[STATE::ACTIVE];
      }
      if (p.loadStage == 1) {
        double mp = maxPress;
        if (trialStress.volume() < mp) mp = trialStress.volume();
        T[STATE::MAXPRESS] = mp;
        T[STATE::E2P] = e2p;
        // Not committed by OpenSees, kept across calls (see the header).
        T[STATE::DAMAGE] = damage;
        T[STATE::UPDATEDVOL] = updatedVolume;
      } else {
        // OpenSees: commitState copies these only in the plastic stage; the elastic stage changes neither damage
        // nor updatedTrialStress.
        T[STATE::MAXPRESS] = C[STATE::MAXPRESS];
        T[STATE::E2P] = C[STATE::E2P];
        T[STATE::DAMAGE] = C[STATE::DAMAGE];
        T[STATE::UPDATEDVOL] = C[STATE::UPDATEDVOL];
      }
    }

    FEMORAX_HD void store_trial_values() {
      T[STATE::ACTIVE] = activeSurfaceNum;
      T[STATE::PRESSURED] = pressureD;
      T[STATE::ONPPZ] = onPPZ;
      T[STATE::PPZSIZE] = PPZSize;
      T[STATE::CUMUDILATE] = cumuDilateStrainOcta;
      T[STATE::MAXCUMUDILATE] = maxCumuDilateStrainOcta;
      T[STATE::CUMUTRANSLATE] = cumuTranslateStrainOcta;
      T[STATE::PREPPZ] = prePPZStrainOcta;
      T[STATE::OPPOPREPPZ] = oppoPrePPZStrainOcta;
    }

    // --- OpenSees' member functions -----------------------------------------------------
    FEMORAX_HD void elast2Plast() {
      const int loadStage = p.loadStage;
      const int numOfSurfaces = p.numOfSurfaces;
      if (loadStage != 1 || e2p == 1) return;
      e2p = 1;
      if (currentStress.volume() > 0.) {
        // setData(currentStress.deviator(), 0): the int overload (isEngrgStrain = 0).
        double d[6];
        soil::vcopy(d, currentStress.dev);
        currentStress.set(d, 0);
      }
      if (currentStress.deviator_length() == 0.) return;
      // Find active surface (committedSurfaces = the trial buffer's copy here)
      while (yieldFunc(currentStress, ++committedActiveSurf) > 0) {
        if (committedActiveSurf == numOfSurfaces) {
          deviatorScaling(currentStress, numOfSurfaces);
          initSurfaceUpdate();
          return;
        }
      }
      committedActiveSurf--;
      initSurfaceUpdate();
    }

    FEMORAX_HD double yieldFunc(const soil::T2& stress, int surface_num) const {
      const double residualPress = p.residualPress;
      double coneHeight = stress.volume() - residualPress;
      double workV6[6], c[6];
      soil::vcopy(workV6, stress.dev);
      center(surface_num, c);
      soil::add_vector(workV6, 1.0, c, -coneHeight);
      double sz = p.size[surface_num] * coneHeight;
      return 3. / 2. * soil::ddot(workV6, workV6) - sz * sz;
    }

    // deviatorScaling, its tail recursion as a loop.
    FEMORAX_HD void deviatorScaling(soil::T2& stress, int surfaceNum) {
      const double residualPress = p.residualPress;
      const int numOfSurfaces = p.numOfSurfaces;
      for (int iter = 0; iter < 100000; ++iter) {
        double diff = yieldFunc(stress, surfaceNum);
        double coneHeight = stress.volume() - residualPress;
        if (surfaceNum < numOfSurfaces && diff < 0.) {
          double sz = -p.size[surfaceNum] * coneHeight;
          double deviaSz = std::sqrt(sz * sz + diff);
          double devia[6], workV6[6], c[6];
          soil::vcopy(devia, stress.dev);
          soil::vcopy(workV6, devia);
          center(surfaceNum, c);
          soil::add_vector(workV6, 1.0, c, -coneHeight);
          double coeff = (sz - deviaSz) / deviaSz;
          if (coeff < 1.e-13) coeff = 1.e-13;
          soil::add_vector(devia, 1.0, workV6, coeff);
          stress.set_dev(devia, stress.volume());
          continue;  // deviatorScaling(stress, surfaces, surfaceNum)
        }
        if (surfaceNum == numOfSurfaces && std::fabs(diff) > soil::LOW_LIMIT) {
          double sz = -p.size[surfaceNum] * coneHeight;
          double workV6[6];
          soil::vcopy(workV6, stress.dev);
          soil::vmul_eq(workV6, sz / std::sqrt(diff + sz * sz));
          stress.set_dev(workV6, stress.volume());
        }
        return;
      }
      ok = false;  // OpenSees would recurse until the stack overflows
    }

    FEMORAX_HD void initSurfaceUpdate() {
      const double residualPress = p.residualPress;
      const int numOfSurfaces = p.numOfSurfaces;
      if (committedActiveSurf == 0) return;
      double coneHeight = -(currentStress.volume() - residualPress);
      double devia[6];
      soil::vcopy(devia, currentStress.dev);
      double Ms = std::sqrt(3. / 2. * soil::ddot(devia, devia));
      if (committedActiveSurf < numOfSurfaces) {  // failure surface can't move
        double workV6[6] = {};
        soil::add_vector(workV6, 0.0, devia, (1. - p.size[committedActiveSurf] * coneHeight / Ms));
        soil::vdiv_eq(workV6, -coneHeight);
        setCenter(committedActiveSurf, workV6);
      }
      // committedSurfaces[i] and theSurfaces[i]: the same buffer here.
      moved |= Moved::first(committedActiveSurf - 1);  // before the loop, so every lane marks them
      inner_for(ctx, committedActiveSurf - 1, [&](int k) {
        const int i = k + 1;
        double workV6[6] = {};
        soil::add_vector(workV6, 0.0, devia, (1. - p.size[i] * coneHeight / Ms));
        soil::vdiv_eq(workV6, -coneHeight);
        setCenter(i, workV6);
      });
      activeSurfaceNum = committedActiveSurf;
    }

    FEMORAX_HD double getModulusFactor(const soil::T2& stress) const { return modulusFactorOf(stress.volume()); }
    FEMORAX_HD double modulusFactorOf(double volume) const {
      const double residualPress = p.residualPress;
      const double refPressure = p.refPressure;
      const double pressDependCoeff = p.pressDependCoeff;
      double conHeig = volume - residualPress;
      double scale = conHeig / (refPressure - residualPress);
      scale = std::pow(scale, pressDependCoeff);
      return (1.e-10 > scale) ? 1.e-10 : scale;
    }

    // setTrialStress (OpenSees' volumetric-plasticity term needs Hv != 0; Hv is 0 here).
    // factor: getModulusFactor(stress_in), which the caller may have already.
    FEMORAX_HD void setTrialStress(const soil::T2& stress_in, double factor) {
      const soil::T2 stress = stress_in;  // may be trialStress itself
      const double refShearModulus = p.refShearModulus;
      const double refBulkModulus = p.refBulkModulus;
      modulusFactor = factor;
      double workV6[6];
      soil::vcopy(workV6, stress.dev);
      soil::add_vector(workV6, 1.0, subStrainRate.dev, 2 * refShearModulus * modulusFactor);
      double B = refBulkModulus * modulusFactor;
      double volume = stress.volume() + subStrainRate.volume() * 3. * B;
      if (volume > 0.) volume = 0.;
      trialStress.set_dev(workV6, volume);
    }

    FEMORAX_HD int setSubStrainRate() {
      const double residualPress = p.residualPress;
      const double refShearModulus = p.refShearModulus;
      const int numOfSurfaces = p.numOfSurfaces;
      // OpenSees: "if (activeSurfaceNum==numOfSurfaces) return 1;" is commented out.
      if (strainRate.is_zero()) return 0;

      double elast_plast_modulus;
      double conHeig = -(currentStress.volume() - residualPress);
      double factor = modulusFactor;  // of currentStress: the predictor's
      if (activeSurfaceNum == 0) elast_plast_modulus = 2 * refShearModulus * factor;
      else {
        double plast_modulus = p.modulus[activeSurfaceNum] * factor;
        elast_plast_modulus = 2 * refShearModulus * factor * plast_modulus / (2 * refShearModulus * factor + plast_modulus);
      }
      double workV6[6] = {};
      soil::add_vector(workV6, 0.0, strainRate.dev, elast_plast_modulus);
      soil::T2 workT2V;
      workT2V.set(workV6, 0);

      double singleCross = p.size[numOfSurfaces] * conHeig / numOfSurfaces;
      double totalCross = 3. * workT2V.octahedral_shear() / std::sqrt(2.);
      int numOfSub = to_int(totalCross / singleCross + 1);
      if (numOfSub > numOfSurfaces) numOfSub = numOfSurfaces;

      int numOfSub1 = to_int(strainRate.octahedral_shear(1) / 1.0e-5);
      int numOfSub2 = to_int(strainRate.volume() / 1.e-5);
      if (numOfSub1 > numOfSub) numOfSub = numOfSub1;
      if (numOfSub2 > numOfSub) numOfSub = numOfSub2;

      soil::add_vector(workV6, 0.0, strainRate.t2, 1.0 / numOfSub);
      subStrainRate.set(workV6);
      return numOfSub;
    }

    // double -> int as C++ truncation; values outside int are clamped (OpenSees' conversion
    // is undefined there).
    FEMORAX_HD static int to_int(double x) {
      if (!(x == x)) return 0;
      if (x >= 2147483647.0) return 2147483647;
      if (x <= -2147483648.0) return -2147483647 - 1;
      return static_cast<int>(x);
    }

    FEMORAX_HD void getContactStress(soil::T2& contactStress) const {
      const double residualPress = p.residualPress;
      double conHeig = trialStress.volume() - residualPress;
      double c[6], workV6[6];
      center(activeSurfaceNum, c);
      soil::vcopy(workV6, trialStress.dev);
      soil::add_vector(workV6, 1.0, c, -conHeig);
      double Ms = std::sqrt(3. / 2. * soil::ddot(workV6, workV6));
      soil::add_vector(workV6, p.size[activeSurfaceNum] * (-conHeig) / Ms, c, conHeig);
      contactStress.set_dev(workV6, trialStress.volume());
    }

    FEMORAX_HD int isLoadReversal(const soil::T2& stress) const {
      if (activeSurfaceNum == 0) return 0;
      soil::T2 workT2V;
      getSurfaceNormal(stress, workT2V);
      double workV6[6];
      soil::vcopy(workV6, trialStress.t2);
      soil::vsub_eq(workV6, currentStress.t2);
      if (soil::ddot(workV6, workT2V.t2) < 0) return 1;
      return 0;
    }

    FEMORAX_HD void getSurfaceNormal(const soil::T2& stress, soil::T2& normal) const {
      const double residualPress = p.residualPress;
      double conHeig = stress.volume() - residualPress;
      double workV6[6], c[6];
      soil::vcopy(workV6, stress.dev);
      center(activeSurfaceNum, c);
      double sz = p.size[activeSurfaceNum];
      double volume = conHeig * (soil::ddot(c, c) - 2. / 3. * sz * sz) - soil::ddot(workV6, c);
      soil::add_vector(workV6, 1.0, c, -conHeig);
      soil::vmul_eq(workV6, 3.0);
      soil::T2 workT2V;
      workT2V.set_dev(workV6, volume);
      double u[6];
      workT2V.unit_t2(u);
      normal.set(u);
    }

    FEMORAX_HD double getPlasticPotential(const soil::T2& contactStress, const soil::T2& surfaceNormal) {
      (void)surfaceNormal;
      const double residualPress = p.residualPress;
      const double stressRatioPT = p.stressRatioPT;
      const double contractParam1 = p.contractParam1;
      const double contractParam2 = p.contractParam2;
      const double contractParam3 = p.contractParam3;
      const double dilateParam1 = p.dilateParam1;
      const double dilateParam2 = p.dilateParam2;
      const double pAtm = p.pAtm;  // per material (docs/deviations.md)

      double plasticPotential, contractRule, shearLoading, angle;

      double contactRatio = contactStress.deviator_ratio(residualPress);
      double factorPT = contactRatio / stressRatioPT;

      double C_ = ContractionFactorC();

      double currentRatio = updatedTrialStress.deviator_ratio(residualPress);
      double trialRatio = trialStress.deviator_ratio(residualPress);
      shearLoading = soil::ddot(updatedTrialStress.dev, trialStress.dev);

      if (factorPT >= 1. && trialRatio >= currentRatio && shearLoading >= 0.) {  // dilation
        updatePPZ(contactStress);
        if (onPPZ == 1)
          plasticPotential = 0.;
        else if (onPPZ == 2) {
          factorPT -= 1.0;
          const double dilateParam3 = p.dilateParam3;
          double ppp = std::pow((std::fabs(contactStress.volume()) + std::fabs(residualPress)) / pAtm, -dilateParam3);
          plasticPotential =
              ppp * factorPT * (factorPT) * (dilateParam1 + std::pow(cumuDilateStrainOcta, dilateParam2));
          if (plasticPotential < 0.) plasticPotential = -plasticPotential;
          if (plasticPotential > 5.0e4) plasticPotential = 5.0e4;
        } else {  // OpenSees: "FATAL: Wrong onPPZ value", exit (updatePPZ leaves 1 or 2)
          ok = false;
          plasticPotential = 0.;
        }
      } else {  // contraction
        if (currentRatio == 0.) angle = 1.0;
        else {
          double workV6[6], w2[6];
          soil::vcopy(workV6, trialStress.dev);
          soil::vdiv_eq(workV6, (std::fabs(trialStress.volume()) + std::fabs(residualPress)));
          // workV6 -= updatedTrialStress.deviator()/(...): a divided copy, then subtracted
          soil::vcopy(w2, updatedTrialStress.dev);
          soil::vdiv_eq(w2, (std::fabs(updatedTrialStress.volume()) + std::fabs(residualPress)));
          soil::vsub_eq(workV6, w2);
          soil::T2 workT2V;
          workT2V.set(workV6);  // T2Vector(workV6)
          if (workT2V.deviator_length() == 0.) angle = 1.0;
          else
            angle = (soil::ddot(updatedTrialStress.dev, workV6)) / workT2V.deviator_length() /
                    updatedTrialStress.deviator_length();
        }
        factorPT = factorPT * angle - 1.0;

        contractRule = std::pow((std::fabs(contactStress.volume()) + std::fabs(residualPress)) / pAtm, contractParam3);
        if (contractRule < 0.1) contractRule = 0.1;

        plasticPotential =
            -(factorPT) * (factorPT) * (contractParam1 + maxCumuDilateStrainOcta * contractParam2) * contractRule;

        // PDMY03
        plasticPotential *= C_;

        if (plasticPotential > 0.) plasticPotential = -plasticPotential;
        if (onPPZ > 0) onPPZ = 0;
        if (onPPZ != -1) PPZTranslation(contactStress);
      }

      if (isCriticalState(contactStress)) plasticPotential = 0;
      return plasticPotential;
    }

    // The contraction factor of the static shear ratio at the switch (CSR0, from stress0)
    // and the committed one (CSR), both over the confinement at the switch:
    // C = (1 + (|CSR - CSR0| cd)^3) (1 + ce CSR0)^2. The shear ratio: tau23 and tau13 (the
    // horizontal plane, z vertical); with cFactorAllShears also tau12, as OpenSees.
    FEMORAX_HD double ContractionFactorC() const {
      const double residualPress = p.residualPress;
      const double cd = p.contractParam4;
      const double ce = p.contractParam5;

      // Start - by Arash K.
      double sig110 = stress0(0);
      double sig220 = stress0(1);
      double sig330 = stress0(2);
      double tau120 = stress0(3);
      double tau230 = stress0(4);
      double tau130 = stress0(5);
      double factorP0 = std::fabs(sig110 + sig220 + sig330) / 3 + std::fabs(residualPress);
      const double tau120sq = p.cFactorAllShears ? tau120 * tau120 : 0.0;  // 0 + x is x: OpenSees' bits with 1
      double factorCSR0 = std::pow(tau120sq + tau230 * tau230 + tau130 * tau130, 0.5) / factorP0;

      const double* stress = currentStress.t2;
      double tau12 = stress[3];
      double tau23 = stress[4];
      double tau13 = stress[5];
      const double tau12sq = p.cFactorAllShears ? tau12 * tau12 : 0.0;
      double factorCSR = std::pow(tau12sq + tau23 * tau23 + tau13 * tau13, 0.5) / factorP0;

      double C_ = (1.0 + std::pow(std::fabs(factorCSR - factorCSR0) * cd, 3.0)) * std::pow(1.0 + ce * factorCSR0, 2.0);
      // End
      return C_;
    }

    FEMORAX_HD int isCriticalState(const soil::T2& stress) const {
      const double einit = p.einit;
      const double volLimit1 = p.volLimit1;
      const double volLimit2 = p.volLimit2;
      const double volLimit3 = p.volLimit3;
      const double pAtm = p.pAtm;  // per material (docs/deviations.md)

      double vol = trialStrain.volume() * 3.0;
      double etria = einit + vol + vol * einit;
      vol = currentStrain.volume() * 3.0;
      double ecurr = einit + vol + vol * einit;

      double ecr1, ecr2;
      if (volLimit3 != 0.) {
        ecr1 = volLimit1 - volLimit2 * std::pow(std::fabs(-stress.volume() / pAtm), volLimit3);
        ecr2 = volLimit1 - volLimit2 * std::pow(std::fabs(-updatedTrialStress.volume() / pAtm), volLimit3);
      } else {
        ecr1 = volLimit1 - volLimit2 * std::log(std::fabs(-stress.volume() / pAtm));
        ecr2 = volLimit1 - volLimit2 * std::log(std::fabs(-updatedTrialStress.volume() / pAtm));
      }

      if (ecurr < ecr2 && etria < ecr1) return 0;
      if (ecurr > ecr2 && etria > ecr1) return 0;
      return 1;
    }

    // damage = ((maxPress - p') / (maxPress - residualPress))^(1/4), 0 when not positive.
    FEMORAX_HD double damageOfConfinement() const {
      const double residualPress = p.residualPress;
      double d = 0.0;
      if ((maxPress - currentStress.volume()) / (maxPress - residualPress) > 0.)
        d = std::pow((maxPress - currentStress.volume()) / (maxPress - residualPress), 0.25);
      return d;
    }

    FEMORAX_HD void updatePPZ(const soil::T2& contactStress) {
      const double liquefyParam1 = p.liquefyParam1;
      const double residualPress = p.residualPress;
      const double refPressure = p.refPressure;
      const double pressDependCoeff = p.pressDependCoeff;
      soil::T2 workT2V;
      double workV6[6];

      // onPPZ=-1 may not be needed. can start with onPPZ=0  ****
      double temp = pivotRateDot();

      if (onPPZ < 1) damage = damageOfConfinement();

      // PPZ inactive if liquefyParam1==0.
      if (liquefyParam1 == 0. || (onPPZ < 1 && damage < 0.)) {
        if (onPPZ == 2) {
          setHistory(kPivot, trialStrain);
          cumuDilateStrainOcta += subStrainRate.octahedral_shear(1);
        } else if (onPPZ != 2) {
          onPPZ = 2;
          setHistory(kPivot, trialStrain);
          setHistory6(kPivotRate, strainRate.dev);
          if (temp < 0.) cumuDilateStrainOcta = 0.;
        }
        return;
      }

      // dilation: calc. cumulated dilative strain
      if (onPPZ == 2) {
        setHistory(kPivot, trialStrain);
        cumuDilateStrainOcta += subStrainRate.octahedral_shear(1);

        double zzz = 0.;
        if (damage > zzz) zzz = damage;
        maxCumuDilateStrainOcta += zzz * liquefyParam1 * subStrainRate.octahedral_shear(1);
        return;
      }

      if (onPPZ == -1 || onPPZ == 0) {
        // moved to the opposite direction, update prePPZStrainOcta and
        // oppoPrePPZStrainOcta (they are small values, may consider drop these
        // parameters altogether).
        if (temp < 0.) {
          double volume = -contactStress.volume();
          oppoPrePPZStrainOcta = prePPZStrainOcta;
          double ratio = (volume + residualPress) / (-refPressure + residualPress);
          ratio = std::pow(ratio, 1. - pressDependCoeff);
          prePPZStrainOcta = ratio * p.strainPTOcta;
          if (oppoPrePPZStrainOcta == 0.) oppoPrePPZStrainOcta = prePPZStrainOcta;
        }
      }

      PPZSize = (cumuTranslateStrainOcta + maxCumuDilateStrainOcta) / 2.;

      soil::T2 PPZCenter = history(kCenter);
      // calc. new PPZ center.
      if (onPPZ == 0 || (onPPZ == 1 && temp < 0.0)) {
        // new center lies on the vector of PPZPivot-PPZCenter,
        // its distance from PPZPivot is (PPZSize-cumuTranslateStrainOcta).
        const soil::T2 PPZPivot = history(kPivot);
        soil::vcopy(workV6, PPZPivot.t2);
        soil::add_vector(workV6, 1.0, PPZCenter.t2, -1.);
        workT2V.set(workV6);

        double coeff;
        if (workT2V.octahedral_shear(1) == 0.) coeff = 0.;
        else coeff = (PPZSize - cumuTranslateStrainOcta) / workT2V.octahedral_shear(1);
        soil::vcopy(workV6, PPZPivot.t2);
        soil::add_vector(workV6, 1.0, workT2V.t2, -coeff);
        PPZCenter.set(workV6);
        setHistory(kCenter, PPZCenter);
      }

      soil::vcopy(workV6, trialStrain.t2);
      soil::add_vector(workV6, 1.0, PPZCenter.t2, -1.);
      workT2V.set(workV6);

      // outside PPZ
      if (workT2V.octahedral_shear(1) > PPZSize) {
        // rezero cumuDilateStrainOcta only when load reverses
        // (partial unloading does not erase cumuDilateStrainOcta.
        cumuDilateStrainOcta = 0.;
        onPPZ = 2;
        setHistory(kPivot, trialStrain);
        setHistory6(kPivotRate, strainRate.dev);
        cumuTranslateStrainOcta = 0.;
      } else {  // inside PPZ
        if (onPPZ == 0 || onPPZ == 1) PPZTranslation(contactStress);
        if (onPPZ == -1 || onPPZ == 0) onPPZ = 1;
      }
    }

    FEMORAX_HD void PPZTranslation(const soil::T2& contactStress) {
      (void)contactStress;
      const double liquefyParam1 = p.liquefyParam1;
      const double liquefyParam2 = p.liquefyParam2;

      if (liquefyParam1 == 0.) return;

      // Amount of translation is proportional to the amount of previous unloading,
      // and is also limited by the amount of previous dilation (no translation
      // if there was no dilation), as damage is really caused by dilation.
      damage = damageOfConfinement();

      double zzz = 0.;
      if (damage > zzz) zzz = damage;

      double temp = pivotRateDot();

      if (temp < 0.0) {  // update only when load reverses
        double workV6[6];
        soil::vcopy(workV6, trialStrain.dev);
        soil::vsub_eq(workV6, history(kPivot).dev);
        soil::T2 workT2V;
        workT2V.set(workV6);

        temp = workT2V.octahedral_shear(1);
        if (cumuTranslateStrainOcta < zzz * liquefyParam2 * temp) cumuTranslateStrainOcta = zzz * liquefyParam2 * temp;
      }
    }

    // getLoadingFunc: changes the plastic potential (a pointer in OpenSees), which the stress
    // correction then uses.
    FEMORAX_HD double getLoadingFunc(const soil::T2& contactStress, const soil::T2& surfaceNormal,
                                     double* plasticPotential, int crossedSurface) const {
      const int numOfSurfaces = p.numOfSurfaces;
      const double refShearModulus = p.refShearModulus;
      const double refBulkModulus = p.refBulkModulus;

      double loadingFunc, limit;
      double modul = p.modulus[activeSurfaceNum];
      double temp1 = 2. * refShearModulus * modulusFactor * soil::ddot(surfaceNormal.dev, surfaceNormal.dev);
      double temp2 = 9. * refBulkModulus * modulusFactor * surfaceNormal.volume() * (*plasticPotential);

      // for the first crossing
      double temp = temp1 + temp2 + modul * modulusFactor;
      if (activeSurfaceNum == numOfSurfaces) limit = p.modulus[activeSurfaceNum - 1] * modulusFactor / 2.;
      else limit = modul * modulusFactor / 2.;
      if (temp < limit) {
        (*plasticPotential) = (temp2 + limit - temp) / (9. * refBulkModulus * modulusFactor * surfaceNormal.volume());
        temp = limit;
      }
      double workV6[6];
      soil::vcopy(workV6, trialStress.dev);
      soil::vsub_eq(workV6, contactStress.dev);
      loadingFunc = soil::ddot(surfaceNormal.t2, workV6) / temp;

      if (loadingFunc < 0.) loadingFunc = 0;

      // for more than one crossing
      if (crossedSurface) {
        temp = (p.modulus[activeSurfaceNum - 1] - modul) / p.modulus[activeSurfaceNum - 1];
        loadingFunc *= temp;
      }
      return loadingFunc;
    }

    // stressCorrection, its tail recursion as a loop (OpenSees returns 0 always).
    FEMORAX_HD int stressCorrection(int crossedSurface) {
      const double refShearModulus = p.refShearModulus;
      const double refBulkModulus = p.refBulkModulus;
      for (;;) {
        soil::T2 contactStress, surfNormal;
        getContactStress(contactStress);
        getSurfaceNormal(contactStress, surfNormal);
        double plasticPotential = getPlasticPotential(contactStress, surfNormal);
        double tVolume = trialStress.volume();
        double loadingFunc = getLoadingFunc(contactStress, surfNormal, &plasticPotential, crossedSurface);
        double volume = tVolume - plasticPotential * 3 * refBulkModulus * modulusFactor * loadingFunc;

        double workV6[6];
        soil::vcopy(workV6, trialStress.dev);

        if (volume > 0. && volume != tVolume) {
          double coeff = tVolume / (tVolume - volume);
          coeff *= -2 * refShearModulus * modulusFactor * loadingFunc;
          soil::add_vector(workV6, 1.0, surfNormal.dev, coeff);
          volume = 0.;
        } else if (volume > 0.) {
          volume = 0.;
        } else {
          double coeff = -2 * refShearModulus * modulusFactor * loadingFunc;
          soil::add_vector(workV6, 1.0, surfNormal.dev, coeff);
        }
        trialStress.set_dev(workV6, volume);
        deviatorScaling(trialStress, activeSurfaceNum);

        if (isCrossingNextSurface()) {
          activeSurfaceNum++;
          crossedSurface = 1;  // return stressCorrection(1)
          continue;
        }
        return 0;
      }
    }

    FEMORAX_HD void updateActiveSurface() {
      const double residualPress = p.residualPress;
      const int numOfSurfaces = p.numOfSurfaces;
      if (activeSurfaceNum == numOfSurfaces) return;

      double A, B, Cc, X;
      double t1[6], t2[6], center_[6], outcenter[6], workV6[6];
      double conHeig = trialStress.volume() - residualPress;
      center(activeSurfaceNum, center_);
      double size = p.size[activeSurfaceNum];
      center(activeSurfaceNum + 1, outcenter);
      double outsize = p.size[activeSurfaceNum + 1];

      soil::vcopy(t1, trialStress.dev);
      soil::add_vector(t1, 1.0, center_, -conHeig);
      soil::vcopy(t2, center_);
      soil::vsub_eq(t2, outcenter);
      soil::vmul_eq(t2, conHeig);

      A = soil::ddot(t1, t1);
      B = 2. * soil::ddot(t1, t2);
      Cc = soil::ddot(t2, t2) - 2. / 3. * outsize * outsize * conHeig * conHeig;
      X = soil::second_order_eqn(A, B, Cc, 0, ok);
      if (std::fabs(X - 1.) < soil::LOW_LIMIT) X = 1.;
      if (X < 1.) return;

      soil::add_vector(workV6, 0.0, t1, X);
      soil::add_vector(workV6, 1.0, center_, conHeig);
      soil::vmul_eq(workV6, (1.0 - size / outsize));
      soil::vcopy(t2, center_);
      soil::add_vector(t2, 1.0, outcenter, -size / outsize);
      soil::vmul_eq(t2, conHeig);
      soil::vsub_eq(workV6, t2);

      soil::T2 workT2V;
      workT2V.set(workV6);
      if (workT2V.deviator_length() < soil::LOW_LIMIT) return;

      soil::vcopy(workV6, workT2V.dev);
      A = conHeig * conHeig * soil::ddot(workV6, workV6);
      B = 2 * conHeig * soil::ddot(t1, workV6);
      if (std::fabs(B) < soil::LOW_LIMIT) B = 0.;
      Cc = soil::ddot(t1, t1) - 2. / 3. * size * size * conHeig * conHeig;
      if (std::fabs(Cc) < soil::LOW_LIMIT || std::fabs(Cc) / soil::ddot(t1, t1) < soil::LOW_LIMIT) return;
      if (B > 0. || Cc < 0.) {  // OpenSees: "error in surface motion", exit
        ok = false;
        return;
      }
      X = soil::second_order_eqn(A, B, Cc, 1, ok);

      soil::add_vector(center_, 1.0, workV6, -X);
      setCenter(activeSurfaceNum, center_);
    }

    FEMORAX_HD void updateInnerSurface() {
      const double residualPress = p.residualPress;
      if (activeSurfaceNum <= 1) return;
      double devia[6], center_[6];
      double conHeig = currentStress.volume() - residualPress;
      soil::vcopy(devia, currentStress.dev);
      center(activeSurfaceNum, center_);
      double size = p.size[activeSurfaceNum];
      moved |= Moved::first(activeSurfaceNum - 1);  // before the loop, so every lane marks them
      inner_for(ctx, activeSurfaceNum - 1, [&](int k) {
        const int i = k + 1;
        double workV6[6] = {};
        soil::add_vector(workV6, 0.0, center_, conHeig);
        soil::vsub_eq(workV6, devia);
        soil::vmul_eq(workV6, p.size[i] / size);
        soil::vadd_eq(workV6, devia);
        soil::vdiv_eq(workV6, conHeig);
        setCenter(i, workV6);
      });
    }

    FEMORAX_HD int isCrossingNextSurface() const {
      const int numOfSurfaces = p.numOfSurfaces;
      if (activeSurfaceNum == numOfSurfaces) return 0;
      if (yieldFunc(trialStress, activeSurfaceNum + 1) > 0) return 1;
      return 0;
    }

    // getTangent (stage 0: elastic; stage 1: elastoplastic at the trial stress on the trial
    // active surface, as OpenSees). With no active surface, the elastic moduli at
    // updatedTrialStress: set in this call by the sub-increment loop; after the elastic path
    // the committed stress (OpenSees: the value an earlier call left, with
    // Params::tangentFromUpdated; see the header).
    FEMORAX_HD void getTangent(double (*D)[NSTRAIN]) {
      const int loadStage = p.loadStage;
      const double refShearModulus = p.refShearModulus;
      const double refBulkModulus = p.refBulkModulus;
      if (loadStage != 1) {
        elastic_tangent(p, 1.0, D);
        return;
      }
      double coeff1, coeff2;
      // The factor at the start of the last sub-increment (currentStress after an elastic step).
      double factor = modulusFactor;
      if (!updatedSet && p.tangentFromUpdated) factor = modulusFactorOf(updatedVolume);
      double shearModulus = factor * refShearModulus;
      double bulkModulus = factor * refBulkModulus;

      double workV6[6];
      if (loadStage != 0 && activeSurfaceNum > 0) {
        factor = getModulusFactor(trialStress);
        shearModulus = factor * refShearModulus;
        bulkModulus = factor * refBulkModulus;
        soil::T2 workT2V;
        getSurfaceNormal(trialStress, workT2V);
        soil::vcopy(workV6, workT2V.dev);
        double volume = workT2V.volume();
        double Ho = 9. * bulkModulus * volume * volume + 2. * shearModulus * soil::ddot(workV6, workV6);
        double plastModul = factor * p.modulus[activeSurfaceNum];
        coeff1 = 9. * bulkModulus * bulkModulus * volume * volume / (Ho + plastModul);
        coeff2 = 4. * shearModulus * shearModulus / (Ho + plastModul);
      } else {
        coeff1 = coeff2 = 0.;
        soil::vzero(workV6);
      }

      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
          D[i][j] = -coeff2 * workV6[i] * workV6[j];
          if (i == j) D[i][j] += shearModulus;
          if (i < 3 && j < 3 && i == j) D[i][j] += shearModulus;
          if (i < 3 && j < 3) D[i][j] += (bulkModulus - 2. * shearModulus / 3. - coeff1);
        }
    }
  };
};

}  // namespace femorax
