#pragma once

// PressureDependMultiYield02, three-dimensional form: Yang, Elgamal and Parra's multi-yield
// surface plasticity for pressure-sensitive soils, with the contraction and dilation rules and
// the liquefaction (PPZ) model of Elgamal et al. revised by Khosravifar (2017): contraction
// scaled by the confinement and the accumulated dilation, dilation scaled by the confinement,
// damage from the largest past confinement.
//
// Port of OpenSees SRC/material/nD/soil/PressureDependMultiYield02.cpp (with T2Vector.cpp and
// MultiYieldSurface.cpp: physics/common/t2_vector.hpp), OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea. Built on FemoraX's PressureDependMultiYield port
// (pressure_depend_multi_yield.hpp): the functions PressureDependMultiYield02.cpp shares with
// PressureDependMultiYield.cpp (setUpSurfaces, elast2Plast, yieldFunc, deviatorScaling,
// initSurfaceUpdate, getModulusFactor, getContactStress, isLoadReversal, getSurfaceNormal,
// updateActiveSurface, updateInnerSurface, isCrossingNextSurface) are copied from it, and the
// rest is ported from PressureDependMultiYield02.cpp. Function and variable names follow the
// original (getStress, setTrialStress, updatePPZ, PPZTranslation, updatedTrialStress,
// PivotStrainRate, damage, ...), and every operation keeps its order, so the two can be read
// side by side and agree bit for bit on host compilers that do not contract multiply-adds.
//
// What changes, and why (docs/deviations.md, "PressureDependMultiYield02"):
// - As in the PressureDependMultiYield port: the per-material static arrays are Params, the
//   static workspaces are locals (every workspace is written before it is read within one
//   call), pAtm is per material (OpenSees: one static pAtm, the last constructed material's),
//   elast2Plast runs on a copy of the committed state inside update, recursion is a loop, and
//   OpenSees' exit() on impossible states gives a NaN stress.
// - The yield surfaces are a fixed-size array of NS (a compile-time bucket) centers per point;
//   sizes and plastic moduli are in Params. OpenSees allows up to 100 surfaces.
// - updatedTrialStress (the stress at the start of the last sub-increment) is not part of
//   OpenSees' committed state, and getTangent reads it when the step ends with no active
//   surface. After an elastic step (getStress' elastic branch, which never sets it) OpenSees'
//   tangent therefore uses the moduli of a stress from an earlier step, or of a discarded
//   trial, or of a zero stress in a new material (about 4 % of the reference stiffness at the
//   first elastic step after the switch to the plastic stage). Here every stage-1 update starts
//   it at the committed stress, as the sub-increment loop would (its first sub-increment sets
//   it so): the tangent of an elastic step is then the derivative of its stress. FIX, marked
//   "FemoraX:" below; the stresses do not change.
// - damage is not committed in OpenSees either, and updatePPZ reads it (in dilation, onPPZ ==
//   2) from the last updatePPZ or PPZTranslation call that wrote it, which may be an earlier
//   step or a discarded trial. Here it is state, committed with the rest, so the update is a
//   function of the committed state; with one trial per commit (no discarded trials) this is
//   OpenSees' value exactly.
// - trialStress at the start of getStress (read by the Hv volumetric-plasticity terms of
//   setTrialStress) is OpenSees' previous trial stress; here the committed stress, its value
//   with one trial per commit.
// - Load stage 2 (elastic with the initial pressure, for u-p elements) is not supported; the
//   stages are 0 and 1. The members check, initPress and mGredu (updateParameter 12 and 13:
//   friction angle and cohesion changed at run time) are not ported.
//
// State per point (STATE layout below): committed and trial buffers of NSTATE doubles,
// 70 + 6 NS: four T2 tensors (13 each), the pivot strain rate (6), twelve scalars, NS surface
// centers. update writes every trial value, so commit is a swap of the buffers and revert costs
// nothing (OpenSees' getStress always restarts from the committed state; its
// revertToLastCommit is empty).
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

// The constructor's arguments in OpenSees' order, with the Tcl parser's defaults
// (nDMaterial PressureDependMultiYield02 tag nd rho refShearModul refBulkModul frictionAng
// peakShearStra refPress pressDependCoe PTAng contrac1 contrac3 dilat1 dilat3 [noYieldSurf=20
// [pairs] contrac2=5 dilat2=3 liquefac1=1 liquefac2=0 e=0.6 cs1=0.9 cs2=0.02 cs3=0.7 pa=101
// c=0.1 Hv=0 Pv=1]); the same for every surface bucket.
struct PressureDependMultiYield02Input {
  double rho, refShearModul, refBulkModul, frictionAng, peakShearStra, refPress, pressDependCoe,
      phaseTransformAng, contractionParam1, contractionParam3, dilationParam1, dilationParam3;
  int numberOfYieldSurf = 20;      // positive; with gredu, the number of user surfaces
  const double* gredu = nullptr;   // nullptr, or numberOfYieldSurf (gamma, G/Gmax) pairs
  double contractionParam2 = 5.0, dilationParam2 = 3.0, liquefactionParam1 = 1.0, liquefactionParam2 = 0.0,
         e = 0.6, volLimit1 = 0.9, volLimit2 = 0.02, volLimit3 = 0.7, atm = 101.0, cohesi = 0.1, hv = 0.0,
         pv = 1.0;
};

template <int NS>
struct PressureDependMultiYield02 {
  static_assert(NS >= 1 && NS <= 100, "OpenSees allows at most 100 yield surfaces");
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;
  static constexpr int MAX_SURFACES = NS;
  // Symmetric (OpenSees' non-symmetric form is commented out in getTangent); positive
  // semi-definite: the outermost surface has plastic modulus 0.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  static constexpr bool CONSTANT_TANGENT = false;

  // --- State layout (offsets in one buffer) -------------------------------------------
  struct STATE {
    static constexpr int STRESS = 0;            // currentStress / trialStress
    static constexpr int STRAIN = 10;           // currentStrain (6: t2; trial: the strain at commit)
    static constexpr int PPZPIVOT = 16;
    static constexpr int PPZCENTER = 26;
    static constexpr int PIVOTSTRAINRATE = 36;  // PivotStrainRate (6 values)
    static constexpr int ACTIVE = 42;           // activeSurfaceNum / committedActiveSurf
    static constexpr int PRESSURED = 43;
    static constexpr int ONPPZ = 44;
    static constexpr int PPZSIZE = 45;
    static constexpr int CUMUDILATE = 46;       // cumuDilateStrainOcta
    static constexpr int MAXCUMUDILATE = 47;    // maxCumuDilateStrainOcta
    static constexpr int CUMUTRANSLATE = 48;    // cumuTranslateStrainOcta
    static constexpr int PREPPZ = 49;           // prePPZStrainOcta
    static constexpr int OPPOPREPPZ = 50;       // oppoPrePPZStrainOcta
    static constexpr int MAXPRESS = 51;
    static constexpr int E2P = 52;
    static constexpr int DAMAGE = 53;           // damage (not committed in OpenSees: see the header)
    static constexpr int CENTERS = 54;          // surface i (1..NS): CENTERS + 6 (i - 1)
    // The generation of the buffer's surfaces and plastic values (not OpenSees'): the centers, the history values
    // (below), [PRESSURED, MAXPRESS) and DAMAGE, which only the corrector and a load reversal's updateInnerSurface
    // change. An update that runs the corrector or writes a center sets the trial's generation to the committed's plus
    // one, any other to the committed's. Both buffers start from initial_state (generation 1; a buffer of zeros has 0,
    // so it copies), and commit swaps them, so a trial whose generation equals the committed one holds the committed
    // values already: an elastic update then copies nothing and reads only the stress, the strain, ACTIVE, MAXPRESS
    // and E2P. The same values in every case. The update reads the generation before its first write and writes it
    // last: a lane-parallel update (not done: the header) would need the lanes to agree on it before any lane writes.
    static constexpr int GEN = CENTERS + 6 * NS;
    // The surfaces and history values in which the buffer differs from the generation before it (soil::MovedSurfaces):
    // an update whose trial is one generation behind or ahead copies those only.
    static constexpr int MOVED = GEN + 1;
  };
  static constexpr int NSTATE = STATE::MOVED + 1;
  // The history values, which few updates change (a dilation step's PPZPivot, PPZCenter, PivotStrainRate): they stay
  // in the trial buffer, read where they are used, and are copied from the committed one only when they moved, like
  // the surfaces. A yielding step then neither moves them nor holds them in registers.
  static constexpr int HISTORY = 3;
  static constexpr int kPivot = 0, kCenter = 1, kPivotRate = 2;
  FEMORAX_HD static int history_offset(int k) { return STATE::PPZPIVOT + soil::T2::SIZE * k; }
  using Moved = soil::MovedSurfaces<NS, HISTORY>;

  struct Params {
    int loadStage;      // 0 elastic, 1 plastic (updateMaterialStage)
    int numOfSurfaces;  // <= NS
    double rho, refShearModulus, refBulkModulus, frictionAngle, peakShearStrain;
    double refPressure;  // negative (compression), as OpenSees stores it
    double cohesion, pressDependCoeff, phaseTransfAngle, contractParam1, contractParam2, contractParam3,
        dilateParam1, dilateParam2, dilateParam3, liquefyParam1, liquefyParam2, einit, volLimit1, volLimit2,
        volLimit3, pAtm, Hv, Pv;
    double residualPress, stressRatioPT, strainPTOcta;  // from setUpSurfaces
    double size[NS + 1];     // surface sizes; [0] = 0 (OpenSees' unused surface)
    double modulus[NS + 1];  // plastic shear moduli; [0] = 0
  };

  using Input = PressureDependMultiYield02Input;

  enum Setup : int {
    Ok = 0,
    TooManySurfaces = 1,       // numberOfYieldSurf > NS (choose a larger bucket)
    InvalidFrictionAngle = 2,  // user surfaces: sin(phi) outside [0, 1] (OpenSees exits)
    NegativeModulus = 3,       // user surfaces: a plastic modulus <= 0 (OpenSees exits)
    TooFewPairs = 4,           // user surfaces: fewer than 2 pairs (OpenSees reads garbage)
    BadInput = 5,              // a value OpenSees treats as fatal
  };

  // Constructor checks plus setUpSurfaces. Values OpenSees resets with a warning are reset the
  // same way: a negative cohesion to 0.3, a negative pressDependCoe to 0.5 (PressureDependMulti-
  // Yield: 0 and 0), a number of surfaces <= 0 to 10 and > 100 to 100, a negative volLimit1 to
  // 0.8. Unlike PressureDependMultiYield, PTAng above the friction angle is kept (the reset is
  // commented out in OpenSees' constructor; setUpSurfaces still resets it for user surfaces).
  FEMORAX_HD static int setup(const Input& in, Params& p) {
    double cohesi = in.cohesi, pressDependCoe = in.pressDependCoe, volLim1 = in.volLimit1;
    int numberOfYieldSurf = in.numberOfYieldSurf;
    if (in.refShearModul <= 0 || in.refBulkModul <= 0 || in.frictionAng <= 0. || in.frictionAng >= 90. ||
        in.phaseTransformAng <= 0. || in.peakShearStra <= 0 || in.refPress <= 0 || in.rho < 0 || in.e < 0)
      return BadInput;
    if (cohesi < 0) cohesi = 0.3;
    if (pressDependCoe < 0) pressDependCoe = 0.5;
    if (numberOfYieldSurf <= 0) numberOfYieldSurf = 10;
    if (numberOfYieldSurf > 100) numberOfYieldSurf = 100;
    if (volLim1 < 0) volLim1 = 0.8;
    if (numberOfYieldSurf > NS) return TooManySurfaces;
    if (in.gredu != nullptr && numberOfYieldSurf < 2) return TooFewPairs;

    p.loadStage = 0;
    p.numOfSurfaces = numberOfYieldSurf;
    p.rho = in.rho;
    p.refShearModulus = in.refShearModul;
    p.refBulkModulus = in.refBulkModul;
    p.frictionAngle = in.frictionAng;
    p.peakShearStrain = in.peakShearStra;
    p.refPressure = -in.refPress;  // compression is negative
    p.cohesion = cohesi;
    p.pressDependCoeff = pressDependCoe;
    p.phaseTransfAngle = in.phaseTransformAng;
    p.contractParam1 = in.contractionParam1;
    p.contractParam2 = in.contractionParam2;
    p.contractParam3 = in.contractionParam3;
    p.dilateParam1 = in.dilationParam1;
    p.dilateParam2 = in.dilationParam2;
    p.dilateParam3 = in.dilationParam3;
    p.liquefyParam1 = in.liquefactionParam1;
    p.liquefyParam2 = in.liquefactionParam2;
    p.einit = in.e;
    p.volLimit1 = volLim1;
    p.volLimit2 = in.volLimit2;
    p.volLimit3 = in.volLimit3;
    p.pAtm = in.atm;
    p.Hv = in.hv;
    p.Pv = in.pv;
    p.residualPress = 0.;
    p.stressRatioPT = 0.;
    // OpenSees leaves it unset if no surface pair brackets the PT ratio; in this material it
    // only feeds prePPZStrainOcta, which nothing reads.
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
  // stabilization reads when the element is created (OpenSees: setDomain, stage 0) and what
  // betaKinit damping uses. (OpenSees' getInitialTangent in stage 1 scales it by
  // getModulusFactor of the committed stress; the contract's initial tangent has no state.)
  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) { elastic_tangent(p, 1.0, D); }

  // The tangent at the committed state (betaKcomm damping): getTangent after commitState,
  // when the trial surfaces and stress equal the committed ones and the strain rate is zero.
  // Before the first plastic-stage update (e2p = 0) the stage-0 tangent.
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
    w.updatedTrialStress = w.currentStress;
    w.strainRate.zero();
    w.modulusFactor = w.getModulusFactor(w.updatedTrialStress);
    w.getTangent(D);
  }

  // The stable step's tangent (contracts.hpp, stability_tangent): the elastic moduli at the
  // committed confinement, refShearModul and refBulkModul times getModulusFactor of the
  // committed stress, the stiffest response the next step can show (unloading is elastic; the
  // volumetric softening Hv only lowers the bulk modulus). Stage 0 is linear elastic with the
  // reference moduli. Not an OpenSees function: OpenSees has no stable step check.
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    elastic_tangent(p, stability_scale(p, committed), D);
  }
  // The same tangent as a factor of the reference elastic tangent (contracts.hpp,
  // ScaledStability): the reference moduli times getModulusFactor (1 in stage 0).
  FEMORAX_HD static void stability_reference(const Params& p, double (*D)[NSTRAIN]) { elastic_tangent(p, 1.0, D); }
  FEMORAX_HD static double stability_scale(const Params& p, Strided<const double> committed) {
    if (p.loadStage != 1) return 1.0;
    const Point<SerialInner> w(p, SerialInner{}, committed, Strided<double>{});
    soil::T2 stress;
    stress.load(committed, STATE::STRESS);
    return w.getModulusFactor(stress);
  }

  // What a recorder reads after a commit (element output): getStress, which redoes the update
  // from the committed state with a zero strain increment (commitState zeroes strainRate), and
  // getStrain, the committed strain. `scratch` receives the trial state of that update (NSTATE
  // values); eps (the strain of the displacement) is not used.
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

  // The same work split for the launch layer's compacted plastic-corrector pass (docs/design.md,
  // "Hard parts"): predict runs the elastic predictor; for a point that stays elastic it
  // finishes the update (sig, D, trial state) and returns false; for a point that needs the
  // plastic corrector it returns true and leaves the point to correct, which runs the predictor
  // again (cheap, and the same function, so the bits are those of update) and then the
  // sub-increment loop. The trial buffer of a point that predict sends on is complete only
  // after correct.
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

  // setUpSurfaces (automatic surfaces, or the user's G/Gmax curve): PressureDependMultiYield's,
  // unchanged in PressureDependMultiYield02.cpp.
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
    const double pAtm = p.pAtm;
    const double pi = soil::pi;

    double refStrain, peakShear, coneHeight;
    double stress1, stress2, strain1, strain2, size, elasto_plast_modul, plast_modul;
    double ratio1, ratio2;

    if (gredu == nullptr) {
      double sinPhi = std::sin(frictionAngle * pi / 180.);
      double Mnys = 6. * sinPhi / (3. - sinPhi);
      double sinPhiPT = std::sin(phaseTransfAngle * pi / 180.);
      stressRatioPT = 6. * sinPhiPT / (3. - sinPhiPT);
      residualPress = 2 * cohesion / Mnys;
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
  // Surface centers: the trial buffer (theSurfaces) is worked in place; committedSurfaces are
  // the committed buffer (read only), except during elast2Plast (see the header).
  // ---------------------------------------------------------------------------------------
  template <class Ctx>
  struct Point {
    const Params& p;
    Ctx ctx;
    Strided<const double> C;
    Strided<double> T;
    bool ok = true;                       // false after an impossible state (OpenSees exits)
    bool centers_from_committed = false;  // committed_tangent: read centers from C
    std::uint64_t moved = 0;              // the surfaces of T that changed in this update (STATE::MOVED)
    double gen_c = 0.0, gen_t = 0.0;      // C's and T's generations, read once by the predictor
    bool corrected = false;               // the corrector ran: the plastic values are the point's (STATE::GEN)

    // Committed values (currentStress, ...) and trial values (trialStress, ...).
    soil::T2 currentStress, currentStrain;
    int committedActiveSurf = 0, e2p = 0;
    double maxPress = 0.;

    soil::T2 trialStress, updatedTrialStress;
    int activeSurfaceNum = 0, onPPZ = -1;
    double pressureD = 0., PPZSize = 0., cumuDilateStrainOcta = 0., maxCumuDilateStrainOcta = 0.,
           cumuTranslateStrainOcta = 0., prePPZStrainOcta = 0., oppoPrePPZStrainOcta = 0., damage = 0.;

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

    FEMORAX_HD void load_committed() {
      currentStress.load(C, STATE::STRESS);
      currentStrain.load_t2(C, STATE::STRAIN);
      committedActiveSurf = static_cast<int>(C[STATE::ACTIVE]);
      e2p = static_cast<int>(C[STATE::E2P]);
      maxPress = C[STATE::MAXPRESS];
      activeSurfaceNum = committedActiveSurf;
      // OpenSees' trialStress at the start of getStress: the previous trial stress, which with
      // one trial per commit is the committed stress (before elast2Plast changes it).
      trialStress = currentStress;
      updatedTrialStress = currentStress;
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
      // FemoraX: damage is state (OpenSees: an uncommitted member; see the header).
      damage = C[STATE::DAMAGE];
    }

    // setTrialStrain: strainRate = strain - currentStrain (engineering, stored as tensor).
    FEMORAX_HD void setTrialStrain(const double* strain) {
      double workV6[6], cs[6];
      soil::vcopy(workV6, strain);
      currentStrain.t2_engr(cs);
      soil::vsub_eq(workV6, cs);
      strainRate.set(workV6, 1);
    }

    // --- predict / correct ------------------------------------------------------------
    // Everything of getStress up to the elastic-or-plastic decision. Returns true if the
    // plastic corrector (the sub-increment loop) must run.
    // copy_centers: copy even when the trial's generation says it holds the committed centers (the compacted path's
    // corrector, whose predictor pass may have moved a center without finishing).
    FEMORAX_HD bool predict(const double* eps, bool copy_centers = false) {
      load_committed();
      setTrialStrain(eps);
      const int loadStage = p.loadStage;
      const int numOfSurfaces = p.numOfSurfaces;
      // theSurfaces = committedSurfaces (OpenSees: in getStress, after elast2Plast; here first,
      // so that elast2Plast works on the copy: see the header).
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
      // OpenSees also sets initPress = currentStress.volume() here (read in stage 2 only).
      if (loadStage == 1 && e2p == 0) elast2Plast();

      if (loadStage != 1) {  // linear elastic: getTangent (stage 0: the reference moduli)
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
      // FemoraX: the stress at the start of the step (after elast2Plast), what the first
      // sub-increment would set; read by getTangent after an elastic step (see the header).
      updatedTrialStress = currentStress;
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
      const double refBulkModulus = p.refBulkModulus;
      int is;
      int numSubIncre = setSubStrainRate();
      for (int i = 0; i < numSubIncre; i++) {
        double workV6[6];
        soil::vcopy(workV6, currentStrain.t2);
        soil::add_vector(workV6, 1.0, subStrainRate.t2, (i + 1));
        trialStrain.set(workV6);

        if (i == 0) {
          updatedTrialStress = currentStress;
          setTrialStress(currentStress, modulusFactor);  // the predictor's
          is = isLoadReversal(currentStress);
        } else {
          updatedTrialStress = trialStress;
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
      // commitState: currentStress = trialStress; currentStrain += strainRate; in the plastic
      // stage the plastic values and maxPress.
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
        // The plastic values and damage stay the committed ones (an elastic update; OpenSees: commitState copies
        // them only in the plastic stage, and a stage-0 getStress does not touch damage), copied unless the trial
        // holds them (STATE::GEN); the centers were copied in predict.
        if (gen_t != gen_c) {
          soil::copy_values<STATE::MAXPRESS - STATE::PRESSURED>(C, T, STATE::PRESSURED);
          T[STATE::DAMAGE] = C[STATE::DAMAGE];
        }
        T[STATE::ACTIVE] = p.loadStage == 1 ? static_cast<double>(activeSurfaceNum) : C[STATE::ACTIVE];
      }
      if (p.loadStage == 1) {
        double mp = maxPress;
        if (trialStress.volume() < mp) mp = trialStress.volume();
        T[STATE::MAXPRESS] = mp;
        T[STATE::E2P] = e2p;
      } else {
        T[STATE::MAXPRESS] = C[STATE::MAXPRESS];
        T[STATE::E2P] = C[STATE::E2P];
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
      T[STATE::DAMAGE] = damage;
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

    FEMORAX_HD double getModulusFactor(const soil::T2& stress) const {
      const double residualPress = p.residualPress;
      const double refPressure = p.refPressure;
      const double pressDependCoeff = p.pressDependCoeff;
      double conHeig = stress.volume() - residualPress;
      double scale = conHeig / (refPressure - residualPress);
      scale = std::pow(scale, pressDependCoeff);
      return (1.e-10 > scale) ? 1.e-10 : scale;
    }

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
      if (p.Hv != 0. && trialStress.volume() <= maxPress && subStrainRate.volume() < 0. && p.loadStage == 1) {
        double tp = std::fabs(trialStress.volume() - p.residualPress);
        B = (B * p.Hv * std::pow(tp, p.Pv)) / (B + p.Hv * std::pow(tp, p.Pv));
      }
      double volume = stress.volume() + subStrainRate.volume() * 3. * B;
      if (volume > 0.) volume = 0.;
      trialStress.set_dev(workV6, volume);
    }

    // setSubStrainRate. Unlike PressureDependMultiYield's, no shortcut on the outermost
    // surface, and one sub-increment per 1e-5 of octahedral shear strain (1e-4 there).
    FEMORAX_HD int setSubStrainRate() {
      const double residualPress = p.residualPress;
      const double refShearModulus = p.refShearModulus;
      const int numOfSurfaces = p.numOfSurfaces;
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

    // double -> int as C++ truncation; values outside int are clamped (OpenSees' conversion is
    // undefined there).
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
      (void)surfaceNormal;  // in OpenSees' signature, not used by this material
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
          plasticPotential = ppp * factorPT * (factorPT) * (dilateParam1 + std::pow(cumuDilateStrainOcta, dilateParam2));
          if (plasticPotential < 0.) plasticPotential = -plasticPotential;
          if (plasticPotential > 5.0e4) plasticPotential = 5.0e4;
        } else {  // OpenSees: "FATAL: Wrong onPPZ value", exit (updatePPZ leaves 1 or 2)
          ok = false;
          plasticPotential = 0.;
        }
      } else {  // contraction
        if (currentRatio == 0.)
          angle = 1.0;
        else {
          double workV6[6], u[6];
          soil::vcopy(workV6, trialStress.dev);
          soil::vdiv_eq(workV6, (std::fabs(trialStress.volume()) + std::fabs(residualPress)));
          // workV6 -= updatedTrialStress.deviator() / (...): operator/ then operator-=
          soil::vcopy(u, updatedTrialStress.dev);
          soil::vdiv_eq(u, (std::fabs(updatedTrialStress.volume()) + std::fabs(residualPress)));
          soil::vsub_eq(workV6, u);
          soil::T2 workT2V;
          workT2V.set(workV6);  // T2Vector(workV6)
          if (workT2V.deviator_length() == 0.)
            angle = 1.0;
          else
            angle = soil::ddot(updatedTrialStress.dev, workV6) / workT2V.deviator_length() /
                    updatedTrialStress.deviator_length();
        }
        factorPT = factorPT * angle - 1.0;
        contractRule = std::pow((std::fabs(contactStress.volume()) + std::fabs(residualPress)) / pAtm, contractParam3);
        if (contractRule < 0.1) contractRule = 0.1;
        plasticPotential =
            -(factorPT) * (factorPT) * (contractParam1 + maxCumuDilateStrainOcta * contractParam2) * contractRule;
        if (plasticPotential > 0.) plasticPotential = -plasticPotential;
        if (onPPZ > 0) onPPZ = 0;
        if (onPPZ != -1) PPZTranslation(contactStress);
      }
      if (isCriticalState(contactStress)) plasticPotential = 0;
      return plasticPotential;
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

    // The damage factor of updatePPZ and PPZTranslation: from the largest past confinement
    // (maxPress, committed) and the committed stress.
    FEMORAX_HD void computeDamage() {
      const double residualPress = p.residualPress;
      damage = 0.0;
      if ((maxPress - currentStress.volume()) / (maxPress - residualPress) > 0.)
        damage = std::pow((maxPress - currentStress.volume()) / (maxPress - residualPress), 0.25);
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
      if (onPPZ < 1) computeDamage();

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
        if (damage > zzz) zzz = damage;  // the last damage written (see the header)
        maxCumuDilateStrainOcta += zzz * liquefyParam1 * subStrainRate.octahedral_shear(1);
        return;
      }

      if (onPPZ == -1 || onPPZ == 0) {
        // moved to the opposite direction, update prePPZStrainOcta and oppoPrePPZStrainOcta
        // (they are small values, may consider drop these parameters altogether).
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
        // new center lies on the vector of PPZPivot-PPZCenter, its distance from PPZPivot is
        // (PPZSize-cumuTranslateStrainOcta).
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
        // rezero cumuDilateStrainOcta only when load reverses (partial unloading does not
        // erase cumuDilateStrainOcta.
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
      (void)contactStress;  // in OpenSees' signature, not used by this material
      const double liquefyParam1 = p.liquefyParam1;
      const double liquefyParam2 = p.liquefyParam2;
      if (liquefyParam1 == 0.) return;

      // Amount of translation is proportional to the amount of previous unloading, and is also
      // limited by the amount of previous dilation (no translation if there was no dilation),
      // as damage is really caused by dilation.
      computeDamage();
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

    // getLoadingFunc. Unlike PressureDependMultiYield's, the plastic potential is passed by
    // pointer: the value lifted to the limit here is the one stressCorrection then uses.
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

    // stressCorrection, its tail recursion as a loop.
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

    // getTangent (stage 0: elastic with the reference moduli; stage 1: elastoplastic on the
    // trial active surface at the trial stress, or elastic with the moduli of
    // updatedTrialStress when no surface is active).
    FEMORAX_HD void getTangent(double (*D)[NSTRAIN]) {
      const int loadStage = p.loadStage;
      const double refShearModulus = p.refShearModulus;
      const double refBulkModulus = p.refBulkModulus;
      const double residualPress = p.residualPress;
      if (loadStage != 1) {
        elastic_tangent(p, 1.0, D);
        return;
      }
      double coeff1, coeff2;
      double factor = modulusFactor;  // of updatedTrialStress
      double shearModulus = factor * refShearModulus;
      double bulkModulus = factor * refBulkModulus;

      // volumetric plasticity
      if (p.Hv != 0. && trialStress.volume() <= maxPress && strainRate.volume() < 0. && loadStage == 1) {
        double tp = std::fabs(trialStress.volume() - residualPress);
        bulkModulus = (bulkModulus * p.Hv * std::pow(tp, p.Pv)) / (bulkModulus + p.Hv * std::pow(tp, p.Pv));
      }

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
