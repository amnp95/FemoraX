#pragma once

// The part that every small-strain, displacement-based solid element shares (stdBrick, FourNodeTetrahedron,
// TenNodeTetrahedron): B^T D B at the integration points, body forces, the mass, Rayleigh damping, the matrix-free
// operator's point functions, the geometry cache and the stable step. The element's Shape gives what differs: nodes,
// integration points, shape functions, how a lumped mass is shared among the nodes, and the averages for recorders.
//
// Ported from OpenSees SRC/element/brick/Brick.cpp (commit 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea), names kept close
// to the original (xl, shp, dvol, b, massType, ...); SRC/element/tetrahedron/FourNodeTetrahedron.cpp and
// TenNodeTetrahedron.cpp (commit 7c26b36b711664930be16e585a7daa82d6a5a918) run the same loops. The OpenSees function
// each one matches:
//   point_strain        Brick::update (strain from trial displacements)
//   point_node_force    Brick::formResidAndTangent residual: B^T (stress * dvol)
//   point_body_force    Brick::formResidAndTangent body force: dvol * b * N
//   point_block_tangent Brick::formResidAndTangent tangent: B_J^T (D * dvol) B_K
//   compute             getResistingForce + getRayleighDampingForces (+ getTangentStiff)
//   mass, lumped_mass   Brick::formInertiaTerms (massType 0 consistent, 1 lumped)
//
// Deliberate differences (docs/deviations.md, "stdBrick"):
// - Rayleigh damping forces are summed point by point (matrix-free) instead of forming
//   C = alphaM M + betaK K + betaK0 K0 + betaKc Kc and multiplying by v. Same quantity,
//   different rounding order.
// - Only the body-force path with no eleLoad (applyLoad == 0) exists.
//
// A Shape has, as static members:
//   NNODE, NGP                            nodes and integration points
//   Point                                 what a thread keeps of an integration point: NodalPoint (below), or a type of
//                                         its own with the same functions
//   point_geometry(xl, gp, shp, dvol)     shp[0..2][i] = dN_i/dx, dy, dz; shp[3][i] = N_i; dvol = weight * det J
//   shape_values(gp, N)                   shp[3][*] alone, with the same arithmetic
//   ROW_SUM_LUMPING                       true: a lumped mass gives node i the share N_i of each point's mass
//   lumping_weight(i)                     otherwise its share (the shares of all nodes add up to 1)
//   average_stress, average_strain        the points' averages for recorders

#include <array>
#include <cmath>
#include <type_traits>

#include "physics/common/force_sum.hpp"
#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/common/sym_eigen.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"

namespace femorax {

namespace solid_detail {

template <int N>
constexpr std::array<int, N> three_dofs() {
  std::array<int, N> a{};
  for (int& v : a) v = 3;
  return a;
}

}  // namespace solid_detail

// The shape functions of one integration point, kept as their derivatives and values at every node. A shape may have a
// Point of its own (Tet10CornerPoint); an element uses
//   form(xl, gp)                  from the nodal coordinates
//   NSTORED, store(g), load(gp, g)  the geometry cache: the same bits as form
//   dN(d, j), N(j), dvol          dN_j/dx_d, N_j, weight * det J
//   gradient(u, H)                optional: H[a][d] = du_a/dx_d, when there is a shorter way than B u
template <class Shape>
struct NodalPoint {
  static constexpr int NNODE = Shape::NNODE;
  // The derivatives, then dvol. The values shp[3][*] depend on the natural coordinates only (Shape::shape_values).
  static constexpr int NSTORED = 3 * NNODE + 1;

  double shp[4][NNODE];
  double dvol;

  FEMORAX_HD void form(const double xl[3][NNODE], int gp) { Shape::point_geometry(xl, gp, shp, dvol); }
  FEMORAX_HD void store(Strided<double> g) const {
    for (int k = 0; k < 3 * NNODE; ++k) g[k] = shp[k / NNODE][k % NNODE];
    g[3 * NNODE] = dvol;
  }
  FEMORAX_HD void load(int gp, Strided<const double> g) {
    for (int k = 0; k < 3 * NNODE; ++k) shp[k / NNODE][k % NNODE] = g[k];
    Shape::shape_values(gp, shp[3]);
    dvol = g[3 * NNODE];
  }

  FEMORAX_HD double dN(int d, int j) const { return shp[d][j]; }
  FEMORAX_HD double N(int j) const { return shp[3][j]; }
};

// Whether the element has a positive volume at every Gauss point. A tetrahedron turned inside out has not, nor one with
// its edge nodes in another order (VTK's, where the 10-node element's last two are swapped).
template <class Shape>
FEMORAX_HD bool has_positive_volume(const double xl[3][Shape::NNODE]) {
  for (int gp = 0; gp < Shape::NGP; ++gp) {
    double shp[4][Shape::NNODE], dvol;
    Shape::point_geometry(xl, gp, shp, dvol);
    if (!(dvol > 0.0)) return false;
  }
  return true;
}

template <class Shape, class Mat>
struct SolidElement {
  static_assert(Material<Mat>);
  using ShapeType = Shape;
  using Material = Mat;
  // The same element with another material (the launch layer's compacted corrector path).
  template <class M>
  using WithMaterial = SolidElement<Shape, M>;
  static_assert(Mat::KIND == MaterialKind::NDMaterial3D, "a solid element needs a 3D nD material");

  static constexpr int NDM = 3;
  static constexpr int NNODE = Shape::NNODE;
  static constexpr std::array<int, NNODE> NODE_NDF = solid_detail::three_dofs<NNODE>();
  static constexpr int NEXTRA = 0;
  static constexpr int NDOF = 3 * NNODE;
  static constexpr int NGP = Shape::NGP;
  static constexpr int NSTRESS = 6;
  static constexpr int NSTATE = NGP * Mat::NSTATE;
  static constexpr MassType MASS = MassType::Selectable;
  static constexpr bool EXPLICIT = true;
  // Small strain: the reference geometry never changes, so it may be cached.
  static constexpr bool GEOMETRY_CACHEABLE = true;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::NDMaterial3D;
  // No element terms of its own: the stiffness is B^T D B.
  static constexpr TangentSymmetry TANGENT = Mat::TANGENT;

  struct Params {
    typename Mat::Params mat;
    double b[3];   // body force per unit volume (b1 b2 b3)
    int massType;  // 0 consistent, 1 lumped, as Brick::massType
  };

  // Shape functions and volume weight of one Gauss point.
  using PointShape = typename Shape::Point;

  // Brick::computeBasis: nodal coordinates as xl[dim][node].
  FEMORAX_HD static void local_coords(const double (*xe)[NDM], double xl[3][NNODE]) {
    for (int i = 0; i < NNODE; i++) {
      xl[0][i] = xe[i][0];
      xl[1][i] = xe[i][1];
      xl[2][i] = xe[i][2];
    }
  }

  // The shape's functions, derivatives and volume weight at Gauss point gp.
  FEMORAX_HD static void point_geometry(const double xl[3][NNODE], int gp, PointShape& s) {
    s.form(xl, gp);
  }

  // --- Precomputed geometry (small strain: the reference geometry never changes) --------
  static constexpr int NGEOM = PointShape::NSTORED;  // doubles per Gauss point

  // Compute point gp's geometry and store it (compile step).
  FEMORAX_HD static void point_store_geometry(const double xl[3][NNODE], int gp, Strided<double> g) {
    PointShape s;
    point_geometry(xl, gp, s);
    s.store(g);
  }

  // Rebuild point gp's shape from stored geometry: bit-identical to point_geometry.
  FEMORAX_HD static void point_load_geometry(int gp, Strided<const double> g, PointShape& s) {
    s.load(gp, g);
  }

  // Geometry sources for compute: recomputed from coordinates, or loaded from the cache.
  // STORED: whether shape() reads stored values (cheap to ask for twice).
  struct RecomputedGeometry {
    static constexpr bool STORED = false;
    const double (*xl)[NNODE];
    FEMORAX_HD void shape(int gp, PointShape& s) const { point_geometry(xl, gp, s); }
  };
  struct CachedGeometry {
    static constexpr bool STORED = true;
    PointArray<const double> g;
    FEMORAX_HD void shape(int gp, PointShape& s) const { point_load_geometry(gp, g.point(gp), s); }
  };
  // Factories (MatrixFreeElement): no element constants, so p and c are unused.
  FEMORAX_HD static RecomputedGeometry recomputed_geometry(const double (*xl)[NNODE], const Params& p) {
    (void)p;
    return {xl};
  }
  FEMORAX_HD static CachedGeometry cached_geometry(PointArray<const double> g, Strided<const double> c) {
    (void)c;
    return {g};
  }

  // Brick::update: strain (11 22 33 12 23 31, engineering shear) from nodal values u.
  // The same operator gives the strain rate from nodal velocities.
  FEMORAX_HD static void point_strain(const PointShape& s, const double ul[NDOF],
                                      double strain[NSTRESS]) {
    if constexpr (requires(double H[3][3]) { s.gradient(ul, H); }) {
      double H[3][3];
      s.gradient(ul, H);
      for (int a = 0; a < 3; ++a) strain[a] = H[a][a];
      strain[3] = H[0][1] + H[1][0];
      strain[4] = H[1][2] + H[2][1];
      strain[5] = H[2][0] + H[0][2];
      return;
    }
    for (int c = 0; c < NSTRESS; ++c) strain[c] = 0.0;
    for (int j = 0; j < NNODE; j++) {
      const double b00 = s.dN(0, j);
      const double b11 = s.dN(1, j);
      const double b22 = s.dN(2, j);
      const double b30 = s.dN(1, j);
      const double b31 = s.dN(0, j);
      const double b41 = s.dN(2, j);
      const double b42 = s.dN(1, j);
      const double b50 = s.dN(2, j);
      const double b52 = s.dN(0, j);

      const double ul0 = ul[3 * j + 0];
      const double ul1 = ul[3 * j + 1];
      const double ul2 = ul[3 * j + 2];

      strain[0] += b00 * ul0;
      strain[1] += b11 * ul1;
      strain[2] += b22 * ul2;
      strain[3] += b30 * ul0 + b31 * ul1;
      strain[4] += b41 * ul1 + b42 * ul2;
      strain[5] += b50 * ul0 + b52 * ul2;
    }
  }

  // Contribution of one point to node j's force: B_j^T (stress * dvol)
  // (Brick::formResidAndTangent, residJ).
  FEMORAX_HD static void point_node_force(const PointShape& s, const double stress_in[NSTRESS],
                                          int j, double residJ[3]) {
    const double stress0 = stress_in[0] * s.dvol;
    const double stress1 = stress_in[1] * s.dvol;
    const double stress2 = stress_in[2] * s.dvol;
    const double stress3 = stress_in[3] * s.dvol;
    const double stress4 = stress_in[4] * s.dvol;
    const double stress5 = stress_in[5] * s.dvol;

    const double b00 = s.dN(0, j);
    const double b11 = s.dN(1, j);
    const double b22 = s.dN(2, j);
    const double b30 = s.dN(1, j);
    const double b31 = s.dN(0, j);
    const double b41 = s.dN(2, j);
    const double b42 = s.dN(1, j);
    const double b50 = s.dN(2, j);
    const double b52 = s.dN(0, j);

    residJ[0] = b00 * stress0 + b30 * stress3 + b50 * stress5;
    residJ[1] = b11 * stress1 + b31 * stress3 + b41 * stress4;
    residJ[2] = b22 * stress2 + b42 * stress4 + b52 * stress5;
  }

  // Body force of one point at node j, component q: dvol * b[q] * N_j. OpenSees subtracts it
  // from the residual after adding residJ: resid += residJ; resid -= body (applyLoad == 0).
  FEMORAX_HD static double point_body_force(const Params& p, const PointShape& s, int j, int q) {
    return s.dvol * p.b[q] * s.N(j);
  }

  // Contribution of one point to the 3x3 block (J, K) of the stiffness: B_J^T (dd dvol) B_K.
  template <class Point>
  FEMORAX_HD static void point_block_tangent(const Point& s,
                                             const double (*dd)[NSTRESS], int J, int K,
                                             double stiffJK[3][3]) {
    double BJ[NSTRESS][3], BK[NSTRESS][3];
    computeB(J, s, BJ);
    computeB(K, s, BK);
    // BJtranD = BJ^T * (dd * dvol), then stiffJK = BJtranD * BK, as the OpenSees loops.
    double BJtranD[3][NSTRESS];
    for (int p = 0; p < 3; p++)
      for (int q = 0; q < NSTRESS; q++) {
        double sum = 0.0;
        for (int r = 0; r < NSTRESS; r++) sum += BJ[r][p] * (dd[r][q] * s.dvol);
        BJtranD[p][q] = sum;
      }
    for (int p = 0; p < 3; p++)
      for (int q = 0; q < 3; q++) {
        double sum = 0.0;
        for (int r = 0; r < NSTRESS; r++) sum += BJtranD[p][r] * BK[r][q];
        stiffJK[p][q] = sum;
      }
  }

  // Node j's share of a point's mass when it is lumped, and its weight there for either mass (N_j when consistent).
  FEMORAX_HD static double lumping_weight(const PointShape& s, int j) {
    if constexpr (Shape::ROW_SUM_LUMPING) return s.N(j);
    else return (void)s, Shape::lumping_weight(j);
  }
  FEMORAX_HD static double mass_weight(const Params& p, const PointShape& s, int j) {
    return p.massType == 0 ? s.N(j) : lumping_weight(s, j);
  }

  // The motion v at the point, sum_k N_k v_k: what a consistent mass moves with (0 for a lumped one, which has no use
  // for it).
  FEMORAX_HD static void point_motion(const Params& p, const PointShape& s, const double* v, double vp[3]) {
    vp[0] = vp[1] = vp[2] = 0.0;
    if (p.massType != 0) return;
    unrolled_for<NNODE>([&](int k) {
      for (int q = 0; q < 3; q++) vp[q] += s.N(k) * v[3 * k + q];
    });
  }
  // Point s's share of (M v) at node j (Brick::formInertiaTerms' mass, without forming it), vp = point_motion(v):
  // consistent: rho dvol N_j vp; lumped: rho dvol w_j v_j (mass_weight). Summed over the points, this is mass() times v.
  FEMORAX_HD static void point_mass_apply(const Params& p, const PointShape& s, const double* v, const double vp[3],
                                          int j, double* out) {
    const double temp = mass_weight(p, s, j) * s.dvol * Mat::density(p.mat);
    for (int q = 0; q < 3; q++) out[q] = temp * (p.massType == 0 ? vp[q] : v[3 * j + q]);
  }

  // Point s's share of the mass entry between nodes j and k (the same component; the mass
  // couples no components): rho dvol N_j N_k (consistent) or rho dvol w_j for j == k, 0
  // otherwise (lumped).
  FEMORAX_HD static double point_mass_entry(const Params& p, const PointShape& s, int j, int k) {
    const double temp = mass_weight(p, s, j) * s.dvol * Mat::density(p.mat);
    if (p.massType == 0) return temp * s.N(k);
    return j == k ? temp : 0.0;
  }

  // Everything one Gauss point contributes, before it is spread to the nodes.
  struct PointResult {
    PointShape s;
    double stress[NSTRESS];      // material stress
    double dampStress[NSTRESS];  // (betaK Dt + betaKinit D0 + betaKcomm Dc) * strain rate
    double v_gp[3];              // velocity at the point (consistent-mass alphaM damping)
    double rho;
    bool stiffDamping;
  };

  // Point i: geometry, strain, material update (writes trial state), damping stress.
  // dd receives the material tangent. D0 must hold the initial tangent when
  // damp.betaKinit != 0 (computed once per element by the caller).
  FEMORAX_HD static void point_update(const Params& p, const Rayleigh& damp,
                                      const double xl[3][NNODE], const double* ue, const double* ve,
                                      int i, Strided<const double> committed_i,
                                      Strided<double> trial_i, const double (*D0)[NSTRESS],
                                      PointResult& r, double (*dd)[NSTRESS]) {
    PointShape s;
    point_geometry(xl, i, s);
    point_update_shape(p, damp, s, ue, ve, committed_i, trial_i, D0, r, dd);
  }

  // The same with the point's shape already built (recomputed or from the cache).
  FEMORAX_HD static void point_update_shape(const Params& p, const Rayleigh& damp,
                                            const PointShape& s, const double* ue,
                                            const double* ve, Strided<const double> committed_i,
                                            Strided<double> trial_i, const double (*D0)[NSTRESS],
                                            PointResult& r, double (*dd)[NSTRESS]) {
    r.s = s;
    // Everything that needs the shape functions comes before the material update, so a kernel that builds the shape
    // again afterwards (point_node_contribution) does not hold it in registers during the update.
    r.stiffDamping = damp.betaK != 0.0 || damp.betaKinit != 0.0 || damp.betaKcomm != 0.0;
    double strain[NSTRESS], rate[NSTRESS] = {};  // rate: used only with stiffDamping
    point_strain(r.s, ue, strain);
    if (r.stiffDamping) point_strain(r.s, ve, rate);
    if (damp.alphaM != 0.0) point_motion(p, r.s, ve, r.v_gp);
    else r.v_gp[0] = r.v_gp[1] = r.v_gp[2] = 0.0;
    material_update<Mat>(damp.step, p.mat, committed_i, trial_i, strain, r.stress, dd);

    for (int a = 0; a < NSTRESS; ++a) r.dampStress[a] = 0.0;
    if (r.stiffDamping) {
      double Dc[NSTRESS][NSTRESS];
      if (damp.betaKcomm != 0.0) Mat::committed_tangent(p.mat, committed_i, Dc);
      for (int a = 0; a < NSTRESS; ++a) {
        double sum = 0.0;
        for (int c = 0; c < NSTRESS; ++c) {
          double Dac = damp.betaK * dd[a][c];
          if (damp.betaKinit != 0.0) Dac += damp.betaKinit * D0[a][c];
          if (damp.betaKcomm != 0.0) Dac += damp.betaKcomm * Dc[a][c];
          sum += Dac * rate[c];
        }
        r.dampStress[a] = sum;
      }
#if FEMORAX_DEVICE_CODE
      // One B^T product for both stresses; a host keeps OpenSees' two, and its bits.
      for (int a = 0; a < NSTRESS; ++a) r.stress[a] += r.dampStress[a];
      r.stiffDamping = false;
#endif
    }
    r.rho = Mat::density(p.mat);
  }

  // What point r contributes to node j: residJ (B_j^T stress dvol), body (dvol b N_j) and
  // dampJ (damping force). Accumulate as resid += residJ; resid -= body; fdamp += dampJ, in
  // Gauss point order, then fe = resid + fdamp: the OpenSees order (bit-identical force).
  FEMORAX_HD static void point_node_contribution(const Params& p, const Rayleigh& damp,
                                                 const PointResult& r, const double* ve, int j,
                                                 double residJ[3], double body[3],
                                                 double dampJ[3]) {
    point_node_force(r.s, r.stress, j, residJ);
    for (int q = 0; q < 3; q++) body[q] = point_body_force(p, r.s, j, q);
    dampJ[0] = dampJ[1] = dampJ[2] = 0.0;
    if (r.stiffDamping) point_node_force(r.s, r.dampStress, j, dampJ);
    if (damp.alphaM != 0.0) {
      // alphaM * M * v with this point's mass: temp = N_j * dvol * rho.
      const double temp = mass_weight(p, r.s, j) * r.s.dvol * r.rho;
      for (int q = 0; q < 3; q++) {
        const double vq = p.massType == 0 ? r.v_gp[q] : ve[3 * j + q];
        dampJ[q] += damp.alphaM * temp * vq;
      }
    }
  }

  // The nodes, one thread's or shared among a context's lanes.
  template <class Ctx, class F>
  FEMORAX_HD static void for_each_node(const Ctx& ctx, F&& f) {
    if constexpr (std::is_same_v<Ctx, SerialInner>) unrolled_for<NNODE>(f);
    else inner_for(ctx, NNODE, f);
  }

  // Buffers written by the inner loops of compute. In lane-parallel layouts the launch
  // layer places them in team scratch (inner.hpp: locals are private per lane).
  struct Work {
    double resid[NDOF];  // internal force with body force
    double fdamp[NDOF];  // Rayleigh damping force
  };

  // Internal force including the body force, plus all four Rayleigh damping forces
  // (OpenSees getResistingForce + getRayleighDampingForces), and, when WantK, the tangent
  // stiffness (getTangentStiff; damping terms are not added to Ke).
  //
  // Inner loops: the nodes (force) and the node-pair 3x3 blocks (tangent) go through
  // for_each_node and inner_for(ctx, ...); everything per Gauss point runs on every lane. fe, Ke and work
  // must be shared between the lanes of the calling thread.
  template <bool WantK, class Ctx>
  FEMORAX_HD static void compute(const Ctx& ctx, const Params& p, const Rayleigh& damp,
                                 const double (*xe)[NDM], const double* ue, const double* ve,
                                 PointArray<const double> committed, PointArray<double> trial,
                                 double* fe, double (*Ke)[NDOF], Work& work) {
    double xl[3][NNODE];
    local_coords(xe, xl);
    compute_with<WantK>(ctx, RecomputedGeometry{xl}, p, damp, ue, ve, committed, trial, fe, Ke,
                        work);
  }

  // compute with any geometry source (RecomputedGeometry or CachedGeometry).
  template <bool WantK, class Ctx, class Geometry>
  FEMORAX_HD static void compute_with(const Ctx& ctx, const Geometry& geometry, const Params& p,
                                      const Rayleigh& damp, const double* ue, const double* ve,
                                      PointArray<const double> committed,
                                      PointArray<double> trial, double* fe,
                                      double (*Ke)[NDOF], Work& work) {
    for_each_node(ctx, [&](int j) {
      for (int q = 0; q < 3; q++) work.resid[3 * j + q] = work.fdamp[3 * j + q] = 0.0;
    });
    if constexpr (WantK) {
      inner_for(ctx, NNODE * NNODE, [&](int blk) {
        const int J = blk / NNODE, K = blk % NNODE;
        for (int a = 0; a < 3; a++)
          for (int c = 0; c < 3; c++) Ke[3 * J + a][3 * K + c] = 0.0;
      });
    }

    double D0[NSTRESS][NSTRESS];
    if (damp.betaKinit != 0.0) Mat::initial_tangent(p.mat, D0);

    for (int i = 0; i < NGP; i++) {
      PointShape s;
      geometry.shape(i, s);
      PointResult r;
      double dd[NSTRESS][NSTRESS];
      point_update_shape(p, damp, s, ue, ve, committed.point(i), trial.point(i), D0, r, dd);
      if constexpr (kReadShapeAgain<Mat, Geometry>) geometry.shape(i, r.s);

      for_each_node(ctx, [&](int j) {
        double residJ[3], body[3], dampJ[3];
        point_node_contribution(p, damp, r, ve, j, residJ, body, dampJ);
        for (int q = 0; q < 3; q++) {
          force_sum_add(work.resid[3 * j + q], work.fdamp[3 * j + q], residJ[q], body[q], dampJ[q]);
        }
      });

      if constexpr (WantK) {
        inner_for(ctx, NNODE * NNODE, [&](int blk) {
          const int J = blk / NNODE, K = blk % NNODE;
          double stiffJK[3][3];
          point_block_tangent(r.s, dd, J, K, stiffJK);
          for (int a = 0; a < 3; a++)
            for (int c = 0; c < 3; c++) Ke[3 * J + a][3 * K + c] += stiffJK[a][c];
        });
      }
    }
    // Same index space as the writes above, so each lane reads only its own nodes.
    for_each_node(ctx, [&](int j) {
      for (int q = 0; q < 3; q++) fe[3 * j + q] = force_sum(work.resid[3 * j + q], work.fdamp[3 * j + q]);
    });
  }

  // Serial form (the Element contract): plain loops, local work buffers.
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM],
                                 const double* ue, const double* ve,
                                 PointArray<const double> committed, PointArray<double> trial,
                                 double* fe, double (*Ke)[NDOF]) {
    Work work;
    compute<WantK>(SerialInner{}, p, damp, xe, ue, ve, committed, trial, fe, Ke, work);
  }

  // Serial form with precomputed geometry (geometry.point(gp) holds NGEOM values).
  template <bool WantK>
  FEMORAX_HD static void compute_cached(const Params& p, const Rayleigh& damp,
                                        PointArray<const double> geometry, const double* ue,
                                        const double* ve, PointArray<const double> committed,
                                        PointArray<double> trial, double* fe, double (*Ke)[NDOF]) {
    Work work;
    compute_with<WantK>(SerialInner{}, CachedGeometry{geometry}, p, damp, ue, ve, committed,
                        trial, fe, Ke, work);
  }

  // Element output (the stress3D6 / strain3D6 responses of the VTKHDF recorder): the averages over the points, each
  // shape's with OpenSees' own arithmetic.
  FEMORAX_HD static void average_stress(const double (*sig)[NSTRESS], double out[NSTRESS]) {
    Shape::average_stress(sig, out);
  }
  FEMORAX_HD static void average_strain(const double (*eps)[NSTRESS], double out[NSTRESS]) {
    Shape::average_strain(eps, out);
  }

  // Brick::formInertiaTerms with tangFlag = 1: the full mass matrix (row-major,
  // Me[a * NDOF + c]), consistent or lumped per p.massType.
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    double xl[3][NNODE];
    local_coords(xe, xl);
    for (int a = 0; a < NDOF * NDOF; ++a) Me[a] = 0.0;
    const double rho = Mat::density(p.mat);
    for (int i = 0; i < NGP; i++) {
      PointShape s;
      point_geometry(xl, i, s);
      for (int j = 0; j < NNODE; j++) {
        double temp = mass_weight(p, s, j) * s.dvol;
        temp *= rho;
        for (int k = 0; k < NNODE; k++) {
          double massJK;
          if (p.massType == 0) {
            massJK = temp * s.N(k);
          } else {
            if (j != k) continue;
            massJK = temp;
          }
          for (int q = 0; q < 3; q++) Me[(3 * j + q) * NDOF + 3 * k + q] += massJK;
        }
      }
    }
  }

  // Lumped mass per node, the diagonal of mass() with massType 1. Used by
  // explicit stages and the stable time step whatever massType says.
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NNODE]) {
    double xl[3][NNODE];
    local_coords(xe, xl);
    for (int j = 0; j < NNODE; j++) m[j] = 0.0;
    const double rho = Mat::density(p.mat);
    for (int i = 0; i < NGP; i++) {
      PointShape s;
      point_geometry(xl, i, s);
      for (int j = 0; j < NNODE; j++) {
        double temp = lumping_weight(s, j) * s.dvol;
        temp *= rho;
        m[j] += temp;
      }
    }
  }

  // Largest omega^2 of K phi = omega^2 M phi with the lumped mass and the material's
  // stability tangent (contracts.hpp). Holds the element's matrix in one thread and solves its
  // eigenproblem: the expensive check, once per stage (and at re-checks of materials without
  // ScaledStability).
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM],
                                        PointArray<const double> committed) {
    return max_omega_sq_with(p, xe, [&](int i, double (*dd)[NSTRESS]) {
      stability_tangent<Mat>(p.mat, committed.point(i), dd);
    });
  }
  // ScaledStability materials (contracts.hpp): omega^2 with the reference tangent at every
  // point, once per stage, and the bound from the points' factors at each re-check (the
  // largest factor times the reference; a hair above it, so rounding never makes the bound
  // smaller than the eigenvalue it bounds).
  static constexpr int NSTABILITY_REFERENCE = 1;  // values per element
  static constexpr bool STABILITY_BOUND = true;  // the launch layer's cheap re-check (element_kernels.hpp)
  FEMORAX_HD static void max_omega_sq_reference(const Params& p, const double (*xe)[NDM],
                                                PointArray<const double> committed, Strided<double> ref)
    requires ScaledStability<Mat>
  {
    (void)committed;
    ref[0] = max_omega_sq_with(p, xe, [&](int, double (*dd)[NSTRESS]) { Mat::stability_reference(p.mat, dd); });
  }
  FEMORAX_HD static double max_omega_sq_bound(const Params& p, Strided<const double> ref,
                                              PointArray<const double> committed)
    requires ScaledStability<Mat>
  {
    double s = 0.0;
    for (int i = 0; i < NGP; ++i) {
      const double si = Mat::stability_scale(p.mat, committed.point(i));
      s = si > s ? si : s;
    }
    return s * ref[0] * (1.0 + 1e-12);
  }

  template <class TangentAt>
  FEMORAX_HD static double max_omega_sq_with(const Params& p, const double (*xe)[NDM], const TangentAt& tangent_at) {
    double xl[3][NNODE];
    local_coords(xe, xl);
    double m[NNODE];
    lumped_mass(p, xe, m);
    double A[NDOF][NDOF];
    for (int a = 0; a < NDOF; ++a)
      for (int c = 0; c < NDOF; ++c) A[a][c] = 0.0;
    for (int i = 0; i < NGP; i++) {
      NodalPoint<Shape> s;  // read for every pair of nodes
      s.form(xl, i);
      double dd[NSTRESS][NSTRESS];
      tangent_at(i, dd);
      for (int j = 0; j < NNODE; j++)
        for (int k = 0; k <= j; k++) {  // the eigenvalue routine reads the lower triangle
          double stiffJK[3][3];
          point_block_tangent(s, dd, j, k, stiffJK);
          for (int a = 0; a < 3; a++)
            for (int c = 0; c < 3; c++) A[3 * j + a][3 * k + c] += stiffJK[a][c];
        }
    }
    double inv_sqrt_m[NNODE];
    for (int j = 0; j < NNODE; j++) {
      if (!(m[j] > 0.0)) return 0.0;  // massless element: sets no limit
      inv_sqrt_m[j] = 1.0 / std::sqrt(m[j]);
    }
    for (int a = 0; a < NDOF; ++a)
      for (int c = 0; c <= a; ++c) A[a][c] *= inv_sqrt_m[a / 3] * inv_sqrt_m[c / 3];
    return max_eigenvalue_symmetric(A);
  }

  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp,
                                       ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed));
  }

 private:
  // Brick::computeB
  template <class Point>
  FEMORAX_HD static void computeB(int node, const Point& s, double B[NSTRESS][3]) {
    for (int r = 0; r < NSTRESS; ++r)
      for (int c = 0; c < 3; ++c) B[r][c] = 0.0;
    B[0][0] = s.dN(0, node);
    B[1][1] = s.dN(1, node);
    B[2][2] = s.dN(2, node);
    B[3][0] = s.dN(1, node);
    B[3][1] = s.dN(0, node);
    B[4][1] = s.dN(2, node);
    B[4][2] = s.dN(1, node);
    B[5][0] = s.dN(2, node);
    B[5][2] = s.dN(0, node);
  }
};

}  // namespace femorax
