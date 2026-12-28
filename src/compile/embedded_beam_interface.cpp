// OpenSees 955ceb0: SRC/element/UWelements/Tcl_generateInterfacePoints.cpp (TclCommand_GenerateInterfacePoints,
// invIsoMapping) and SRC/element/UWelements/EmbeddedBeamInterfaceP.cpp (updateShapeFuncs, ComputeBphiAndBu,
// ComputeHf, setDomain). Names kept close to the originals.

#include "compile/embedded_beam_interface.hpp"

#include <Eigen/Dense>

#include <unordered_map>

#include "io/h5.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace femorax::compile {

namespace {

constexpr double kPi = 3.141592653589793;  // the generator's PI and the element's m_Pi

using M3 = std::array<std::array<double, 3>, 3>;

// A x = b for a 3 x 3 matrix, Gaussian elimination with partial pivoting (OpenSees' Matrix::Solve: LAPACK dgesv).
bool solve3(M3 A, std::array<double, 3> b, std::array<double, 3>& x) {
  for (int c = 0; c < 3; ++c) {
    int p = c;
    for (int r = c + 1; r < 3; ++r)
      if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
    if (A[p][c] == 0.0) return false;
    std::swap(A[p], A[c]);
    std::swap(b[p], b[c]);
    for (int r = c + 1; r < 3; ++r) {
      const double m = A[r][c] / A[c][c];
      for (int k = c; k < 3; ++k) A[r][k] -= m * A[c][k];
      b[r] -= m * b[c];
    }
  }
  for (int r = 2; r >= 0; --r) {
    double s = b[r];
    for (int k = r + 1; k < 3; ++k) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  return true;
}

// The beam's shape functions at rho (updateShapeFuncs; the brick's are in setDomain below).
struct BeamShapes {
  double Hb1, Hb2, Hb3, Hb4, Nb1, Nb2, dH1, dH2, dH3, dH4;
};

BeamShapes beam_shapes(double rho, double L) {
  const double rho2 = rho * rho;
  const double rho3 = rho * rho2;
  BeamShapes s{};
  s.Hb1 = 0.125 * (4.0 - 6.0 * rho + 2.0 * rho3);
  s.Hb3 = 0.125 * (4.0 + 6.0 * rho - 2.0 * rho3);
  s.Hb2 = 0.125 * L * (1.0 - rho - rho2 + rho3);
  s.Hb4 = 0.125 * L * (-1.0 - rho + rho2 + rho3);
  s.Nb1 = 0.5 * (1 - rho);
  s.Nb2 = 0.5 * (1 + rho);
  s.dH1 = 1.5 * (-1.0 + rho2);
  s.dH3 = 1.5 * (1.0 - rho2);
  s.dH2 = 0.25 * L * (-1.0 - 2.0 * rho + 3.0 * rho2);
  s.dH4 = 0.25 * L * (-1.0 + 2.0 * rho + 3.0 * rho2);
  return s;
}

// mQa / mQb / mQc: columns are the local axes (mQa(i, 0) = initXAxis(i), ...).
using Q3 = M3;
using M3x12 = std::array<std::array<double, 12>, 3>;

M3 mul(const M3& a, const M3& b) {
  M3 c{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) c[i][j] += a[i][k] * b[k][j];
  return c;
}

M3 transpose(const M3& a) {
  M3 t{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) t[j][i] = a[i][j];
  return t;
}

// ComputeBphiAndBu: the section rotation (Bphi) and the centreline displacement (Bu) from the beam element's 12
// DOFs. Qa = Qb = Qc (zero initial twist, as setDomain sets).
void compute_bphi_and_bu(const BeamShapes& s, const Q3& mQa, double L, M3x12& Bphi, M3x12& Bu) {
  const Q3& mQb = mQa;
  const Q3& mQc = mQa;
  Bphi = {};
  Bu = {};
  M3 dummy1{}, dummy2{}, dummy3{};

  // dummy1 = N1 Qc (E1 dyadic E1) + dH2 Qc P1; dummy3 = dummy1 Qa^T
  for (int r = 0; r < 3; ++r) {
    dummy1[r][0] = s.Nb1 * mQc[r][0];
    dummy1[r][1] = s.dH2 * mQc[r][1] / L;
    dummy1[r][2] = s.dH2 * mQc[r][2] / L;
  }
  dummy2 = transpose(mQa);
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Bphi[i][3 + j] = dummy3[i][j];
  // dummy1 += H1 Qc P1 (in place of dH2)
  for (int r = 0; r < 3; ++r) {
    dummy1[r][1] = s.Hb1 * mQc[r][1];
    dummy1[r][2] = s.Hb1 * mQc[r][2];
  }
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Bu[i][j] = dummy3[i][j];

  // dummy1 = Qc E^R P1
  dummy1 = {};
  for (int r = 0; r < 3; ++r) {
    dummy1[r][1] = mQc[r][2];
    dummy1[r][2] = -mQc[r][1];
  }
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Bphi[i][j] = s.dH1 / L * dummy3[i][j];
      Bu[i][3 + j] = -s.Hb2 * dummy3[i][j];
    }
  dummy2 = transpose(mQb);
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Bphi[i][6 + j] = s.dH3 / L * dummy3[i][j];
      Bu[i][9 + j] = -s.Hb4 * dummy3[i][j];
    }

  // dummy1 = N2 Qc (E1 dyadic E1) + dH4 Qc P1
  dummy1 = {};
  for (int r = 0; r < 3; ++r) {
    dummy1[r][0] = s.Nb2 * mQc[r][0];
    dummy1[r][1] = s.dH4 * mQc[r][1] / L;
    dummy1[r][2] = s.dH4 * mQc[r][2] / L;
  }
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Bphi[i][9 + j] = dummy3[i][j];
  for (int r = 0; r < 3; ++r) {
    dummy1[r][1] = s.Hb3 * mQc[r][1];
    dummy1[r][2] = s.Hb3 * mQc[r][2];
  }
  dummy3 = mul(dummy1, dummy2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Bu[i][6 + j] = dummy3[i][j];
}

// ComputeHf: the surface traction of the 12 multipliers (nodal forces and moments) at angle theta.
void compute_hf(const BeamShapes& s, const Q3& mQa, double radius, double theta, M3x12& Hf) {
  const Q3& mQb = mQa;
  const Q3& mQc = mQa;
  M3x12 H{};
  const double oneOver2PiR = 0.5 / kPi / radius;
  const double oneOver2PiR2 = oneOver2PiR / radius;
  for (int ii = 0; ii < 3; ++ii) {
    for (int jj = 0; jj < 3; ++jj) {
      H[ii][jj] = oneOver2PiR * s.Nb1 * mQa[jj][ii];
      H[ii][jj + 6] = oneOver2PiR * s.Nb2 * mQb[jj][ii];
    }
    H[0][ii + 3] = 2.0 * oneOver2PiR2 * s.Nb1 * (mQa[ii][1] * std::sin(theta) - mQa[ii][2] * std::cos(theta));
    H[1][ii + 3] = -oneOver2PiR2 * mQa[ii][0] * s.Nb1 * std::sin(theta);
    H[2][ii + 3] = oneOver2PiR2 * mQa[ii][0] * s.Nb1 * std::cos(theta);
    H[0][ii + 9] = 2.0 * oneOver2PiR2 * s.Nb2 * (mQb[ii][1] * std::sin(theta) - mQb[ii][2] * std::cos(theta));
    H[1][ii + 9] = -oneOver2PiR2 * mQb[ii][0] * s.Nb2 * std::sin(theta);
    H[2][ii + 9] = oneOver2PiR2 * mQb[ii][0] * s.Nb2 * std::cos(theta);
  }
  // Hf = mQc * Hf
  Hf = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 12; ++j)
      for (int k = 0; k < 3; ++k) Hf[i][j] += mQc[i][k] * H[k][j];
}

M3 skew(const std::array<double, 3>& th) {
  return {{{0.0, -th[2], th[1]}, {th[2], 0.0, -th[0]}, {-th[1], th[0], 0.0}}};
}

CrdTransf3dGeometry beam_geometry(const EbipBeam& b) {
  CrdTransf3dGeometry g;
  if (crd_transf_3d_geometry(b.transf, b.xi.data(), b.xj.data(), g) != 0)
    throw std::invalid_argument("embedded beam interface: the transformation of beam element " +
                                std::to_string(b.tag) + " cannot be formed");
  return g;
}

}  // namespace

bool ebip_inv_iso_mapping(const std::array<std::array<double, 3>, 8>& X, const std::array<double, 3>& P,
                          double& xi, double& eta, double& zeta, bool& inside) {
  // The trilinear map's coefficients (x1 .. x8 are OpenSees' 1-based nodes).
  auto coeffs = [&](int d, double& a, double& a_xi, double& a_eta, double& a_zeta, double& a_xe, double& a_xz,
                    double& a_ez, double& a_xez) {
    const double x1 = X[0][d], x2 = X[1][d], x3 = X[2][d], x4 = X[3][d];
    const double x5 = X[4][d], x6 = X[5][d], x7 = X[6][d], x8 = X[7][d];
    a = x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 - 8 * P[d];
    a_xi = -x1 + x2 + x3 - x4 - x5 + x6 + x7 - x8;
    a_eta = -x1 - x2 + x3 + x4 - x5 - x6 + x7 + x8;
    a_zeta = -x1 - x2 - x3 - x4 + x5 + x6 + x7 + x8;
    a_xe = x1 - x2 + x3 - x4 + x5 - x6 + x7 - x8;
    a_xz = x1 - x2 - x3 + x4 - x5 + x6 + x7 - x8;
    a_ez = x1 + x2 - x3 - x4 - x5 - x6 + x7 + x8;
    a_xez = -x1 + x2 - x3 + x4 + x5 - x6 + x7 - x8;
  };
  double c[3][8];
  for (int d = 0; d < 3; ++d) coeffs(d, c[d][0], c[d][1], c[d][2], c[d][3], c[d][4], c[d][5], c[d][6], c[d][7]);

  M3 R{};
  for (int d = 0; d < 3; ++d) {
    R[d][0] = c[d][1];
    R[d][1] = c[d][2];
    R[d][2] = c[d][3];
  }
  std::array<double, 3> A{};
  inside = true;
  if (!solve3(R, {-c[0][0], -c[1][0], -c[2][0]}, A)) return false;
  xi = A[0];
  eta = A[1];
  zeta = A[2];
  for (int ii = 1; ii <= 20; ++ii) {
    std::array<double, 3> res{};
    for (int d = 0; d < 3; ++d)
      res[d] = c[d][0] + c[d][1] * xi + c[d][2] * eta + c[d][3] * zeta + c[d][4] * xi * eta + c[d][5] * xi * zeta +
               c[d][6] * eta * zeta + c[d][7] * xi * eta * zeta;
    if (std::sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]) < 1.0e-10) {
      if ((xi < -1) || (xi > 1) || (eta < -1) || (eta > 1) || (zeta < -1) || (zeta > 1)) inside = false;
      return true;
    }
    for (int d = 0; d < 3; ++d) {
      R[d][0] = c[d][1] + c[d][4] * eta + c[d][5] * zeta + c[d][7] * eta * zeta;
      R[d][1] = c[d][2] + c[d][4] * xi + c[d][6] * zeta + c[d][7] * xi * zeta;
      R[d][2] = c[d][3] + c[d][5] * xi + c[d][6] * eta + c[d][7] * xi * eta;
    }
    if (!solve3(R, res, A)) return false;
    xi -= A[0];
    eta -= A[1];
    zeta -= A[2];
  }
  return false;  // not converged in 20 steps (OpenSees: inBounds stays true)
}

EmbeddedBeamInterface embedded_beam_interface(const std::vector<EbipBeam>& beams,
                                              const std::vector<EbipBrick>& bricks, const EbipOptions& opt) {
  if (!(opt.radius > 0.0)) throw std::invalid_argument("embedded beam interface: the radius must be positive");
  if (opt.nP < 1 || opt.nL < 1) throw std::invalid_argument("embedded beam interface: nP and nL must be at least 1");
  EmbeddedBeamInterface ebi;
  ebi.radius = opt.radius;
  const int nP = opt.nP, nL = opt.nL;

  // TclCommand_GenerateInterfacePoints: for each beam, nL x nP points; each to the first brick that holds it.
  // OpenSees tries every brick in the command's order; here only the bricks whose bounding box (grown by a margin
  // above the search's residual of 1e-10) holds the point, in the same order: a point a brick holds lies in the
  // convex hull of its nodes, so the same brick takes it (and the search is no longer quadratic in the model).
  const std::size_t nbrick = bricks.size();
  std::vector<std::array<double, 6>> box(nbrick);  // lo x y z, hi x y z
  double glo[3] = {1e300, 1e300, 1e300}, ghi[3] = {-1e300, -1e300, -1e300};
  for (std::size_t s = 0; s < nbrick; ++s) {
    auto& bx = box[s];
    for (int d = 0; d < 3; ++d) {
      bx[d] = 1e300;
      bx[3 + d] = -1e300;
    }
    for (const auto& x : bricks[s].x)
      for (int d = 0; d < 3; ++d) {
        bx[d] = std::min(bx[d], x[static_cast<std::size_t>(d)]);
        bx[3 + d] = std::max(bx[3 + d], x[static_cast<std::size_t>(d)]);
      }
    const double margin = 1e-8 * std::max({bx[3] - bx[0], bx[4] - bx[1], bx[5] - bx[2]}) + 1e-9;
    for (int d = 0; d < 3; ++d) {
      bx[d] -= margin;
      bx[3 + d] += margin;
      glo[d] = std::min(glo[d], bx[d]);
      ghi[d] = std::max(ghi[d], bx[3 + d]);
    }
  }
  // Bins: about one brick a bin.
  int nbin[3] = {1, 1, 1};
  if (nbrick > 0) {
    const double ext[3] = {ghi[0] - glo[0], ghi[1] - glo[1], ghi[2] - glo[2]};
    const double vol = std::max(ext[0], 1e-300) * std::max(ext[1], 1e-300) * std::max(ext[2], 1e-300);
    const double h = std::cbrt(vol / static_cast<double>(nbrick));
    for (int d = 0; d < 3; ++d) nbin[d] = std::clamp(static_cast<int>(std::ceil(ext[d] / std::max(h, 1e-300))), 1, 512);
  }
  const auto bin_of = [&](int d, double x) {
    const double ext = ghi[d] - glo[d];
    const int i = ext > 0.0 ? static_cast<int>((x - glo[d]) / ext * nbin[d]) : 0;
    return std::clamp(i, 0, nbin[d] - 1);
  };
  std::vector<std::vector<int>> bins(static_cast<std::size_t>(nbin[0]) * nbin[1] * nbin[2]);
  for (std::size_t s = 0; s < nbrick; ++s) {
    const auto& bx = box[s];
    for (int i = bin_of(0, bx[0]); i <= bin_of(0, bx[3]); ++i)
      for (int j = bin_of(1, bx[1]); j <= bin_of(1, bx[4]); ++j)
        for (int k = bin_of(2, bx[2]); k <= bin_of(2, bx[5]); ++k)
          bins[(static_cast<std::size_t>(k) * nbin[1] + j) * nbin[0] + i].push_back(static_cast<int>(s));  // ascending s
  }
  for (std::size_t bc = 0; bc < beams.size(); ++bc) {
    const EbipBeam& b = beams[bc];
    const CrdTransf3dGeometry g = beam_geometry(b);
    const double* loc_x = g.R[0];
    const double* loc_y = g.R[1];
    const double* loc_z = g.R[2];
    const double L1x = b.xi[0], L1y = b.xi[1], L1z = b.xi[2];
    const double L = std::sqrt(std::pow(b.xj[0] - L1x, 2.0) + std::pow(b.xj[1] - L1y, 2.0) + std::pow(b.xj[2] - L1z, 2.0));
    const double area = 2.0 * kPi * opt.radius * L / nP / nL;
    for (int jj = 0; jj < nP * nL; ++jj) {
      const int ii = jj / nP, kk = jj % nP;
      const double t = (0.5 + static_cast<double>(kk)) / nP * 2.0 * kPi;
      const double cX = (1.0 + 2.0 * ii) / (2.0 * nL) * L;
      const double cY = opt.radius * std::cos(t);
      const double cZ = opt.radius * std::sin(t);
      const std::array<double, 3> p = {cX * loc_x[0] + cY * loc_y[0] + cZ * loc_z[0] + L1x,
                                       cX * loc_x[1] + cY * loc_y[1] + cZ * loc_z[1] + L1y,
                                       cX * loc_x[2] + cY * loc_y[2] + cZ * loc_z[2] + L1z};
      const auto& cand = bins[(static_cast<std::size_t>(bin_of(2, p[2])) * nbin[1] + bin_of(1, p[1])) * nbin[0] + bin_of(0, p[0])];
      for (const int si : cand) {
        const auto s = static_cast<std::size_t>(si);
        const auto& bx = box[s];
        if (p[0] < bx[0] || p[0] > bx[3] || p[1] < bx[1] || p[1] > bx[4] || p[2] < bx[2] || p[2] > bx[5]) continue;
        double xi = 0, eta = 0, zeta = 0;
        bool inside = false;
        const bool converged = ebip_inv_iso_mapping(bricks[s].x, p, xi, eta, zeta, inside);
        if (!converged) {
          ++ebi.points_not_converged;  // OpenSees would keep this point here (the deviation)
          continue;
        }
        if (!inside) continue;
        EbipPoint q;
        q.beam = static_cast<int>(bc);
        q.brick = static_cast<int>(s);
        q.xi = xi;
        q.eta = eta;
        q.zeta = zeta;
        q.rho = 2.0 * (1.0 + 2.0 * ii) / (2.0 * nL) - 1.0;
        q.theta = t;
        q.area = area;
        q.length = L;
        ebi.points.push_back(q);
        break;
      }
    }
  }
  if (ebi.points.empty()) return ebi;

  // The element's nodes (std::set order) and its maps.
  std::set<io::Tag> uniqueSolid, uniqueBeam;
  for (const auto& q : ebi.points) {
    for (const auto n : bricks[static_cast<std::size_t>(q.brick)].nodes) uniqueSolid.insert(n);
    uniqueBeam.insert(beams[static_cast<std::size_t>(q.beam)].node_i);
    uniqueBeam.insert(beams[static_cast<std::size_t>(q.beam)].node_j);
  }
  ebi.solid_nodes.assign(uniqueSolid.begin(), uniqueSolid.end());
  ebi.beam_nodes.assign(uniqueBeam.begin(), uniqueBeam.end());
  std::map<io::Tag, int> m_solidNodeMap, m_beamNodeMap;
  for (std::size_t i = 0; i < ebi.solid_nodes.size(); ++i) m_solidNodeMap[ebi.solid_nodes[i]] = static_cast<int>(i);
  for (std::size_t i = 0; i < ebi.beam_nodes.size(); ++i) m_beamNodeMap[ebi.beam_nodes[i]] = static_cast<int>(i);

  // setDomain: mQa from the first point's beam element, for every point.
  const CrdTransf3dGeometry g0 = beam_geometry(beams[static_cast<std::size_t>(ebi.points[0].beam)]);
  Q3 mQa{};
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) {
      mQa[i][k] = g0.R[k][i];
      ebi.R[k][i] = g0.R[k][i];
    }
  std::array<double, 3> c2{}, c3{};
  for (int jj = 0; jj < 3; ++jj) {
    c2[jj] = mQa[jj][1];
    c3[jj] = mQa[jj][2];
  }
  const M3 S2 = skew(c2), S3 = skew(c3);

  const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
  ebi.A.assign(static_cast<std::size_t>(ns) * nb, 0.0);
  ebi.B.assign(static_cast<std::size_t>(nb) * nb, 0.0);
  auto A = [&](int r, int c) -> double& { return ebi.A[static_cast<std::size_t>(r) * nb + c]; };
  auto B = [&](int r, int c) -> double& { return ebi.B[static_cast<std::size_t>(r) * nb + c]; };

  for (const auto& q : ebi.points) {
    // updateShapeFuncs
    const double xi = q.xi, eta = q.eta, zeta = q.zeta;
    double m_Ns[8];
    m_Ns[0] = 0.125 * (1 - xi) * (1 - eta) * (1 - zeta);
    m_Ns[1] = 0.125 * (1 + xi) * (1 - eta) * (1 - zeta);
    m_Ns[2] = 0.125 * (1 + xi) * (1 + eta) * (1 - zeta);
    m_Ns[3] = 0.125 * (1 - xi) * (1 + eta) * (1 - zeta);
    m_Ns[4] = 0.125 * (1 - xi) * (1 - eta) * (1 + zeta);
    m_Ns[5] = 0.125 * (1 + xi) * (1 - eta) * (1 + zeta);
    m_Ns[6] = 0.125 * (1 + xi) * (1 + eta) * (1 + zeta);
    m_Ns[7] = 0.125 * (1 - xi) * (1 + eta) * (1 + zeta);
    const BeamShapes s = beam_shapes(q.rho, q.length);
    M3x12 mHf, mBphi, mBu;
    compute_hf(s, mQa, ebi.radius, q.theta, mHf);
    compute_bphi_and_bu(s, mQa, q.length, mBphi, mBu);

    // Hb = Bu - R (cos(theta) skew(c2) + sin(theta) skew(c3)) Bphi
    M3 Sk{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        Sk[i][j] = ebi.radius * (std::cos(q.theta) * S2[i][j] + std::sin(q.theta) * S3[i][j]);
    M3x12 Hb{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 12; ++j) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k) v += Sk[i][k] * mBphi[k][j];
        Hb[i][j] = mBu[i][j] - v;
      }

    const EbipBeam& beam = beams[static_cast<std::size_t>(q.beam)];
    const int beamNodeInA1 = m_beamNodeMap[beam.node_i];
    const int beamNodeInA2 = m_beamNodeMap[beam.node_j];
    const EbipBrick& brick = bricks[static_cast<std::size_t>(q.brick)];
    for (int jj = 0; jj < 8; ++jj) {
      const int solidNodeInA = m_solidNodeMap[brick.nodes[static_cast<std::size_t>(jj)]];
      const double curNs = m_Ns[jj];
      for (int kk = 0; kk < 6; ++kk)
        for (int r = 0; r < 3; ++r) {
          A(3 * solidNodeInA + r, 6 * beamNodeInA1 + kk) += curNs * mHf[r][kk] * q.area;
          A(3 * solidNodeInA + r, 6 * beamNodeInA2 + kk) += curNs * mHf[r][kk + 6] * q.area;
        }
    }
    // temp = Hb^T Hf area
    double temp[12][12];
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 12; ++j) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k) v += Hb[k][i] * mHf[k][j];
        temp[i][j] = v * q.area;
      }
    for (int jj = 0; jj < 6; ++jj)
      for (int kk = 0; kk < 6; ++kk) {
        B(6 * beamNodeInA1 + jj, 6 * beamNodeInA1 + kk) += temp[jj][kk];
        B(6 * beamNodeInA1 + jj, 6 * beamNodeInA2 + kk) += temp[jj][kk + 6];
        B(6 * beamNodeInA2 + jj, 6 * beamNodeInA1 + kk) += temp[jj + 6][kk];
        B(6 * beamNodeInA2 + jj, 6 * beamNodeInA2 + kk) += temp[jj + 6][kk + 6];
      }
  }
  return ebi;
}

std::vector<double> embedded_beam_interface_stiffness(const EmbeddedBeamInterface& ebi, double penalty) {
  const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs(), n = ns + nb;
  std::vector<double> K(static_cast<std::size_t>(n) * n, 0.0);
  auto A = [&](int r, int c) { return ebi.A[static_cast<std::size_t>(r) * nb + c]; };
  auto B = [&](int r, int c) { return ebi.B[static_cast<std::size_t>(r) * nb + c]; };
  // [A; -B] [A; -B]^T
  auto row = [&](int i, int k) { return i < ns ? A(i, k) : -B(i - ns, k); };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double v = 0.0;
      for (int k = 0; k < nb; ++k) v += row(i, k) * row(j, k);
      K[static_cast<std::size_t>(i) * n + j] = penalty * v;
    }
  return K;
}

EbipRows embedded_beam_interface_rows(const EmbeddedBeamInterface& ebi, const std::vector<char>& held) {
  const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
  if (nb == 0) throw std::invalid_argument("embedded beam interface: no points, no tie");
  if (static_cast<int>(held.size()) != nb) throw std::invalid_argument("embedded beam interface: held has the wrong size");
  std::vector<int> E, Hd;
  for (int r = 0; r < nb; ++r) (held[static_cast<std::size_t>(r)] ? Hd : E).push_back(r);
  const auto ne = static_cast<Eigen::Index>(E.size()), nh = static_cast<Eigen::Index>(Hd.size());
  using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMat> A(ebi.A.data(), ns, nb), B(ebi.B.data(), nb, nb);
  Eigen::MatrixXd BEEt(ne, ne), AEt(ne, ns), BHEt(ne, nh);
  for (Eigen::Index i = 0; i < ne; ++i) {
    for (Eigen::Index j = 0; j < ne; ++j) BEEt(i, j) = B(E[static_cast<std::size_t>(j)], E[static_cast<std::size_t>(i)]);
    for (Eigen::Index h = 0; h < nh; ++h) BHEt(i, h) = B(Hd[static_cast<std::size_t>(h)], E[static_cast<std::size_t>(i)]);
    AEt.row(i) = A.col(E[static_cast<std::size_t>(i)]).transpose();
  }
  const Eigen::PartialPivLU<Eigen::MatrixXd> lu(BEEt);
  EbipRows r;
  r.condition = 1.0 / lu.rcond();
  if (!std::isfinite(r.condition)) throw std::invalid_argument("embedded beam interface: the tie is singular");
  const Eigen::MatrixXd WE = lu.solve(AEt);
  const Eigen::MatrixXd WHE = -lu.solve(BHEt);
  r.W.assign(static_cast<std::size_t>(nb) * static_cast<std::size_t>(ns), 0.0);
  r.WH.assign(static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb), 0.0);
  for (Eigen::Index i = 0; i < ne; ++i) {
    const auto row = static_cast<std::size_t>(E[static_cast<std::size_t>(i)]);
    for (Eigen::Index c = 0; c < ns; ++c) r.W[row * static_cast<std::size_t>(ns) + static_cast<std::size_t>(c)] = WE(i, c);
    for (Eigen::Index h = 0; h < nh; ++h)
      r.WH[row * static_cast<std::size_t>(nb) + static_cast<std::size_t>(Hd[static_cast<std::size_t>(h)])] = WHE(i, h);
  }
  return r;
}

EbipRows embedded_beam_interface_rows(const EmbeddedBeamInterface& ebi) {
  const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
  if (nb == 0) throw std::invalid_argument("embedded beam interface: no points, no tie");
  using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMat> A(ebi.A.data(), ns, nb), B(ebi.B.data(), nb, nb);
  const Eigen::PartialPivLU<Eigen::MatrixXd> lu(B.transpose());
  EbipRows r;
  r.condition = 1.0 / lu.rcond();
  if (!std::isfinite(r.condition)) throw std::invalid_argument("embedded beam interface: the tie is singular");
  const RowMat W = lu.solve(Eigen::MatrixXd(A.transpose()));
  r.W.assign(W.data(), W.data() + W.size());
  return r;
}

std::vector<EbipSetup> tie_embedded_beam_interfaces(io::Model& model) {
  std::vector<EbipSetup> out;
  if (model.pile_interfaces.empty()) return out;
  std::unordered_map<io::Tag, std::size_t> node_at;
  for (std::size_t i = 0; i < model.nodes.tags.size(); ++i) node_at[model.nodes.tags[i]] = i;
  const auto coords = [&](io::Tag tag) {
    const auto it = node_at.find(tag);
    if (it == node_at.end()) throw io::ModelError("embedded beam interface: node " + std::to_string(tag) + " does not exist");
    return std::array<double, 3>{model.nodes.coords[3 * it->second], model.nodes.coords[3 * it->second + 1],
                                 model.nodes.coords[3 * it->second + 2]};
  };
  std::unordered_map<io::Tag, std::pair<std::size_t, std::size_t>> element_at;  // tag -> (group, index)
  for (std::size_t g = 0; g < model.elements.size(); ++g)
    for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) element_at[model.elements[g].tags[e]] = {g, e};
  const auto is_brick = [](io::ElementType t) { return t == io::ElementType::StdBrick || t == io::ElementType::SSPbrick; };
  const auto brick_of = [&](io::Tag tag, const std::string& what) {
    const auto it = element_at.find(tag);
    if (it == element_at.end()) throw io::ModelError(what + ": element " + std::to_string(tag) + " does not exist");
    const auto& g = model.elements[it->second.first];
    if (!is_brick(g.type)) throw io::ModelError(what + ": element " + std::to_string(tag) + " is not a brick");
    EbipBrick b;
    b.tag = tag;
    for (std::size_t a = 0; a < 8; ++a) {
      b.nodes[a] = g.connectivity[8 * it->second.second + a];
      b.x[a] = coords(b.nodes[a]);
    }
    return b;
  };
  for (std::size_t k = 0; k < model.pile_interfaces.size(); ++k) {
    const auto& pi = model.pile_interfaces[k];
    EbipSetup rep;
    rep.name = pi.name.empty() ? std::to_string(k) : pi.name;
    rep.radius = pi.radius;
    if (pi.elements.empty()) {
      out.push_back(std::move(rep));
      continue;
    }
    const std::string what = "pile interface " + rep.name;
    std::vector<EbipBeam> beams;
    for (const auto t : pi.elements) {
      const auto it = element_at.find(t);
      if (it == element_at.end()) throw io::ModelError(what + ": element " + std::to_string(t) + " does not exist");
      const auto& g = model.elements[it->second.first];
      if (!io::is_beam(g.type))
        throw io::UnsupportedComponent("unsupported component: " + what + ": element " + std::to_string(t) +
                                       " is not a dispBeamColumn or forceBeamColumn element");
      EbipBeam b;
      b.tag = t;
      b.node_i = g.connectivity[2 * it->second.second];
      b.node_j = g.connectivity[2 * it->second.second + 1];
      b.xi = coords(b.node_i);
      b.xj = coords(b.node_j);
      for (int d = 0; d < 3; ++d) {
        b.transf.vecxz[d] = g.beam.vecxz[static_cast<std::size_t>(d)];
        b.transf.nodeIOffset[d] = g.beam.offset_i[static_cast<std::size_t>(d)];
        b.transf.nodeJOffset[d] = g.beam.offset_j[static_cast<std::size_t>(d)];
      }
      beams.push_back(b);
    }
    // The bricks in the command's order (OpenSees: the first that holds a point takes it); every brick by tag
    // when the interface names none.
    std::vector<EbipBrick> bricks;
    if (!pi.bricks.empty()) {
      for (const auto t : pi.bricks) bricks.push_back(brick_of(t, what));
    } else {
      std::vector<io::Tag> tags;
      for (const auto& g : model.elements)
        if (is_brick(g.type)) tags.insert(tags.end(), g.tags.begin(), g.tags.end());
      std::sort(tags.begin(), tags.end());
      for (const auto t : tags) bricks.push_back(brick_of(t, what));
    }
    EbipOptions opt;
    opt.radius = pi.radius;
    opt.nP = pi.n_peri;
    opt.nL = pi.n_long;
    // Each pile (a connected chain of the interface's beams) is tied on its own: B couples only the beam DOFs of one
    // chain, so the tie of the whole interface is the piles' ties side by side, and solving it at once (as one
    // OpenSees element does) would make W dense across piles (docs/deviations.md: each pile's local axes are its own).
    std::vector<int> parent(beams.size());
    for (std::size_t b = 0; b < beams.size(); ++b) parent[b] = static_cast<int>(b);
    const auto root = [&](int x) {
      while (parent[static_cast<std::size_t>(x)] != x) x = parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
      return x;
    };
    {
      std::unordered_map<io::Tag, int> first_beam_at;
      for (std::size_t b = 0; b < beams.size(); ++b)
        for (const auto n : {beams[b].node_i, beams[b].node_j}) {
          const auto [it, fresh] = first_beam_at.emplace(n, static_cast<int>(b));
          if (!fresh) parent[static_cast<std::size_t>(root(static_cast<int>(b)))] = root(it->second);
        }
    }
    std::map<int, std::vector<EbipBeam>> chains;  // by the chain's first beam in the command's order
    {
      std::unordered_map<int, int> first_of;
      for (std::size_t b = 0; b < beams.size(); ++b) first_of.emplace(root(static_cast<int>(b)), static_cast<int>(b));
      for (std::size_t b = 0; b < beams.size(); ++b) chains[first_of.at(root(static_cast<int>(b)))].push_back(beams[b]);
    }
    for (const auto& [first, chain] : chains) {
      const EmbeddedBeamInterface ebi = embedded_beam_interface(chain, bricks, opt);
      if (ebi.points.empty())
        throw io::UnsupportedComponent("unsupported component: " + what + ": the pile of element " + std::to_string(chain.front().tag) +
                                       " has no point in a brick");
      const int ns = ebi.num_solid_dofs(), nb = ebi.num_beam_dofs();
      // Beam DOFs another tie of the model defines keep that tie (their own conditions dropped): fixed DOFs (held at
      // zero), and DOFs tied by an equalDOF, an embedded node, a rigid link or diaphragm, or another interface's row
      // (held at their own motion, which the other rows take as known).
      std::vector<char> held(static_cast<std::size_t>(nb), 0), fixed_dof(static_cast<std::size_t>(nb), 0);
      int held_here = 0;
      {
        std::unordered_map<io::Tag, int> beam_index;
        for (std::size_t i = 0; i < ebi.beam_nodes.size(); ++i) beam_index[ebi.beam_nodes[i]] = static_cast<int>(i);
        const auto hold = [&](io::Tag node, int d, bool fixed) {
          const auto it = beam_index.find(node);
          if (it == beam_index.end() || d < 0 || d >= 6) return;
          const auto r = static_cast<std::size_t>(6 * it->second + d);
          if (fixed) fixed_dof[r] = 1;
          if (!held[r]) {
            held[r] = 1;
            ++held_here;
          }
        };
        for (std::size_t r = 0; r < model.fix.node.size(); ++r) hold(model.fix.node[r], model.fix.dof[r] - 1, true);
        for (std::size_t r = 0; r < model.equal_dof.retained.size(); ++r) {
          hold(model.equal_dof.retained[r], model.equal_dof.dof[r] - 1, false);
          hold(model.equal_dof.constrained[r], model.equal_dof.dof[r] - 1, false);
        }
        for (const auto& en : model.embedded_nodes)
          for (int d = 0; d < (en.rot ? 6 : 3); ++d) hold(en.node, d, false);
        for (const auto& l : model.rigid_links)
          for (int d = 0; d < (l.type == "bar" ? 3 : 6); ++d) hold(l.slave, d, false);
        for (const auto& dg : model.rigid_diaphragms) {
          // The in-plane translations and the rotation about the normal (perp 1, 2, 3: x, y, z).
          const int a = dg.perp % 3, b = (dg.perp + 1) % 3, rot = 3 + dg.perp - 1;
          for (const auto s : dg.slaves) {
            hold(s, a, false);
            hold(s, b, false);
            hold(s, rot, false);
          }
        }
        for (const auto& w : model.weighted_dofs) hold(w.node, w.dof, false);
      }
      int fixed_here = 0;
      for (int r = 0; r < nb; ++r) fixed_here += fixed_dof[static_cast<std::size_t>(r)];
      rep.fixed_dofs += fixed_here;
      rep.tied_dofs += held_here - fixed_here;
      const EbipRows rows = held_here > 0 ? embedded_beam_interface_rows(ebi, held) : embedded_beam_interface_rows(ebi);
      for (int r = 0; r < nb; ++r) {
        if (held[static_cast<std::size_t>(r)]) continue;
        io::WeightedDof w;
        w.node = ebi.beam_nodes[static_cast<std::size_t>(r / 6)];
        w.dof = r % 6;
        w.exact = true;
        for (int c = 0; c < ns; ++c) {
          const double v = rows.W[static_cast<std::size_t>(r) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(c)];
          if (v != 0.0) w.terms.push_back({ebi.solid_nodes[static_cast<std::size_t>(c / 3)], c % 3, v});
        }
        // The held DOFs' motion (a fixed DOF's is zero: no term).
        if (!rows.WH.empty())
          for (int h = 0; h < nb; ++h) {
            if (!held[static_cast<std::size_t>(h)] || fixed_dof[static_cast<std::size_t>(h)]) continue;
            const double v = rows.WH[static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) + static_cast<std::size_t>(h)];
            if (v != 0.0) w.terms.push_back({ebi.beam_nodes[static_cast<std::size_t>(h / 6)], h % 6, v});
          }
        model.weighted_dofs.push_back(std::move(w));
      }
      rep.points += static_cast<int>(ebi.points.size());
      rep.beam_nodes += static_cast<int>(ebi.beam_nodes.size());
      rep.solid_nodes += static_cast<int>(ebi.solid_nodes.size());
      rep.searches_not_converged += ebi.points_not_converged;
      rep.condition = std::max(rep.condition, rows.condition);
      ++rep.piles;
      // OpenSees' tie locks a pile in bricks wider than it, and zig-zags with two pile nodes or more in a brick
      // (docs/design.md, "OpenSees' tie and the reduced tie in the profile study").
      std::map<int, std::set<io::Tag>> nodes_in_brick;
      for (const auto& q : ebi.points) {
        const auto& b = chain[static_cast<std::size_t>(q.beam)];
        nodes_in_brick[q.brick].insert(b.node_i);
        nodes_in_brick[q.brick].insert(b.node_j);
      }
      for (const auto& [bi, nodes] : nodes_in_brick) {
        const auto& x = bricks[static_cast<std::size_t>(bi)].x;
        double lo[3] = {x[0][0], x[0][1], x[0][2]}, hi[3] = {x[0][0], x[0][1], x[0][2]};
        for (const auto& pt : x)
          for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], pt[static_cast<std::size_t>(d)]);
            hi[d] = std::max(hi[d], pt[static_cast<std::size_t>(d)]);
          }
        rep.widest = std::max(rep.widest, std::cbrt((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])));
        rep.most_nodes = std::max(rep.most_nodes, static_cast<int>(nodes.size()));
      }
    }
    for (const auto e : pi.elements) {
      const auto& g = model.elements[element_at.at(e).first];
      if (g.beam.density == 0.0 && !(g.beam.mass_per_length > 0.0)) rep.massless = true;
    }
    out.push_back(std::move(rep));
  }
  model.pile_interfaces.clear();
  return out;
}

void add_warnings(EbipSetup& r) {
  const std::string what = "pile interface " + r.name;
  if (r.widest > 2.0 * r.radius * 1.5 || r.most_nodes > 3)
    r.warnings.push_back(what + ": OpenSees' embedded beam interface is accurate only with bricks about the pile's "
                         "diameter and at most one pile node inside a brick; here bricks up to " +
                         std::to_string(r.widest) + " for a diameter of " + std::to_string(2.0 * r.radius) +
                         ", and a brick touches up to " + std::to_string(r.most_nodes) +
                         " pile nodes (the pile may lock: too stiff, and its shear may zig-zag)");
  // The explicit stable step is bounded element by element; a beam without a mass of its own has no bound, and
  // through the tie its stiffness acts on the soil's masses, so the step check would not cover it.
  if (r.massless)
    r.warnings.push_back(what + ": some of its beams have no mass of their own (density 0 and no mass per length); "
                         "in explicit stages the stable step is then not bounded through OpenSees' tie: give the "
                         "piles' beams their density");
  if (r.fixed_dofs > 0)
    r.warnings.push_back(what + ": " + std::to_string(r.fixed_dofs) +
                         " beam DOFs of the interface are fixed in the model; they keep their fix and their own tie "
                         "conditions are dropped (OpenSees keeps them as penalties; docs/deviations.md)");
  if (r.tied_dofs > 0)
    r.warnings.push_back(what + ": " + std::to_string(r.tied_dofs) +
                         " beam DOFs of the interface are tied by another constraint (an embedded node, equalDOF, rigid "
                         "link or diaphragm, another interface); they keep that tie, their own tie conditions are dropped "
                         "and the pile's other nodes are tied to the soil with their motion as known (OpenSees keeps "
                         "both as penalties; docs/deviations.md)");
  if (r.searches_not_converged > 0)
    r.warnings.push_back(what + ": " + std::to_string(r.searches_not_converged) +
                         " point searches did not converge in a brick and were left out of it (OpenSees would keep "
                         "them there; docs/deviations.md)");
}

std::vector<EbipSetup> add_embedded_beam_interfaces(io::Model& model) {
  auto out = tie_embedded_beam_interfaces(model);
  for (auto& r : out) add_warnings(r);
  return out;
}

}  // namespace femorax::compile
