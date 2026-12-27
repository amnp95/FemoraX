#pragma once

// Contacts solved in the step (docs/design.md, "Contacts solved in the step"; compile/contacts.hpp, physics/interfaces/
// contact_law.hpp). Explicit difference moves the nodes from the forces at the end of the last step,
//   x = v(n-1/2) + dtv a,  u(n+1) = u(n) + dt x.
// With contacts the motion x0 found that way is the one without them; their forces F change it to
//   x = x0 + dtv M^-1 H^T F,
// and F is what makes the end of the step keep the contact law: no overlap at u(n+1), no sliding below the friction limit. No
// stiffness enters, so the contacts do not shorten the stable step. This is the forward increment Lagrange multiplier method
// (Carpenter, Taylor and Katona 1991) with Coulomb friction; Dureisseix, Larousse, Gravouil and Di Stasio (2024) solve contact,
// friction and brittle interfaces in explicit steps the same way (CD-Lagrange).
//
// A contact alone on its nodes is found at once. Contacts that share nodes are found together, by sweeps: every contact corrects
// its force from the motion the last sweep left (ContactLaw::project, with r the sum of all it is coupled to, so that the
// sweeps converge whatever their number), then every equation adds the corrections in a fixed order (the same bits whatever the
// threads). A step starts from the forces of the last one, which change little in between, so a few sweeps do; a contact whose
// sides met in the last one starts from nothing: the force that stopped them is not the one that follows, and friction next to it
// would be driven against the motion.
//
// Dynamic relaxation (gravity) takes the same solve with its own mass and a step of 1. There the friction resists the
// sliding since the last committed state, as an implicit step's would, not that of the pseudo motion.
//
// Rigid floors: an equation in an exact mass block (compile::Compiled::mass_blocks) feels a contact through the block's inverse.

#include <Kokkos_Core.hpp>
#include <cstdint>
#include <vector>

#include "compile/batches.hpp"

namespace femorax::exec {

struct ContactSolve;  // what one solve reads and writes (solved_contacts.cpp)

class SolvedContacts {
 public:
  // How a solve runs (the same bits on a host): one host thread, one team of threads in one launch, or a launch for each of its
  // parts. Auto: by the number of contacts and the backend.
  enum class Way { Auto, Host, Team, Range };
  using Space = Kokkos::DefaultExecutionSpace;
  using Vec = Kokkos::View<double*, Space>;
  using IVec = Kokkos::View<std::int32_t*, Space>;

  explicit SolvedContacts(const compile::Contacts& host);
  std::int32_t count() const { return n_; }
  bool any_active() const { return active_count_ > 0; }

  // Which contacts act (staged construction). One that starts to act takes its gap and its place from the displacement u at
  // that moment, as every activated element does.
  void set_activity(const std::vector<std::int8_t>& active, const Vec& u);

  // The mass the forces act on, and what follows from it. mass: [equations] the diagonal; equations that are not active do not
  // move. inverse: of each of c's mass blocks, at its offset (null: the diagonal everywhere).
  void prepare(const compile::Compiled& c, const std::vector<double>& mass, const std::vector<double>* inverse);

  // After an explicit step's accelerations: a and the recorded velocity (when given) take the contact forces that the next step,
  // u + dt (vh + dtv a), needs.
  void solve(const Vec& u, const Vec& vh, const Vec& a, const Vec* v_rec, double dt, double dtv);
  // The step that follows the last solve changes (its size, the contacts that act, the stage): withdraw takes that solve back
  // out of a, and resume solves again if one was taken back. prepare may come in between.
  void withdraw(const Vec& a);
  void resume(const Vec& u, const Vec& vh, const Vec& a, double dt, double dtv);

  // Dynamic relaxation. add_forces: b += H^T F. relax: after a pseudo step (v its motion, u already moved by it) both take the
  // change of the contact forces. commit: the state u is committed (and at the start); back: the forces of the last commit.
  void add_forces(const Vec& b) const;
  void relax(const Vec& u, const Vec& v);
  void back();
  void commit(const Vec& u);

  struct Summary {
    std::int64_t closed = 0, sliding = 0;  // now
    double overlap = 0.0;                  // the largest at a step's end since the last clear
    double impact = 0.0, friction = 0.0;   // the work done on the model along the normals and in sliding (both <= 0 but for rounding)
    double sweeps = 0.0;                   // a step's mean
    std::int64_t most_sweeps = 0;
    std::int64_t unfinished = 0;           // steps that ended at the largest number of sweeps
  };
  Summary summary() const;
  void clear_summary();
  // The forces F, [3 x contacts] (normal, two tangents), on the host.
  std::vector<double> forces() const;

  // The sweeps stop when the largest change of a node's motion in one is below `tolerance` times the largest one the contact
  // forces make in the step, or after `most`.
  void set_sweeps(double tolerance, int most) { tolerance_ = tolerance, most_ = most; }
  std::int64_t device_bytes() const { return bytes_; }

  // For tests and benchmarks, before prepare.
  void set_way(Way way) { way_asked_ = way; }
  void launch(const ContactSolve& s);  // public for nvcc: no launch from a private function

 private:
  static constexpr std::int32_t kTeamContacts = 512, kTeamThreads = 1024, kHostShare = 512;
  ContactSolve parts() const;
  const compile::Contacts& host_;
  std::int32_t n_ = 0, ne_ = 0;  // contacts; the equations they move
  std::int64_t active_count_ = 0;
  std::vector<std::int8_t> active_;
  Way way_asked_ = Way::Auto, way_ = Way::Range;
  int team_ = 1;
  bool coupled_ = true;  // some contacts share an equation; otherwise one sweep finds every force
  double tolerance_ = 1e-4;
  int most_ = 50;
  Vec mu_, gap_, reference_;      // [n], [n], [3 n]: w at the activation
  IVec start_, eq_, local_;       // the contacts' terms: equations and their index among the ne_
  Vec weight_;                    // [3 terms]
  Vec r_;                         // [3 n]: 1 / (the coupling of a contact's normal and tangential parts), 0: not acting
  IVec hit_;                      // [n]: the last step's force stopped the sides' approach
  IVec touched_;                  // [ne_]: the equations
  IVec row_, contact_;            // an equation's contacts row_[i] .. row_[i + 1]
  Vec h_, g_;                     // [3 entries]: H^T and M^-1 H^T by equation
  Vec force_, kept_;              // [3 n]
  Vec place_;                     // [2 n]: the tangential parts of w at the last commit (relaxation)
  Vec x_, x0_, da_;               // [ne_]
  Vec target_, change_;           // [3 n]
  Vec overlap_, impact_, friction_;  // [n]
  Vec last_work_;                    // [2 n]: the last solve's part of impact_ and friction_
  bool applied_ = false, withdrawn_ = false;
  Kokkos::View<std::int64_t*, Space> count_;  // steps, sweeps, the most in a step, steps not finished
  // A solve in launches: the bits of the largest change and of the largest motion of a sweep, the last sweep that was needed (0: not
  // yet), the same where the host reads it.
  Kokkos::View<std::uint64_t**, Kokkos::LayoutLeft, Space> maxima_;
  Kokkos::View<std::int32_t, Space> last_;
  Kokkos::View<std::int32_t, Kokkos::SharedHostPinnedSpace> told_;
  std::int64_t bytes_ = 0;
};

}  // namespace femorax::exec
