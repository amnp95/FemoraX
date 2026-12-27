#include "exec/solved_contacts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

#include "exec/runtime.hpp"
#include "physics/interfaces/contact_law.hpp"

namespace femorax::exec {

namespace {

using Space = SolvedContacts::Space;
using Vec = SolvedContacts::Vec;
using IVec = SolvedContacts::IVec;
using Index = std::int32_t;
using Range = Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>;

// An overlap (what the sweeps left) is taken back over several steps, not at once: at once it would push the sides apart faster
// than they met. A sliding that the sweeps left is not taken back: a wall may stand in the way, and friction and wall would then
// push against each other harder with every sweep.
constexpr double kReturn = 0.2;

template <class T>
Kokkos::View<T*, Space> to_device(const char* name, const std::vector<T>& x) {
  Kokkos::View<T*, Space> out(name, x.size());
  auto h = Kokkos::create_mirror_view(out);
  for (std::size_t i = 0; i < x.size(); ++i) h(i) = x[i];
  Kokkos::deep_copy(out, h);
  return out;
}

}  // namespace

// One sweep, contact by contact and then equation by equation; the same code whatever launches it.
struct ContactSweep {
  Vec mu, r, weight, target, force, change, x, g;
  IVec start, local, row, contact;
  double dtv;

  // Returns the largest change of the motion that this contact asks for.
  KOKKOS_INLINE_FUNCTION double of_contact(Index c) const {
    const double rn = r(3 * c), rt = r(3 * c + 1);
    if (rn == 0.0) return 0.0;
    double w[3] = {target(3 * c), target(3 * c + 1), target(3 * c + 2)};
    for (Index t = start(c); t < start(c + 1); ++t) {
      const double xq = x(local(t));
      for (int k = 0; k < 3; ++k) w[k] += weight(3 * t + k) * xq;
    }
    double f[3] = {force(3 * c) - w[0] * rn / dtv, force(3 * c + 1) - w[1] * rt / dtv, force(3 * c + 2) - w[2] * rt / dtv};
    ContactLaw::project(mu(c), f);
    double largest = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double d = f[k] - force(3 * c + k);
      change(3 * c + k) = d;
      force(3 * c + k) = f[k];
      const double rk = k == 0 ? rn : rt;
      if (rk > 0.0) largest = Kokkos::fmax(largest, Kokkos::fabs(d) / rk);
    }
    return largest * dtv;
  }
  KOKKOS_INLINE_FUNCTION void of_equation(Index i) const {
    double s = 0.0;
    for (Index e = row(i); e < row(i + 1); ++e) {
      const Index c = contact(e);
      s += g(3 * e) * change(3 * c) + g(3 * e + 1) * change(3 * c + 1) + g(3 * e + 2) * change(3 * c + 2);
    }
    x(i) += dtv * s;
  }
};

SolvedContacts::SolvedContacts(const compile::Contacts& host) : host_(host), n_(host.count()) {
  if (n_ == 0) return;
  const auto n = static_cast<std::size_t>(n_);
  mu_ = to_device("contact_mu", host.mu);
  gap_ = to_device("contact_gap", host.gap);
  start_ = to_device("contact_start", host.start);
  eq_ = to_device("contact_eq", host.eq);
  weight_ = to_device("contact_weight", host.weight);
  local_ = IVec("contact_local", host.eq.size());
  reference_ = Vec("contact_reference", 3 * n);
  r_ = Vec("contact_r", 3 * n);
  force_ = Vec("contact_force", 3 * n);
  kept_ = Vec("contact_kept", 3 * n);
  place_ = Vec("contact_place", 2 * n);
  target_ = Vec("contact_target", 3 * n);
  change_ = Vec("contact_change", 3 * n);
  overlap_ = Vec("contact_overlap", n);
  impact_ = Vec("contact_impact", n);
  friction_ = Vec("contact_friction", n);
  last_work_ = Vec("contact_last_work", 2 * n);
  hit_ = IVec("contact_hit", n);
  count_ = Kokkos::View<std::int64_t*, Space>("contact_count", 4);
  active_ = host.active;
  active_count_ = std::count(active_.begin(), active_.end(), std::int8_t{1});
}

void SolvedContacts::set_activity(const std::vector<std::int8_t>& active, const Vec& u) {
  if (n_ == 0) return;
  std::vector<std::int8_t> changed(active.size());
  for (std::size_t c = 0; c < active.size(); ++c) changed[c] = active[c] != active_[c] ? (active[c] ? 1 : 2) : 0;
  active_ = active;
  active_count_ = std::count(active_.begin(), active_.end(), std::int8_t{1});
  const auto ch = to_device("contact_changed", changed);
  const auto start = start_, eq = eq_;
  const auto weight = weight_, reference = reference_, force = force_;
  Kokkos::parallel_for("contact_activity", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    if (ch(c) == 0) return;
    for (int k = 0; k < 3; ++k) force(3 * c + k) = 0.0;
    if (ch(c) == 2) return;
    double w[3] = {0.0, 0.0, 0.0};
    for (Index t = start(c); t < start(c + 1); ++t)
      for (int k = 0; k < 3; ++k) w[k] += weight(3 * t + k) * u(eq(t));
    for (int k = 0; k < 3; ++k) reference(3 * c + k) = w[k];
  });
  Kokkos::fence();
}

void SolvedContacts::prepare(const compile::Compiled& c, const std::vector<double>& mass, const std::vector<double>* inverse) {
  if (n_ == 0) return;
  const auto& h = host_;
  const auto& mb = c.mass_blocks;
  auto moves = [&](std::int32_t q) { return c.equation_active.empty() || c.equation_active[static_cast<std::size_t>(q)] != 0; };
  // The equations the contacts move: their own and the rest of the mass blocks those are in.
  std::map<std::int32_t, std::pair<std::int32_t, std::int32_t>> block_of;  // equation -> block, its place there
  if (inverse)
    for (std::size_t b = 0; b < mb.count(); ++b)
      for (auto i = mb.start[b]; i < mb.start[b + 1]; ++i)
        block_of[mb.eq[static_cast<std::size_t>(i)]] = {static_cast<std::int32_t>(b), i - mb.start[b]};
  std::map<std::int32_t, std::int32_t> index;
  for (std::int32_t k = 0; k < n_; ++k) {
    if (!active_[static_cast<std::size_t>(k)]) continue;
    for (auto t = h.start[static_cast<std::size_t>(k)]; t < h.start[static_cast<std::size_t>(k) + 1]; ++t) {
      const auto q = h.eq[static_cast<std::size_t>(t)];
      if (!moves(q)) continue;
      index.emplace(q, 0);
      if (const auto it = block_of.find(q); it != block_of.end())
        for (auto i = mb.start[static_cast<std::size_t>(it->second.first)]; i < mb.start[static_cast<std::size_t>(it->second.first) + 1]; ++i)
          index.emplace(mb.eq[static_cast<std::size_t>(i)], 0);
    }
  }
  std::vector<std::int32_t> touched;
  for (auto& [q, i] : index) i = static_cast<std::int32_t>(touched.size()), touched.push_back(q);
  ne_ = static_cast<std::int32_t>(touched.size());

  // H^T and M^-1 H^T by equation: entries in the contacts' order.
  using Entry = std::array<double, 6>;
  std::vector<std::map<std::int32_t, Entry>> rows(touched.size());
  std::vector<std::int32_t> local(h.eq.size(), 0);
  for (std::int32_t k = 0; k < n_; ++k) {
    if (!active_[static_cast<std::size_t>(k)]) continue;
    for (auto t = static_cast<std::size_t>(h.start[static_cast<std::size_t>(k)]); t < static_cast<std::size_t>(h.start[static_cast<std::size_t>(k) + 1]); ++t) {
      const auto it = index.find(h.eq[t]);
      if (it == index.end()) continue;  // held
      local[t] = it->second;
      auto& own = rows[static_cast<std::size_t>(it->second)].emplace(k, Entry{}).first->second;
      for (std::size_t d = 0; d < 3; ++d) own[d] += h.weight[3 * t + d];
      const auto bl = block_of.find(h.eq[t]);
      if (bl == block_of.end()) {
        for (std::size_t d = 0; d < 3; ++d) own[d + 3] += h.weight[3 * t + d] / mass[static_cast<std::size_t>(h.eq[t])];
        continue;
      }
      const auto b = static_cast<std::size_t>(bl->second.first);
      const auto nb = mb.start[b + 1] - mb.start[b];
      for (std::int32_t i = 0; i < nb; ++i) {
        const double inv = (*inverse)[static_cast<std::size_t>(mb.offset[b] + static_cast<std::int64_t>(i) * nb + bl->second.second)];
        auto& other = rows[static_cast<std::size_t>(index.at(mb.eq[static_cast<std::size_t>(mb.start[b] + i)]))].emplace(k, Entry{}).first->second;
        for (std::size_t d = 0; d < 3; ++d) other[d + 3] += inv * h.weight[3 * t + d];
      }
    }
  }
  std::vector<std::int32_t> row{0}, contact;
  std::vector<double> hh, gg;
  for (const auto& r : rows) {
    for (const auto& [k, e] : r) {
      contact.push_back(k);
      hh.insert(hh.end(), e.begin(), e.begin() + 3);
      gg.insert(gg.end(), e.begin() + 3, e.end());
    }
    row.push_back(static_cast<std::int32_t>(contact.size()));
  }

  // W = H M^-1 H^T. A sweep corrects each part of a contact's force by its own error over the sum of |W| along its row, which is
  // never below what W does to any set of forces: the sweeps cannot overshoot.
  std::vector<double> r(3 * static_cast<std::size_t>(n_), 0.0);
  for (std::int32_t k = 0; k < n_; ++k) {
    if (!active_[static_cast<std::size_t>(k)]) continue;
    std::map<std::int32_t, std::array<double, 9>> W;
    for (auto t = static_cast<std::size_t>(h.start[static_cast<std::size_t>(k)]); t < static_cast<std::size_t>(h.start[static_cast<std::size_t>(k) + 1]); ++t) {
      const auto it = index.find(h.eq[t]);
      if (it == index.end()) continue;
      for (const auto& [other, e] : rows[static_cast<std::size_t>(it->second)]) {
        auto& w = W.emplace(other, std::array<double, 9>{}).first->second;
        for (std::size_t i = 0; i < 3; ++i)
          for (std::size_t j = 0; j < 3; ++j) w[3 * i + j] += h.weight[3 * t + i] * e[3 + j];
      }
    }
    std::array<double, 3> sum{};
    for (const auto& [other, w] : W)
      for (std::size_t i = 0; i < 3; ++i) sum[i] += std::abs(w[3 * i]) + std::abs(w[3 * i + 1]) + std::abs(w[3 * i + 2]);
    const double tangential = std::max(sum[1], sum[2]);
    const auto at = 3 * static_cast<std::size_t>(k);
    r[at] = sum[0] > 0.0 ? 1.0 / sum[0] : 0.0;
    r[at + 1] = r[at + 2] = tangential > 0.0 ? 1.0 / tangential : 0.0;
  }
  r_ = to_device("contact_r", r);
  local_ = to_device("contact_local", local);
  touched_ = to_device("contact_equations", touched);
  row_ = to_device("contact_row", row);
  contact_ = to_device("contact_of", contact);
  h_ = to_device("contact_h", hh);
  g_ = to_device("contact_g", gg);
  x_ = Vec("contact_x", touched.size());
  x0_ = Vec("contact_x0", touched.size());
  da_ = Vec("contact_da", touched.size());
  bytes_ = static_cast<std::int64_t>(29 * static_cast<std::size_t>(n_) + 3 * h.eq.size() + 6 * contact.size() + 3 * touched.size()) * 8 +
           static_cast<std::int64_t>(2 * h.eq.size() + contact.size() + 2 * touched.size() + 2 * static_cast<std::size_t>(n_)) * 4;
}

void SolvedContacts::iterate(double dtv) {
  const ContactSweep s{mu_, r_, weight_, target_, force_, change_, x_, g_, start_, local_, row_, contact_, dtv};
  const auto force = force_, r = r_;
  const auto count = count_;
  const double tolerance = tolerance_;
  const int most = most_;
  int done = 0;
  bool finished = false;
  while (done < most && !finished) {
    ++done;
    double largest = 0.0, all = 0.0;
    Kokkos::parallel_reduce("contact_sweep", Range(0, n_), KOKKOS_LAMBDA(const Index c, double& m, double& a) {
      m = Kokkos::fmax(m, s.of_contact(c));
      if (r(3 * c) > 0.0) a = Kokkos::fmax(a, dtv * force(3 * c) / r(3 * c));
    }, Kokkos::Max<double>(largest), Kokkos::Max<double>(all));
    Kokkos::parallel_for("contact_equations", Range(0, ne_), KOKKOS_LAMBDA(const Index i) { s.of_equation(i); });
    finished = largest <= tolerance * all;
  }
  Kokkos::parallel_for("contact_count", Range(0, 1), KOKKOS_LAMBDA(const Index) {
    count(0) += 1;
    count(1) += done;
    count(2) = count(2) > done ? count(2) : done;
    count(3) += finished ? 0 : 1;
  });
}

void SolvedContacts::solve(const Vec& u, const Vec& vh, const Vec& a, const Vec* v_rec, double dt, double dtv) {
  if (!any_active()) return;
  const auto touched = touched_, start = start_, eq = eq_, local = local_, row = row_, contact = contact_, hit = hit_;
  const auto x = x_, x0 = x0_, da = da_, g = g_, force = force_, gap = gap_, reference = reference_, target = target_,
             weight = weight_, r = r_;
  Kokkos::parallel_for("contact_target", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    double open = gap(c) - reference(3 * c);
    if (r(3 * c) > 0.0)
      for (Index t = start(c); t < start(c + 1); ++t) open += weight(3 * t) * u(eq(t));
    target(3 * c) = (open > 0.0 ? open : kReturn * open) / dt;
    target(3 * c + 1) = target(3 * c + 2) = 0.0;
    if (hit(c))
      for (int k = 0; k < 3; ++k) force(3 * c + k) = 0.0;
  });
  Kokkos::parallel_for("contact_free", Range(0, ne_), KOKKOS_LAMBDA(const Index i) {
    x0(i) = vh(touched(i)) + dtv * a(touched(i));
    double s = 0.0;
    for (Index e = row(i); e < row(i + 1); ++e)
      for (int k = 0; k < 3; ++k) s += g(3 * e + k) * force(3 * contact(e) + k);
    x(i) = x0(i) + dtv * s;
  });
  iterate(dtv);
  Kokkos::parallel_for("contact_accelerate", Range(0, ne_), KOKKOS_LAMBDA(const Index i) {
    da(i) = (x(i) - x0(i)) / dtv;
    a(touched(i)) += da(i);
  });
  if (v_rec) {
    const Vec v = *v_rec;
    Kokkos::parallel_for("contact_velocity", Range(0, ne_), KOKKOS_LAMBDA(const Index i) { v(touched(i)) += 0.375 * dt * da(i); });
  }
  const auto overlap = overlap_, impact = impact_, friction = friction_, work = last_work_;
  Kokkos::parallel_for("contact_end", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    work(2 * c) = work(2 * c + 1) = 0.0;
    hit(c) = 0;
    if (r(3 * c) == 0.0) return;
    double open = gap(c) - reference(3 * c), after[3] = {0.0, 0.0, 0.0}, before[3] = {0.0, 0.0, 0.0};
    for (Index t = start(c); t < start(c + 1); ++t) {
      open += weight(3 * t) * u(eq(t));
      for (int k = 0; k < 3; ++k) {
        after[k] += weight(3 * t + k) * x(local(t));
        before[k] += weight(3 * t + k) * vh(eq(t));
      }
    }
    open += dt * after[0];
    if (-open > overlap(c)) overlap(c) = -open;
    const double f[3] = {force(3 * c), force(3 * c + 1), force(3 * c + 2)};
    hit(c) = -before[0] * r(3 * c) > 1e-3 * dtv * f[0];  // a part of the force stopped the sides' approach
    work(2 * c) = 0.5 * dt * f[0] * (before[0] + after[0]);
    work(2 * c + 1) = 0.5 * dt * (f[1] * (before[1] + after[1]) + f[2] * (before[2] + after[2]));
    impact(c) += work(2 * c);
    friction(c) += work(2 * c + 1);
  });
  applied_ = true;
}

void SolvedContacts::withdraw(const Vec& a) {
  if (!applied_) return;
  const auto touched = touched_;
  const auto da = da_, impact = impact_, friction = friction_, work = last_work_;
  Kokkos::parallel_for("contact_withdraw", Range(0, ne_), KOKKOS_LAMBDA(const Index i) { a(touched(i)) -= da(i); });
  Kokkos::parallel_for("contact_withdraw_contacts", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    impact(c) -= work(2 * c);
    friction(c) -= work(2 * c + 1);
  });
  applied_ = false;
  withdrawn_ = true;
}

void SolvedContacts::resume(const Vec& u, const Vec& vh, const Vec& a, double dt, double dtv) {
  if (withdrawn_) solve(u, vh, a, nullptr, dt, dtv);
  withdrawn_ = false;
}

void SolvedContacts::add_forces(const Vec& b) const {
  if (!any_active()) return;
  const auto touched = touched_, row = row_, contact = contact_;
  const auto h = h_, force = force_;
  Kokkos::parallel_for("contact_forces", Range(0, ne_), KOKKOS_LAMBDA(const Index i) {
    double s = 0.0;
    for (Index e = row(i); e < row(i + 1); ++e)
      for (int k = 0; k < 3; ++k) s += h(3 * e + k) * force(3 * contact(e) + k);
    b(touched(i)) += s;
  });
}

void SolvedContacts::relax(const Vec& u, const Vec& v) {
  if (!any_active()) return;
  const auto touched = touched_, start = start_, eq = eq_;
  const auto x = x_, x0 = x0_, gap = gap_, reference = reference_, place = place_, target = target_, weight = weight_, r = r_;
  Kokkos::parallel_for("contact_free", Range(0, ne_), KOKKOS_LAMBDA(const Index i) { x(i) = x0(i) = v(touched(i)); });
  Kokkos::parallel_for("contact_target", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    double w[3] = {0.0, 0.0, 0.0};
    if (r(3 * c) > 0.0)
      for (Index t = start(c); t < start(c + 1); ++t)
        for (int k = 0; k < 3; ++k) w[k] += weight(3 * t + k) * (u(eq(t)) - v(eq(t)));
    target(3 * c) = gap(c) + w[0] - reference(3 * c);
    for (int k = 0; k < 2; ++k) target(3 * c + 1 + k) = w[k + 1] - place(2 * c + k);
  });
  iterate(1.0);
  applied_ = false;  // the accelerations of an earlier explicit stage keep the forces they had
  Kokkos::parallel_for("contact_move", Range(0, ne_), KOKKOS_LAMBDA(const Index i) {
    v(touched(i)) = x(i);
    u(touched(i)) += x(i) - x0(i);
  });
}

void SolvedContacts::back() {
  if (n_ > 0) Kokkos::deep_copy(force_, kept_);
}

void SolvedContacts::commit(const Vec& u) {
  if (n_ == 0) return;
  const auto start = start_, eq = eq_;
  const auto place = place_, weight = weight_;
  Kokkos::parallel_for("contact_commit", Range(0, n_), KOKKOS_LAMBDA(const Index c) {
    double w[2] = {0.0, 0.0};
    for (Index t = start(c); t < start(c + 1); ++t)
      for (int k = 0; k < 2; ++k) w[k] += weight(3 * t + 1 + k) * u(eq(t));
    for (int k = 0; k < 2; ++k) place(2 * c + k) = w[k];
  });
  Kokkos::deep_copy(kept_, force_);
}

SolvedContacts::Summary SolvedContacts::summary() const {
  Summary s;
  if (n_ == 0) return s;
  const auto host = [](const auto& v) { return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v); };
  const auto f = host(force_), mu = host(mu_), overlap = host(overlap_), impact = host(impact_), friction = host(friction_);
  const auto count = host(count_);
  for (std::int32_t c = 0; c < n_; ++c) {
    const auto i = static_cast<std::size_t>(c);
    const double fc[3] = {f(3 * i), f(3 * i + 1), f(3 * i + 2)};
    if (fc[0] > 0.0) ++s.closed, s.sliding += ContactLaw::slides(mu(i), fc);
    s.overlap = std::max(s.overlap, overlap(i));
    s.impact += impact(i);
    s.friction += friction(i);
  }
  s.sweeps = count(0) > 0 ? static_cast<double>(count(1)) / static_cast<double>(count(0)) : 0.0;
  s.most_sweeps = count(2);
  s.unfinished = count(3);
  return s;
}

void SolvedContacts::clear_summary() {
  if (n_ == 0) return;
  Kokkos::deep_copy(overlap_, 0.0);
  Kokkos::deep_copy(impact_, 0.0);
  Kokkos::deep_copy(friction_, 0.0);
  Kokkos::deep_copy(count_, std::int64_t{0});
}

std::vector<double> SolvedContacts::forces() const {
  std::vector<double> out(3 * static_cast<std::size_t>(n_));
  if (n_ == 0) return out;
  const auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), force_);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = f(i);
  return out;
}

}  // namespace femorax::exec
