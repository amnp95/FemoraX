#pragma once

// Second-order tensors in vector form and OpenSees' Vector arithmetic, for the multi-yield
// soil materials.
//
// Port of OpenSees SRC/material/nD/soil/T2Vector.cpp and the parts of
// SRC/matrix/Vector.cpp those materials use, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea. Each function performs the same operations in
// the same order as the original, so the materials built on them reproduce OpenSees bit for
// bit on host compilers that do not contract multiply-adds.
//
// A T2 keeps what an OpenSees T2Vector keeps: the 6-component vector (11 22 33 12 23 31,
// tensor shear), its deviator and its volume (mean). The two setData forms derive them in
// different orders, so they are kept rather than recomputed; only the deviator's shear components, always equal to the
// vector's, are left out of the state (load, store: 10 values).

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#include "physics/common/divisor.hpp"
#include "physics/common/strided.hpp"
#include "physics/macros.hpp"

namespace femorax::soil {

inline constexpr double LOW_LIMIT = 20. * DBL_EPSILON;         // T2Vector.h
inline constexpr double UP_LIMIT = 1.0e+30;                    // T2Vector.h
inline constexpr double LOCK_VALUE = 1.0e+30;                  // MultiYieldSurface.h
inline constexpr double VECTOR_VERY_LARGE_VALUE = 1.0e200;     // Vector.h
inline constexpr double pi = 3.14159265358979;                 // PressureDependMultiYield.cpp

// --- Vector (size 6) ----------------------------------------------------------------------
FEMORAX_HD inline void vcopy(double* a, const double* b) {
  for (int i = 0; i < 6; i++) a[i] = b[i];
}
FEMORAX_HD inline void vzero(double* a) {
  for (int i = 0; i < 6; i++) a[i] = 0.0;
}

// Vector::addVector(thisFact, other, otherFact), with its special cases.
FEMORAX_HD inline void add_vector(double* a, double thisFact, const double* other, double otherFact) {
  if (otherFact == 0.0) {
    if (thisFact == 1.0) return;
    if (thisFact == 0.0) {
      vzero(a);
      return;
    }
    for (int i = 0; i < 6; i++) a[i] *= thisFact;
    return;
  }
  if (thisFact == 1.0) {
    if (otherFact == 1.0) {
      for (int i = 0; i < 6; i++) a[i] += other[i];
    } else if (otherFact == -1.0) {
      for (int i = 0; i < 6; i++) a[i] -= other[i];
    } else {
      for (int i = 0; i < 6; i++) a[i] += other[i] * otherFact;
    }
  } else if (thisFact == 0.0) {
    if (otherFact == 1.0) {
      for (int i = 0; i < 6; i++) a[i] = other[i];
    } else if (otherFact == -1.0) {
      for (int i = 0; i < 6; i++) a[i] = -(other[i]);
    } else {
      for (int i = 0; i < 6; i++) a[i] = other[i] * otherFact;
    }
  } else {
    if (otherFact == 1.0) {
      for (int i = 0; i < 6; i++) a[i] = a[i] * thisFact + other[i];
    } else if (otherFact == -1.0) {
      for (int i = 0; i < 6; i++) a[i] = a[i] * thisFact - other[i];
    } else {
      for (int i = 0; i < 6; i++) a[i] = a[i] * thisFact + other[i] * otherFact;
    }
  }
}

FEMORAX_HD inline void vsub_eq(double* a, const double* b) {  // operator-=
  for (int i = 0; i < 6; i++) a[i] -= b[i];
}
FEMORAX_HD inline void vadd_eq(double* a, const double* b) {  // operator+=
  for (int i = 0; i < 6; i++) a[i] += b[i];
}
FEMORAX_HD inline void vmul_eq(double* a, double f) {  // operator*=
  for (int i = 0; i < 6; i++) a[i] *= f;
}
FEMORAX_HD inline void vdiv_eq(double* a, double f) {  // operator/= (a zero divisor gives 1e200)
  if (f == 0.0) {
    for (int i = 0; i < 6; i++) a[i] = VECTOR_VERY_LARGE_VALUE;
  } else {
    const Divisor by(f);
    for (int i = 0; i < 6; i++) a[i] = by.divide(a[i]);
  }
}

// T2Vector.cpp operator&&: the double-dot product of two tensors in vector form.
FEMORAX_HD inline double ddot(const double* a, const double* b) {
  double result = 0.;
  for (int i = 0; i < 3; i++) result += a[i] * b[i] + 2 * a[i + 3] * b[i + 3];
  return result;
}

// --- T2Vector -------------------------------------------------------------------------------
struct T2 {
  double t2[6];
  double dev[6];
  double vol;

  // setData(const Vector& init, int isEngrgStrain = 0)
  FEMORAX_HD void set(const double* init, int isEngrgStrain = 0) {
    vcopy(t2, init);
    vol = Divisor(3.0).divide(t2[0] + t2[1] + t2[2]);
    for (int i = 0; i < 3; i++) {
      dev[i] = t2[i] - vol;
      dev[i + 3] = t2[i + 3];
      if (isEngrgStrain == 1) {
        dev[i + 3] /= 2.;
        t2[i + 3] /= 2.;
      }
    }
  }
  // setData(const Vector& deviat, double volume)
  FEMORAX_HD void set_dev(const double* deviat, double volume) {
    vol = volume;
    const double devolum = Divisor(3.).divide(deviat[0] + deviat[1] + deviat[2]);
    for (int i = 0; i < 3; i++) {
      dev[i] = deviat[i] - devolum;
      dev[i + 3] = deviat[i + 3];
      t2[i] = dev[i] + vol;
      t2[i + 3] = dev[i + 3];
    }
  }
  FEMORAX_HD void zero() {
    vzero(t2);
    vzero(dev);
    vol = 0.0;
  }
  // t2Vector(1), deviator(1): engineering shear.
  FEMORAX_HD void t2_engr(double* out) const {
    vcopy(out, t2);
    for (int i = 0; i < 3; i++) out[i + 3] *= 2.;
  }
  FEMORAX_HD double volume() const { return vol; }
  FEMORAX_HD double t2_length() const { return std::sqrt(ddot(t2, t2)); }
  FEMORAX_HD double deviator_length() const { return std::sqrt(ddot(dev, dev)); }
  FEMORAX_HD double octahedral_shear(int isEngrgStrain = 0) const {
    if (isEngrgStrain) return 2. * std::sqrt(1. / 3.) * deviator_length();
    return std::sqrt(1. / 3.) * deviator_length();
  }
  // deviatorRatio (OpenSees exits when |volume| + |residualPress| <= LOW_LIMIT; here the
  // division proceeds and gives inf or nan).
  FEMORAX_HD double deviator_ratio(double residualPress = 0.) const {
    return std::sqrt(3. / 2. * ddot(dev, dev)) / (std::fabs(vol) + std::fabs(residualPress));
  }
  FEMORAX_HD void unit_t2(double* out) const {
    vcopy(out, t2);
    const double length = t2_length();
    if (length <= LOW_LIMIT) vdiv_eq(out, LOW_LIMIT);
    else vdiv_eq(out, length);
  }
  FEMORAX_HD bool is_zero() const {
    for (int i = 0; i < 6; i++)
      if (t2[i] != 0.0) return false;
    return true;
  }

  // Its six tensor values t2 alone, for one made by set(t2), which gives the same mean and deviator back.
  FEMORAX_HD void load_t2(Strided<const double> s, int k) {
    double v[6];
    for (int i = 0; i < 6; i++) v[i] = s[k + i];
    set(v);
  }
  FEMORAX_HD void store_t2(Strided<double> s, int k) const {
    for (int i = 0; i < 6; i++) s[k + i] = t2[i];
  }

  // 10 values in a strided state array at offset k: t2, dev[0..2] and vol at VOL. The deviator's shear components are
  // t2's (set, set_dev and zero give both the same value), so they are not stored.
  static constexpr int SIZE = 10;
  static constexpr int VOL = 9;
  FEMORAX_HD void load(Strided<const double> s, int k) {
    for (int i = 0; i < 6; i++) t2[i] = s[k + i];
    for (int i = 0; i < 3; i++) {
      dev[i] = s[k + 6 + i];
      dev[i + 3] = t2[i + 3];
    }
    vol = s[k + VOL];
  }
  FEMORAX_HD void load(Strided<double> s, int k) { load(Strided<const double>{s.base, s.stride}, k); }
  FEMORAX_HD void store(Strided<double> s, int k) const {
    for (int i = 0; i < 6; i++) s[k + i] = t2[i];
    for (int i = 0; i < 3; i++) s[k + 6 + i] = dev[i];
    s[k + VOL] = vol;
  }
};

// MultiYieldSurface.cpp secondOrderEqn. OpenSees exits on A == 0, complex or negative
// roots; here `ok` is set false and the result is NaN, so the step fails instead.
FEMORAX_HD inline double second_order_eqn(double A, double B, double C, int i, bool& ok) {
  (void)i;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (A == 0) {
    ok = false;
    return nan;
  }
  if (C == 0) return 0;
  if (B == 0) {
    if (C / A > 0) {
      ok = false;
      return nan;
    }
    return std::sqrt(-C / A);
  }
  double determ, val1, val2, val;
  determ = B * B - 4. * A * C;
  if (determ < 0) {
    ok = false;
    return nan;
  }
  if (B > 0) val1 = (-B - std::sqrt(determ)) / (2. * A);
  else val1 = (-B + std::sqrt(determ)) / (2. * A);
  val2 = C / (A * val1);
  if (val1 < 0 && val2 < 0) {
    if (std::fabs(val1) < LOW_LIMIT) val1 = 0.;
    else if (std::fabs(val2) < LOW_LIMIT) val2 = 0.;
  }
  if (val1 < 0 && val2 < 0) {
    ok = false;
    return nan;
  }
  if (val1 < 0) return val2;
  else if (val2 < 0) return val1;
  else {
    val = val1;
    if (val > val2) val = val2;
    return val;
  }
}

// T[k .. k + N) = C[k .. k + N), every value read before the first is written: the compiler cannot know that the two
// buffers are apart, and on a GPU a copy value by value waits for each load before it starts the next.
template <int N>
FEMORAX_HD inline void copy_values(Strided<const double> C, Strided<double> T, int k) {
  double v[N];
  for (int c = 0; c < N; ++c) v[c] = C[k + c];
  for (int c = 0; c < N; ++c) T[k + c] = v[c];
}

// The yield surfaces of a multi-yield point live in both state buffers, and an update moves few of them (the active
// one; the inner ones at a load reversal). Each buffer carries a generation (STATE::GEN) and the set of surfaces in
// which it differs from the generation before (STATE::MOVED). The surfaces a trial buffer must copy to hold the
// committed ones follow from the two generations: none when they are equal; the committed buffer's set when the trial
// is the buffer it was updated from (commit swaps the two); the trial's own set after an update from this committed
// buffer that was not committed; otherwise all of them. An update sets the trial's pair to (committed + 1, the
// surfaces it moved), or to the committed's when it moved none. A set is kept exactly in a double, whose integers have
// 52 bits to spare: the lowest EXTRA bits for other values that move rarely (a material's history tensors), then a bit
// for each surface while they fit, for GROUP consecutive ones beyond (a surface copied with its group although it did
// not move gets the value it has).
template <int NS, int EXTRA = 0>
struct MovedSurfaces {
  static constexpr int BITS = 52 - EXTRA;
  static constexpr int GROUP = (NS + BITS - 1) / BITS;
  FEMORAX_HD static std::uint64_t extra(int k) { return std::uint64_t{1} << k; }  // value k (0..EXTRA-1)
  FEMORAX_HD static std::uint64_t one(int i) {                                    // surface i (1..NS)
    return std::uint64_t{1} << (EXTRA + (i - 1) / GROUP);
  }
  FEMORAX_HD static std::uint64_t first(int n) {  // surfaces 1..n
    return ((std::uint64_t{1} << ((n + GROUP - 1) / GROUP)) - 1) << EXTRA;
  }
  FEMORAX_HD static std::uint64_t all() { return first(NS) | ((std::uint64_t{1} << EXTRA) - 1); }
  FEMORAX_HD static bool has(std::uint64_t set, int i) { return (set & one(i)) != 0; }
  FEMORAX_HD static bool has_extra(std::uint64_t set, int k) { return (set & extra(k)) != 0; }
  FEMORAX_HD static std::uint64_t to_copy(double gen_c, double gen_t, Strided<const double> C, Strided<double> T,
                                          int moved) {
    if (gen_t == gen_c) return 0;
    if (gen_t == gen_c - 1.0) return static_cast<std::uint64_t>(C[moved]);
    if (gen_t == gen_c + 1.0) return static_cast<std::uint64_t>(T[moved]);
    return all();
  }
};

}  // namespace femorax::soil
