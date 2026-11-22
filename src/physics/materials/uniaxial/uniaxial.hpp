#pragma once

// The uniaxial materials of a fiber, chosen per fiber at run time (docs/design.md, "Fiber
// sections"): one section kernel serves every mix of materials, instead of one kernel
// instantiation per combination. A fiber's material is a type and up to kUniaxialMaxParam parameters;
// every fiber has kUniaxialState doubles of state per buffer (the largest of the registered
// materials; a material uses the first NSTATE of them).
//
// Adding a material: its header (the UniaxialMaterial concept of contracts.hpp), one enumerator,
// one case in uniaxial_update, uniaxial_initial_tangent and uniaxial_committed_tangent, and its strain-path reference test.

#include "physics/contracts.hpp"
#include "physics/macros.hpp"
#include "physics/materials/uniaxial/concrete01.hpp"
#include "physics/materials/uniaxial/concrete02.hpp"
#include "physics/materials/uniaxial/elastic_pp.hpp"
#include "physics/materials/uniaxial/elastic_uniaxial.hpp"
#include "physics/materials/uniaxial/ent.hpp"
#include "physics/materials/uniaxial/hardening.hpp"
#include "physics/materials/uniaxial/steel01.hpp"
#include "physics/materials/uniaxial/steel02.hpp"

namespace femorax {

enum class UniaxialType : int {
  Elastic = 0,
  Steel01 = 1,
  Concrete02 = 2,
  Steel02 = 3,
  Concrete01 = 4,
  ElasticPP = 5,
  ENT = 6,
  Hardening = 7
};
inline constexpr int kUniaxialTypes = 8;

inline constexpr int kUniaxialMaxParam = 10;
inline constexpr int kUniaxialState = 10;

static_assert(ElasticUniaxial::NPARAM <= kUniaxialMaxParam && ElasticUniaxial::NSTATE <= kUniaxialState);
static_assert(Steel01::NPARAM <= kUniaxialMaxParam && Steel01::NSTATE <= kUniaxialState);
static_assert(Concrete02::NPARAM <= kUniaxialMaxParam && Concrete02::NSTATE <= kUniaxialState);
static_assert(Steel02::NPARAM <= kUniaxialMaxParam && Steel02::NSTATE <= kUniaxialState);
static_assert(Concrete01::NPARAM <= kUniaxialMaxParam && Concrete01::NSTATE <= kUniaxialState);
static_assert(ElasticPP::NPARAM <= kUniaxialMaxParam && ElasticPP::NSTATE <= kUniaxialState);
static_assert(ENT::NPARAM <= kUniaxialMaxParam && ENT::NSTATE <= kUniaxialState);
static_assert(Hardening::NPARAM <= kUniaxialMaxParam && Hardening::NSTATE <= kUniaxialState);

struct UniaxialParams {
  int type = 0;  // UniaxialType
  double v[kUniaxialMaxParam] = {};
};

template <UniaxialMaterial M>
FEMORAX_HD UniaxialParams uniaxial_params(UniaxialType type, const typename M::Params& p) {
  UniaxialParams u;
  u.type = static_cast<int>(type);
  M::pack(p, u.v);
  return u;
}

FEMORAX_HD inline void uniaxial_update(const UniaxialParams& u, Strided<const double> committed,
                                       Strided<double> trial, double strain, double& stress, double& tangent) {
  switch (static_cast<UniaxialType>(u.type)) {
    case UniaxialType::Steel01:
      Steel01::update(Steel01::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::Concrete02:
      Concrete02::update(Concrete02::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::Steel02:
      Steel02::update(Steel02::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::Concrete01:
      Concrete01::update(Concrete01::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::ElasticPP:
      ElasticPP::update(ElasticPP::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::ENT:
      ENT::update(ENT::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::Hardening:
      Hardening::update(Hardening::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
    case UniaxialType::Elastic:
    default:
      ElasticUniaxial::update(ElasticUniaxial::unpack(u.v), committed, trial, strain, stress, tangent);
      break;
  }
}

FEMORAX_HD inline double uniaxial_initial_tangent(const UniaxialParams& u) {
  switch (static_cast<UniaxialType>(u.type)) {
    case UniaxialType::Steel01:
      return Steel01::initial_tangent(Steel01::unpack(u.v));
    case UniaxialType::Concrete02:
      return Concrete02::initial_tangent(Concrete02::unpack(u.v));
    case UniaxialType::Steel02:
      return Steel02::initial_tangent(Steel02::unpack(u.v));
    case UniaxialType::Concrete01:
      return Concrete01::initial_tangent(Concrete01::unpack(u.v));
    case UniaxialType::ElasticPP:
      return ElasticPP::initial_tangent(ElasticPP::unpack(u.v));
    case UniaxialType::ENT:
      return ENT::initial_tangent(ENT::unpack(u.v));
    case UniaxialType::Hardening:
      return Hardening::initial_tangent(Hardening::unpack(u.v));
    case UniaxialType::Elastic:
    default:
      return ElasticUniaxial::initial_tangent(ElasticUniaxial::unpack(u.v));
  }
}

// The tangent at the committed state (getTangent after a commit).
FEMORAX_HD inline double uniaxial_committed_tangent(const UniaxialParams& u, Strided<const double> committed) {
  switch (static_cast<UniaxialType>(u.type)) {
    case UniaxialType::Steel01:
      return Steel01::committed_tangent(Steel01::unpack(u.v), committed);
    case UniaxialType::Concrete02:
      return Concrete02::committed_tangent(Concrete02::unpack(u.v), committed);
    case UniaxialType::Steel02:
      return Steel02::committed_tangent(Steel02::unpack(u.v), committed);
    case UniaxialType::Concrete01:
      return Concrete01::committed_tangent(Concrete01::unpack(u.v), committed);
    case UniaxialType::ElasticPP:
      return ElasticPP::committed_tangent(ElasticPP::unpack(u.v), committed);
    case UniaxialType::ENT:
      return ENT::committed_tangent(ENT::unpack(u.v), committed);
    case UniaxialType::Hardening:
      return Hardening::committed_tangent(Hardening::unpack(u.v), committed);
    case UniaxialType::Elastic:
    default:
      return ElasticUniaxial::committed_tangent(ElasticUniaxial::unpack(u.v), committed);
  }
}

}  // namespace femorax
