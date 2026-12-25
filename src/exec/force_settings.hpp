#pragma once

// Force-kernel settings. Users never choose them: choose_force_settings() picks them at
// startup, and every choice it can make gives the same bits (gather scatter, any layout,
// any geometry mode, any elements per team: tested in test_internal_force.cpp), so the
// choice never changes answers.
//
// Order of precedence:
//   1. FEMORAX_FORCE_SETTINGS (developer only, not in user docs or Femora): a settings
//      string such as "flat_atomic_cached" or "team_colored_ept4"; atomic and colored are
//      reachable only this way.
//   2. On GPUs the default: each batch's kernel by a fixed rule (default_force_settings).
//   3. On CPUs a saved auto-tune result for this machine and model type (tune cache file).
//   4. Auto-tune now (times every gather variant on the actual model), then save it.
// The tune cache is $FEMORAX_TUNE_CACHE, else $XDG_CACHE_HOME/femorax/autotune.txt, else
// ~/.cache/femorax/autotune.txt.

#include <string>
#include <utility>
#include <vector>

#include "compile/batches.hpp"
#include "exec/internal_force.hpp"

namespace femorax::exec {

// Measured defaults (benchmarks/bench_explicit.cpp): each batch the layout and geometry source
// that are fastest for its element, material and size on this backend. What a GPU runs, and
// what everything runs when auto-tuning is off (tests). Gather everywhere: the same model
// always gives identical results.
ForceSettings default_force_settings();

// The variants the auto-tune chooses among, all bit-identical: on host backends, with the
// gather scatter, every layout, elements per team that fits and geometry mode (cached if the
// force object has a cache), and with a split material each of these also with the compacted
// corrector path; on GPU backends the default alone (layouts_share_arithmetic).
std::vector<ForceSettings> tunable_variants(const InternalForce& force);

// Whether the flat and team layouts compile to the same arithmetic (host backends: yes;
// GPU backends: no, the device compiler fuses multiply-adds differently in each).
bool layouts_share_arithmetic();

// Every variant, including atomic and colored (colored only with a coloring): for tests,
// benchmarks and the developer override.
std::vector<ForceSettings> all_variants(const InternalForce& force);

struct TuneResult {
  ForceSettings best;
  std::vector<std::pair<ForceSettings, double>> seconds;  // minimum per variant
};

// Time each variant (one warm-up, then reps timed runs, minimum kept) on the actual model.
TuneResult autotune(InternalForce& force, const std::vector<ForceSettings>& variants, int reps = 3);

// What the model looks like to the tuner: element-material pairs, damping kind, size class
// (powers of two of the element count).
std::string tune_key(const compile::Compiled& c);
// This machine and build: host, backend, concurrency, SIMD width, FemoraX version.
std::string machine_key();

struct Choice {
  ForceSettings settings;
  std::string source;  // "override", "default", "saved", "tuned"
};

// The precedence above. Saves a new auto-tune result to the tune cache.
Choice choose_force_settings(InternalForce& force, const compile::Compiled& c);

}  // namespace femorax::exec
