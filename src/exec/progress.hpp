#pragma once
// Progress records for Femora (`femorax run --progress`; docs/design.md, "Progress for Femora"). One line on standard
// output per record, in the format Femora's OpenSees scripts print and femora.runtime turns into progress bars:
//
//   FEMORA_PROGRESS|MODEL|<key>=<value>|...
//   FEMORA_PROGRESS|START|<stage>|<total>|<unit>|<initial>|<process step>
//   FEMORA_PROGRESS|UPDATE|<stage>|<current>|<total>|<unit>
//   FEMORA_PROGRESS|END|<stage>|<current>|<total>|<unit>|<key>=<value>|...
//   FEMORA_PROGRESS|DONE|<key>=<value>|...
//   FEMORA_PROGRESS|LOG|<line>
//
// MODEL gives the model's size, memory and device once, before the stages; END the stage's numbers (its method, steps,
// step size, ...), from which Femora writes the stage's summary; DONE the run's totals. LOG carries one of FemoraX's
// own lines that these records stand for on Femora's screen (the model's line, a stage's summary, the run's totals):
// Femora writes it to run.log only, so run.log reads as a run without records. The fields:
//
//   MODEL  elements, equations, memory (bytes the run needs on its device), free (bytes free there at the start, 0 when
//          unknown), device (Kokkos' execution space: OpenMP, Threads, Serial, Cuda, HIP, SYCL), threads
//   END    method: explicit, implicit or relaxation; seconds (wall time), steps, and
//          explicit:   scheme, dt (the last step), stable (the stable step at the start), smallest (the smallest
//                      stable step seen), shortened (how often the step was shortened), min_dt
//          implicit:   scheme (the integrator), algorithm, newton and krylov (iterations per step and per Newton
//                      iteration), solver, retries, substepped
//          relaxation: pseudo_steps, pieces, ratio (the unbalanced force ratio at the end), tolerance
//   DONE   seconds, records
//
// The unit: "s" (a dynamic stage: simulated time, from the stage's start to its end), "step" (a static stage solved by
// Newton: load steps) or "%" (a static stage solved by dynamic relaxation: how far its unbalanced force has fallen
// towards the tolerance, on a log scale, 0 to 100, over its load steps). The process step is the stage's group name in
// /process. An update leaves at most twice a second of wall time; a stage's END always leaves, with its last value.
// Only a Progress made with `enabled` prints (the first process's).
#include <chrono>
#include <cstdarg>
#include <concepts>
#include <cstdio>
#include <string>
#include <string_view>

#if defined(__GNUC__)
#define FEMORAX_PRINTF_LIKE(fmt_index, first_arg) __attribute__((format(printf, fmt_index, first_arg)))
#else
#define FEMORAX_PRINTF_LIKE(fmt_index, first_arg)
#endif

namespace femorax::exec {

// `key=value` fields of a record, '|' between them: field("steps", 1894).field("dt", 1.05e-4).str().
class Fields {
 public:
  Fields& field(const char* key, const std::string& value) {
    if (!text_.empty()) text_ += '|';
    text_ += key;
    text_ += '=';
    for (char ch : value) text_ += (ch == '|' || ch == '\n' || ch == '\r') ? ' ' : ch;
    return *this;
  }
  Fields& field(const char* key, const char* value) { return field(key, std::string(value)); }
  Fields& field(const char* key, double value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.10g", value);
    return field(key, std::string(buf));
  }
  template <std::integral T>
  Fields& field(const char* key, T value) {
    return field(key, std::to_string(static_cast<long long>(value)));
  }
  const std::string& str() const { return text_; }

 private:
  std::string text_;
};

class Progress {
 public:
  explicit Progress(bool enabled = false) : enabled_(enabled) {}

  bool enabled() const { return enabled_; }
  // The process step the next stages belong to (its group name in /process).
  void set_step(const std::string& step) { step_ = step; }

  void start(const std::string& stage, double total, const char* unit, double initial) {
    if (!enabled_) return;
    stage_ = clean(stage);
    unit_ = unit;
    total_ = total;
    running_ = true;
    std::printf("FEMORA_PROGRESS|START|%s|%s|%s|%s|%s\n", stage_.c_str(), value(total).c_str(), unit_, value(initial).c_str(),
                step_.c_str());
    last_ = Clock::now();
  }
  // The stage's current value: printed when half a second has passed since the last record.
  void update(double current) {
    if (!enabled_ || !running_) return;
    const auto now = Clock::now();
    if (now - last_ < kInterval) return;
    record("UPDATE", current);
    last_ = now;
  }
  // The stage's last value and its numbers, as `key=value` fields separated by '|'.
  void end(double current, const std::string& fields = "") {
    if (!enabled_ || !running_) return;
    std::printf("FEMORA_PROGRESS|END|%s|%s|%s|%s%s%s\n", stage_.c_str(), value(current).c_str(), value(total_).c_str(),
                unit_, fields.empty() ? "" : "|", fields.c_str());
    running_ = false;
  }
  // A MODEL or DONE record: `key=value` fields separated by '|'.
  void fields(const char* event, const std::string& fields) const {
    if (enabled_) std::printf("FEMORA_PROGRESS|%s|%s\n", event, fields.c_str());
  }
  // One of FemoraX's own lines, as printf: a LOG record with progress records, the line itself without.
  void line(const char* format, ...) const FEMORAX_PRINTF_LIKE(2, 3) {
    if (enabled_) std::fputs("FEMORA_PROGRESS|LOG|", stdout);
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
  }

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kInterval{500};

  // A stage name in one field: no separator, no line break.
  static std::string clean(std::string s) {
    for (auto& ch : s)
      if (ch == '|' || ch == '\n' || ch == '\r') ch = ' ';
    return s;
  }
  // Times with the digits a bar shows; steps and percentages as integers (femora.runtime reads them as int).
  std::string value(double x) const {
    char buf[32];
    if (std::string_view(unit_) == "s") std::snprintf(buf, sizeof(buf), "%.10g", x);
    else std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(x));
    return buf;
  }
  void record(const char* event, double current) const {
    std::printf("FEMORA_PROGRESS|%s|%s|%s|%s|%s\n", event, stage_.c_str(), value(current).c_str(),
                value(total_).c_str(), unit_);
  }

  bool enabled_ = false, running_ = false;
  std::string step_, stage_;
  const char* unit_ = "s";
  double total_ = 0.0;
  Clock::time_point last_{};
};

}  // namespace femorax::exec
