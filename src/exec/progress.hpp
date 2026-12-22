#pragma once
// Progress records for Femora (`femorax run --progress`; docs/design.md, "Progress for Femora"). One line on standard
// output per record, in the format Femora's OpenSees scripts print and femora.runtime turns into progress bars:
//
//   FEMORA_PROGRESS|START|<stage>|<total>|<unit>|<initial>|<process step>
//   FEMORA_PROGRESS|UPDATE|<stage>|<current>|<total>|<unit>
//   FEMORA_PROGRESS|END|<stage>|<current>|<total>|<unit>
//
// The unit: "s" (a dynamic stage: simulated time, from the stage's start to its end), "step" (a static stage solved by
// Newton: load steps) or "%" (a static stage solved by dynamic relaxation: how far its unbalanced force has fallen
// towards the tolerance, on a log scale, 0 to 100, over its load steps). The process step is the stage's group name in
// /process. An update leaves at most twice a second of wall time; a stage's END always leaves, with its last value.
// Only a Progress made with `enabled` prints (the first process's).
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>

namespace femorax::exec {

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
  void end(double current) {
    if (!enabled_ || !running_) return;
    record("END", current);
    running_ = false;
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
