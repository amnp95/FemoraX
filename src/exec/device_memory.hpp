#pragma once

#include <cstdint>
#include <string>

namespace femorax::exec {

// Free memory of the default execution space's memory, in bytes: the device's free memory
// for GPU backends (vendor runtime query in src/native/), MemAvailable on Linux, or free and file-backed
// pages on macOS. Returns -1 if unknown; callers then take the safe choice (no geometry
// cache, and the pre-run memory check reports the estimate without stopping).
std::int64_t device_free_memory_bytes();

// Throws (io::ModelError) when the device has refused a kernel or a copy since the last call: `doing` names what the run
// was doing. Costs nothing on the device; never throws on a host.
void require_device_ok(const std::string& doing);

}  // namespace femorax::exec
