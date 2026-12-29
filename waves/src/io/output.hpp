// The result file: an H5DRM file for a block, the same layout without the block's data for plain stations (docs/files.md).
#pragma once
#include <memory>

#include "engine/engine.hpp"

namespace fwaves {

// Opens the file and returns the sink that fills it; the file is complete when the sink is gone.
Sink open_output(const Job& job, const Plan& plan, const std::string& path);

}  // namespace fwaves
