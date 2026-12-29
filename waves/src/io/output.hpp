// The result file: an H5DRM file for a block, the same layout without the block's data for plain stations (docs/files.md).
#pragma once
#include <memory>

#include "engine/engine.hpp"

namespace fwaves {

// Writes the file with everything but the motions, whose places are kept free.
void create_output(const Job& job, const Plan& plan, const std::string& path);

// The sink that fills the motions of a file made by `create_output`. It writes them straight to their places in the file,
// with several threads; several programs can fill different points of one file at the same time.
Sink open_output(const Job& job, const std::string& path);

}  // namespace fwaves
