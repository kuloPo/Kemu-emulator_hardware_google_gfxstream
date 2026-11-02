#pragma once

#include <cstdint>

namespace gfxstream {
// Increment when the renderer interface layout or event semantics change.
inline constexpr uint32_t kRendererInterfaceVersion = 1;
using GetRendererInterfaceVersion = uint32_t (*)();
}  // namespace gfxstream
