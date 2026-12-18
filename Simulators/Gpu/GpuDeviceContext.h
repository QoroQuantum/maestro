/** Compatibility name: device ownership now lives in the GPU plugin. */
#pragma once

#ifdef __linux__
#include "GpuLibrary.h"
#include <memory>

namespace Simulators
{
using GpuDeviceContext = std::shared_ptr<GpuLibrary>;

using GpuApi = GpuLibrary::Extensions;

// Bind an optional entry point to its owning native object. Check availability
// separately when an older plugin has an alternative implementation.
class GpuExtensionView
{
  public:
    GpuExtensionView(const GpuDeviceContext &lib, void *obj) : api(lib->Optional()), obj(obj)
    {
    }

    template <class Fn> bool Has(Fn GpuApi::*entry) const
    {
        return api.*entry != nullptr;
    }

    template <class Fn, class... Args> auto Call(Fn GpuApi::*entry, Args... args) const
    {
        if (!obj || !Has(entry))
            throw std::runtime_error("GPU operation unavailable. Check initialization and the GPU plugin version.");
        return (api.*entry)(obj, args...);
    }

  private:
    const GpuApi &api;
    void *obj;
};
} // namespace Simulators
#endif
