// Backend registry. Deliberately tiny: adding a backend means adding one enum
// value, one case here, and one translation unit that provides the factory.

#include "umembench/backend.h"

namespace umb {

std::unique_ptr<IBackend> make_cpu_backend();
std::unique_ptr<IBackend> make_vulkan_backend(const Config& cfg);

std::unique_ptr<IBackend> make_backend(Backend kind, const Config& cfg) {
  switch (kind) {
    case Backend::Vulkan:
      return make_vulkan_backend(cfg);
    case Backend::Cpu:
    case Backend::Auto:
      // Auto is resolved by the runner (to Cpu) before it asks for a backend;
      // reaching here with Auto means "the caller wants the reference backend".
      return make_cpu_backend();
  }
  return make_cpu_backend();
}

}  // namespace umb
