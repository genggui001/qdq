#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>

namespace qdq {
inline const cudaDeviceProp* checked_device_properties(int device) {
    const auto* props = at::cuda::getDeviceProperties(device);
    TORCH_CHECK((props->major == 8 || props->major == 9) && props->minor == 0,
                "QDQ CUDA kernels require SM80 or SM90, got SM", props->major, props->minor);
    return props;
}
}  // namespace qdq
