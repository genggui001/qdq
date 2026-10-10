#pragma once
#include <cuda_runtime_api.h>

struct QdqDkvResources {
    int registers, local_bytes, static_shared, max_dynamic_shared, active_blocks;
};
cudaError_t qdq_dkv_initialize();
cudaError_t qdq_dkv_resources(bool head_first, QdqDkvResources* out);
cudaError_t qdq_dkv_launch(
    const void* q, const void* k, const void* v, const void* dout,
    const float* qs, const float* ks, const float* vs,
    const float* metadata, const float* history, float* dk, float* dv,
    int qn, int kn, int hq, int hk, bool head_first, cudaStream_t stream);
