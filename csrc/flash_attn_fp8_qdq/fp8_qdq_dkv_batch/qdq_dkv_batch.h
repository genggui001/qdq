#pragma once
#include <cuda_runtime_api.h>
struct QdqDkvBatchResources {int registers,local_bytes,static_shared,max_dynamic_shared,active_blocks;};
cudaError_t qdq_dkv_batch_initialize();
cudaError_t qdq_dkv_batch_resources(bool head_first,QdqDkvBatchResources* out);
cudaError_t qdq_dkv_batch_launch(const void* q,const void* k,const void* v,const void* dout,
 const float* qs,const float* ks,const float* vs,const float* metadata,const float* history,
 float* dk,float* dv,const int* cq,const int* ck,int tq,int tk,int maxq,int maxk,int batch,int hq,int hk,float scale,bool head_first,cudaStream_t stream);
