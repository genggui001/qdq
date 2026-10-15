# Attention build dependencies

The headers here are the complete subset shipped by the qualified standalone
A100 FP8 QDQ release 1.0.0 (release commit
`a1fdf8134690f10e69248f2c2e8cfae13d1d98e3`).

- `cutlass/include`: CUTLASS commit `dc4817921edda44a549197ff3a9dcf5df0636e7b`.
- `flash_attn/src`: required FlashAttention headers from baseline
  `4b7b06e0be16fc336511b8037bd6f7ae39e18c75`.
- Native operator sources live in `csrc/flash_attn_fp8_qdq/`.

Original licenses are retained in each header tree and copied to
`src/qdq/flash_attn/licenses/` for binary distributions. The source build uses the target environment's CUDA Toolkit (nvcc/PTXAS); no pinned runtime assembler is required.
The NVIDIA license from earlier releases is retained in the package. Per-file source hashes
and upstream revisions are in `src/qdq/flash_attn/release_manifest.json`.
