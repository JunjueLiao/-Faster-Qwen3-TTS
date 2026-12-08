# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA A100-SXM4-40GB), SMs: 108, peak bandwidth used for ratios: 2.04 TB/s
- window 7197.216 ms, 128136 kernels (18 per ms), 155 kernel classes, 1 streams
- GPU busy (union of kernels): 1780.514 ms = 24.7% of the window; sum of kernel durations 1780.514 ms
- kernel time in `short` classes: 322.780 ms (18.1%), 56084 launches
- kernel time in `under-filled` classes: 66.547 ms (3.7%), 20208 launches
- kernel time in `tail` classes: 91.078 ms (5.1%), 6570 launches
- kernel time in `skewed` classes: 212.724 ms (11.9%), 13068 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 10428 | 129.127 | 7.3 | 4.7 | 28.2 | 832 | 0.85 | 7.70 | 32 | 0.0 |  |  | short skewed |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 9648 | 93.183 | 5.2 | 6.5 | 19.6 | 1248 | 1.00 | 11.56 | 16 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nt` | 1414 | 78.886 | 4.4 | 56.0 | 66.4 | 768 | 1.00 | 7.11 | 222 | 80.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn` | 900 | 62.491 | 3.5 | 68.5 | 90.0 | 96 | 0.87 | 0.89 | 218 | 72.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 778 | 62.142 | 3.5 | 70.0 | 121.2 | 96 | 0.83 | 0.89 | 222 | 72.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 5344 | 56.873 | 3.2 | 6.4 | 25.7 | 2608 | 1.00 | 24.15 | 16 | 0.0 |  |  |  |
| `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 3216 | 52.978 | 3.0 | 14.7 | 21.2 | 90 | 0.65 | 0.83 | 47 | 2.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 736 | 52.652 | 3.0 | 71.9 | 73.6 | 320 | 1.00 | 2.96 | 24 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nt` | 2059 | 48.877 | 2.7 | 20.1 | 35.6 | 64 | 0.78 | 0.59 | 218 | 72.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 48.683 | 2.7 | 131.9 | 138.4 | 320 | 1.00 | 2.96 | 34 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::di...` | 7460 | 48.246 | 2.7 | 5.3 | 7.1 | 416 | 0.71 | 3.85 | 16 | 0.0 |  |  |  |
| `void flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<128, 64, 128...` | 528 | 44.820 | 2.5 | 32.5 | 352.4 | 64 | 0.61 | 0.59 | 255 | 144.0 |  |  | skewed |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` | 628 | 41.709 | 2.3 | 56.9 | 93.8 | 96 | 0.89 | 0.89 | 238 | 144.0 |  |  |  |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIt...` | 4320 | 40.783 | 2.3 | 6.2 | 20.9 | 1376 | 1.00 | 12.74 | 32 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_nn` | 903 | 40.212 | 2.3 | 41.8 | 62.3 | 96 | 0.76 | 0.89 | 238 | 96.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 37.287 | 2.1 | 101.8 | 103.2 | 320 | 1.00 | 2.96 | 32 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 36.873 | 2.1 | 100.7 | 102.2 | 320 | 1.00 | 2.96 | 32 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, flo...` | 5376 | 35.493 | 2.0 | 3.6 | 7.8 | 430 | 0.62 | 3.98 | 32 | 0.0 |  |  | short |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c1...` | 2704 | 30.570 | 1.7 | 7.5 | 15.3 | 1716 | 1.00 | 15.89 | 32 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn` | 769 | 30.508 | 1.7 | 37.9 | 56.2 | 64 | 0.74 | 0.59 | 246 | 96.0 |  |  |  |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymous namespace)...` | 2112 | 29.587 | 1.7 | 9.2 | 33.2 | 432 | 1.00 | 4.00 | 23 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nt` | 284 | 28.404 | 1.6 | 103.2 | 126.4 | 96 | 0.85 | 0.89 | 222 | 144.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 27.896 | 1.6 | 73.1 | 91.6 | 320 | 1.00 | 2.96 | 35 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 26.669 | 1.5 | 72.6 | 74.7 | 320 | 1.00 | 2.96 | 36 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 26.371 | 1.5 | 72.2 | 73.7 | 320 | 1.00 | 2.96 | 26 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 26.218 | 1.5 | 71.4 | 73.2 | 320 | 1.00 | 2.96 | 24 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CU...` | 2948 | 25.837 | 1.5 | 6.0 | 9.0 | 832 | 0.96 | 7.70 | 16 | 0.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nn` | 356 | 24.801 | 1.4 | 65.6 | 96.4 | 192 | 0.97 | 1.78 | 222 | 80.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::func_wrapper_t...` | 2144 | 24.015 | 1.3 | 9.2 | 22.2 | 156 | 0.66 | 1.44 | 32 | 0.0 |  |  | tail |
| `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<c10::BFloat16>, std...` | 4864 | 23.628 | 1.3 | 2.6 | 6.7 | 624 | 1.00 | 5.78 | 16 | 0.0 |  |  | short |
| `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::T...` | 4400 | 22.346 | 1.3 | 3.5 | 8.4 | 688 | 0.99 | 6.37 | 28 | 0.0 |  |  | short |
| `void flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::...` | 500 | 21.676 | 1.2 | 25.8 | 139.2 | 64 | 0.61 | 0.59 | 255 | 64.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float,...` | 2144 | 20.585 | 1.2 | 9.2 | 12.0 | 156 | 0.66 | 1.44 | 32 | 0.0 |  |  | tail |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 991 | 19.313 | 1.1 | 19.7 | 23.7 | 64 | 0.63 | 0.59 | 158 | 96.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, flo...` | 4400 | 18.823 | 1.1 | 2.9 | 4.7 | 64 | 0.52 | 0.59 | 28 | 0.0 |  |  | short |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_nn` | 849 | 15.511 | 0.9 | 18.4 | 24.6 | 80 | 0.71 | 0.74 | 150 | 96.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BU...` | 2144 | 15.484 | 0.9 | 5.4 | 14.9 | 2752 | 1.00 | 25.48 | 16 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 368 | 14.342 | 0.8 | 39.0 | 40.3 | 320 | 1.00 | 2.96 | 32 | 2.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nn` | 110 | 14.339 | 0.8 | 103.0 | 180.2 | 96 | 0.89 | 0.89 | 226 | 144.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CU...` | 1056 | 13.593 | 0.8 | 6.3 | 35.2 | 2016 | 1.00 | 18.67 | 16 | 0.0 |  |  | skewed |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 4 | 262 | 33.0 | 15.9 | 52% | 0.63 | 4/4 | 8.640 | 0.5 | `void cudnn::engines_precompiled::nchw...` -> `void cudnn::engines_precompiled::nchw...` -> `void cutlass__5x_cudnn::Kernel<cutlas...` -> `void cudnn::engines_precompiled::nhwc...` |
| 2 | 7 | 6 | 56 | 59.0 | 53.0 | 10% | 0.88 | 3/6 | 3.305 | 0.2 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |
| 3 | 7 | 3 | 58 | 48.3 | 36.6 | 24% | 0.81 | 2/3 | 2.801 | 0.2 | `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 3 | 79 | 32.3 | 23.5 | 27% | 0.73 | 0/3 | 2.553 | 0.1 | `void flash::flash_bwd_convert_dq_kern...` -> `void at::native::reduce_kernel<128, 4...` -> `void at::native::reduce_kernel<128, 4...` |
| 5 | 7 | 3 | 61 | 40.6 | 33.9 | 16% | 0.83 | 1/3 | 2.475 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<128, 4...` -> `void at::native::vectorized_elementwi...` |
| 6 | 7 | 4 | 34 | 65.2 | 57.0 | 13% | 0.87 | 1/4 | 2.216 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<128, 4...` |
| 7 | 7 | 3 | 48 | 45.6 | 42.4 | 7% | 0.95 | 2/3 | 2.191 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 3 | 32 | 59.0 | 49.9 | 16% | 0.76 | 1/3 | 1.889 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::reduce_kernel<512, 1...` |
| 9 | 7 | 3 | 48 | 31.2 | 28.5 | 9% | 0.57 | 2/3 | 1.496 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` |
| 10 | 7 | 3 | 32 | 43.4 | 39.9 | 8% | 0.90 | 2/3 | 1.388 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 11 | 7 | 3 | 127 | 10.7 | 7.9 | 26% | 0.40 | 3/3 | 1.356 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 12 | 7 | 3 | 40 | 25.3 | 10.2 | 59% | 0.01 | 3/3 | 1.011 | 0.1 | `void at_cuda_detail::cub::DeviceCompa...` -> `void at_cuda_detail::cub::DeviceSelec...` -> `void at::native::(anonymous namespace...` |
| 13 | 7 | 4 | 17 | 43.3 | 39.0 | 10% | 0.93 | 1/4 | 0.736 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 14 | 7 | 3 | 9 | 63.0 | 46.8 | 26% | 0.71 | 3/3 | 0.567 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 15 | 7 | 4 | 5 | 47.8 | 43.6 | 9% | 0.85 | 2/4 | 0.239 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |
| 16 | 7 | 3 | 9 | 21.5 | 17.8 | 17% | 0.70 | 2/3 | 0.193 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 17 | 7 | 6 | 4 | 37.9 | 31.7 | 16% | 0.69 | 5/6 | 0.152 | 0.0 | `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::reduce_kernel<512, 1...` |
| 18 | 7 | 3 | 4 | 31.8 | 29.1 | 8% | 0.78 | 2/3 | 0.127 | 0.0 | `void at::native::reduce_kernel<128, 4...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 128136 | 1780.514 | 5416.702 | 126436 | 29.7 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.
