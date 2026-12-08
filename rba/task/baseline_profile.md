# profile

tree targets/reference, config None

4 optimizer steps (16 micro-steps) after 4 warmup optimizer steps; instrumented: not comparable with `time`

window 7.35 s for 4 optimizer steps; GPU busy 1.80 s (25%); kernel time 1.80 s

host time per optimizer step (s): 1.979, 1.806, 1.763, 1.811

kernel utilization report: `kernels.md` / `kernels.json`

## kernel time by category (ms)

| category | ms |
|---|---|
| gemm | 534.0 |
| elementwise/reduce | 435.8 |
| memcpy/cast | 381.4 |
| optimizer | 282.6 |
| attention | 91.7 |
| other | 24.4 |
| norm | 14.3 |
| conv | 2.7 |

## GPU time inside model calls (forward only: kernels that start while the call is open; backward kernels run later. Ranges nest: `talker` contains `talker_backbone`, `code_predictor`, `code_predictor_backbone`, `codec_head`)

| call | GPU ms | calls | CPU ms |
|---|---|---|---|
| code_predictor_backbone | 300.51 | 32 | 287.41 |
| codec_head | 1.05 | 32 | 3.71 |
| speaker_encoder | 55.2 | 32 | 219.35 |
| talker | 602.91 | 32 | 2085.45 |
| talker_backbone | 599.02 | 32 | 2061.35 |

## top kernels

| ms | calls | share | kernel |
|---|---|---|---|
| 129.127 | 10428 | 0.0715 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(int, at::native::CUDA` |
| 93.183 | 9648 | 0.0516 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::` |
| 78.886 | 1414 | 0.0437 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nt` |
| 62.491 | 900 | 0.0346 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn` |
| 62.142 | 778 | 0.0344 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` |
| 56.873 | 5344 | 0.0315 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::bi` |
| 52.978 | 3216 | 0.0294 | `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<c10::BFloat16, at::native::func_wrapper_t<c10::BFloat16, at::native::sum_functor` |
| 52.652 | 736 | 0.0292 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<1>, at::native::(ano` |
| 48.877 | 2059 | 0.0271 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nt` |
| 48.683 | 368 | 0.027 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListScalarListMetadata<float, 3>,` |
| 48.246 | 7460 | 0.0267 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&):` |
| 44.82 | 528 | 0.0248 | `void flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<128, 64, 128, 8, 2, 4, 2, false, false, cutlass::bfloat16_t` |
| 41.709 | 628 | 0.0231 | `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` |
| 40.783 | 4320 | 0.0226 | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const:` |
| 40.212 | 903 | 0.0223 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_nn` |
| 37.287 | 368 | 0.0207 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<3>, at::native::(ano` |
| 36.873 | 368 | 0.0204 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<2>, at::native::(ano` |
| 35.493 | 5376 | 0.0197 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<flo` |
| 30.57 | 2704 | 0.0169 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_` |
| 30.508 | 769 | 0.0169 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn` |
| 29.587 | 2112 | 0.0164 | `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymous namespace)::OpaqueType<2u>, unsigned int, 4, 64, 64>(at::` |
| 28.404 | 284 | 0.0157 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nt` |
| 27.896 | 368 | 0.0155 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListScalarListMetadata<float, 1>,` |
| 26.669 | 368 | 0.0148 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<2>, at::native::(ano` |
| 26.371 | 368 | 0.0146 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<1>, at::native::(ano` |
| 26.218 | 368 | 0.0145 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<1>, at::native::(ano` |
| 25.837 | 2948 | 0.0143 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::BFloat16> >(at::TensorIterat` |
| 24.801 | 356 | 0.0137 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nn` |
| 24.015 | 2144 | 0.0133 | `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, f` |
| 23.628 | 4864 | 0.0131 | `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<c10::BFloat16>, std::array<char*, 1ul> >(int, at::native::FillFunc` |
| 22.346 | 4400 | 0.0124 | `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std::ar` |
| 21.676 | 500 | 0.012 | `void flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::bfloat16_t, Flash_kernel_traits<128, 128, 64, 4` |
| 20.585 | 2144 | 0.0114 | `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, 4, ` |
| 19.313 | 991 | 0.0107 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` |
| 18.823 | 4400 | 0.0104 | `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<flo` |
| 18.365 | 2868 | 0.0102 | `Memcpy DtoD (Device -> Device)` |
| 15.511 | 849 | 0.0086 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_nn` |
| 15.484 | 2144 | 0.0086 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BUnaryFunctor<float, float, float, at::native::bi` |
| 14.342 | 368 | 0.0079 | `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorListMetadata<1>, at::native::LpNo` |
| 14.339 | 110 | 0.0079 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nn` |

## top CPU ops (self time)

| ms | calls | op |
|---|---|---|
| 402.91 | 29440 | aten::mul |
| 392.12 | 11888 | aten::mm |
| 180.47 | 22204 | aten::copy_ |
| 136.67 | 5924 | aten::sum |
| 117.07 | 6496 | aten::pow |
| 110.54 | 13376 | aten::add_ |
| 109.93 | 6500 | aten::add |
| 108.62 | 20416 | aten::empty |
| 104.42 | 15252 | aten::empty_strided |
| 78.5 | 26884 | aten::view |
| 70.82 | 62802 | aten::as_strided |
| 70.18 | 10612 | aten::_to_copy |
| 68.57 | 26756 | aten::transpose |
| 65.63 | 20308 | aten::t |
| 65.26 | 3188 | aten::cat |
| 57.39 | 1696 | aten::_index_put_impl_ |
| 56.99 | 22992 | aten::reshape |
| 55.33 | 15570 | aten::slice |
| 47.81 | 2192 | aten::mean |
| 44.79 | 1712 | aten::index |
| 44.61 | 6776 | aten::fill_ |
| 40.84 | 2192 | aten::div |
| 34.88 | 2144 | aten::rsqrt |
| 33.66 | 2112 | aten::neg |
| 32.61 | 608 | aten::cudnn_convolution |
