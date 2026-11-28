# LeetGPU Solutions

My CUDA solutions to the [LeetGPU](https://leetgpu.com) challenges. The folders follow the same layout as the official challenge set, [AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges): `<difficulty>/<id>_<name>/`.

Most problems were solved during my [100 days of CUDA](https://github.com/pavelsimo/100-days-of-cuda) challenge, where you can find the notes and write-ups behind each solution. When i came back to a problem with a faster or different approach, the new version lives in the same folder with a `_2`, `_3`, ... suffix, in the order i wrote them.

## Progress

| Difficulty | Solved |
| --- | --- |
| [Easy](easy) | 18 / 20 |
| [Medium](medium) | 78 / 92 |
| [Hard](hard) | 16 / 35 |
| **Total** | **112 / 147** |

192 solutions in total.

## Categories

- [Basics & Element-wise Ops](#basics--element-wise-ops) (10)
- [Activations](#activations) (6)
- [Reductions & Scans](#reductions--scans) (19)
- [Matrix Multiplication & Linear Algebra](#matrix-multiplication--linear-algebra) (11)
- [Convolution, Stencils & Pooling](#convolution-stencils--pooling) (8)
- [Normalization](#normalization) (9)
- [Attention](#attention) (20)
- [Transformer Blocks & LLM Layers](#transformer-blocks--llm-layers) (9)
- [Sampling & Decoding](#sampling--decoding) (5)
- [Losses, Optimizers & Classic ML](#losses-optimizers--classic-ml) (9)
- [Sorting, Graphs & Simulation](#sorting-graphs--simulation) (6)

## Basics & Element-wise Ops

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 1 | [Vector Addition](easy/1_vector_add) | Easy | [solution](easy/1_vector_add/vector_add.cu) |
| 3 | [Matrix Transpose](easy/3_matrix_transpose) | Easy | [v1](easy/3_matrix_transpose/matrix_transpose.cu) naive · [v2](easy/3_matrix_transpose/matrix_transpose_2.cu) baseline · [v3](easy/3_matrix_transpose/matrix_transpose_3.cu) shared memory tiling · [v4](easy/3_matrix_transpose/matrix_transpose_4.cu) tiling + padding · [v5](easy/3_matrix_transpose/matrix_transpose_5.cu) tiling + XOR swizzling |
| 7 | [Color Inversion](easy/7_color_inversion) | Easy | [solution](easy/7_color_inversion/color_inversion.cu) |
| 8 | [Matrix Addition](easy/8_matrix_addition) | Easy | [solution](easy/8_matrix_addition/matrix_addition.cu) |
| 19 | [Reverse Array](easy/19_reverse_array) | Easy | [solution](easy/19_reverse_array/reverse_array.cu) |
| 24 | [Rainbow Table](easy/24_rainbow_table) | Easy | [solution](easy/24_rainbow_table/rainbow_table.cu) |
| 31 | [Matrix Copy](easy/31_matrix_copy) | Easy | [v1](easy/31_matrix_copy/matrix_copy.cu) naive · [v2](easy/31_matrix_copy/matrix_copy_2.cu) vectorized · [v3](easy/31_matrix_copy/matrix_copy_3.cu) vectorized |
| 62 | [Value Clipping](easy/62_value_clipping) | Easy | [solution](easy/62_value_clipping/value_clipping.cu) |
| 63 | [Interleave Arrays](easy/63_interleave) | Easy | [v1](easy/63_interleave/interleave.cu) naive · [v2](easy/63_interleave/interleave_2.cu) vectorized |
| 66 | [RGB to Grayscale](easy/66_rgb_to_grayscale) | Easy | [solution](easy/66_rgb_to_grayscale/rgb_to_grayscale.cu) |

## Activations

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 21 | [ReLU](easy/21_relu) | Easy | [solution](easy/21_relu/relu.cu) |
| 23 | [Leaky ReLU](easy/23_leaky_relu) | Easy | [solution](easy/23_leaky_relu/leaky_relu.cu) |
| 52 | [Sigmoid Linear Unit](easy/52_silu) | Easy | [solution](easy/52_silu/silu.cu) |
| 54 | [Swish-Gated Linear Unit](easy/54_swiglu) | Easy | [solution](easy/54_swiglu/swiglu.cu) |
| 65 | [Gaussian Error Gated Linear Unit](easy/65_geglu) | Easy | [solution](easy/65_geglu/geglu.cu) |
| 68 | [Sigmoid Activation](easy/68_sigmoid) | Easy | [v1](easy/68_sigmoid/sigmoid.cu) · [v2](easy/68_sigmoid/sigmoid_2.cu) |

## Reductions & Scans

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 4 | [Reduction](medium/4_reduction) | Medium | [v1](medium/4_reduction/reduction.cu) shared memory · [v2](medium/4_reduction/reduction_2.cu) warp shuffles |
| 13 | [Histogramming](medium/13_histogramming) | Medium | [v1](medium/13_histogramming/histogramming.cu) global `atomicAdd` · [v2](medium/13_histogramming/histogramming_2.cu) privatization |
| 16 | [Prefix Sum](medium/16_prefix_sum) | Medium | [solution](medium/16_prefix_sum/prefix_sum.cu) |
| 17 | [Dot Product](medium/17_dot_product) | Medium | [v1](medium/17_dot_product/dot_product.cu) shared memory · [v2](medium/17_dot_product/dot_product_2.cu) baseline · [v3](medium/17_dot_product/dot_product_3.cu) warp shuffles · [v4](medium/17_dot_product/dot_product_4.cu) `float4` loads · [v5](medium/17_dot_product/dot_product_5.cu) cuBLAS |
| 27 | [Mean Squared Error](medium/27_mean_squared_error) | Medium | [solution](medium/27_mean_squared_error/mean_squared_error.cu) |
| 35 | [Monte Carlo Integration](medium/35_monte_carlo_integration) | Medium | [v1](medium/35_monte_carlo_integration/monte_carlo_integration.cu) shared memory · [v2](medium/35_monte_carlo_integration/monte_carlo_integration_2.cu) warp shuffles · [v3](medium/35_monte_carlo_integration/monte_carlo_integration_3.cu) separate scaling kernel |
| 43 | [Count Array Element](medium/43_count_array_element) | Medium | [solution](medium/43_count_array_element/count_array_element.cu) |
| 44 | [Count 2D Array Element](medium/44_count_2d_array_element) | Medium | [solution](medium/44_count_2d_array_element/count_2d_array_element.cu) |
| 45 | [Count 3D Array Element](medium/45_count_3d_array_element) | Medium | [solution](medium/45_count_3d_array_element/count_3d_array_element.cu) |
| 47 | [Subarray Sum](medium/47_subarray_sum) | Medium | [v1](medium/47_subarray_sum/subarray_sum.cu) prefix sum · [v2](medium/47_subarray_sum/subarray_sum_2.cu) reduction · [v3](medium/47_subarray_sum/subarray_sum_3.cu) reduction |
| 48 | [2D Subarray Sum](medium/48_2d_subarray_sum) | Medium | [v1](medium/48_2d_subarray_sum/2d_subarray_sum.cu) · [v2](medium/48_2d_subarray_sum/2d_subarray_sum_2.cu) · [v3](medium/48_2d_subarray_sum/2d_subarray_sum_3.cu) |
| 49 | [3D Subarray Sum](medium/49_3d_subarray_sum) | Medium | [solution](medium/49_3d_subarray_sum/3d_subarray_sum.cu) |
| 51 | [Max Subarray Sum](medium/51_max_subarray_sum) | Medium | [v1](medium/51_max_subarray_sum/max_subarray_sum.cu) naive · [v2](medium/51_max_subarray_sum/max_subarray_sum_2.cu) prefix sums · [v3](medium/51_max_subarray_sum/max_subarray_sum_3.cu) parallel prefix sums · [v4](medium/51_max_subarray_sum/max_subarray_sum_4.cu) privatized `atomicMax` |
| 58 | [FP16 Dot Product](medium/58_fp16_dot_product) | Medium | [v1](medium/58_fp16_dot_product/fp16_dot_product.cu) baseline · [v2](medium/58_fp16_dot_product/fp16_dot_product_2.cu) warp shuffles + vectorized |
| 77 | [Integral Image](medium/77_integral_image) | Medium | [solution](medium/77_integral_image/integral_image.cu) |
| 82 | [Linear Recurrence](medium/82_linear_recurrence) | Medium | [solution](medium/82_linear_recurrence/linear_recurrence.cu) |
| 110 | [Parallel Reverse Scan (GAE)](medium/110_gae_reverse_scan) | Medium | [solution](medium/110_gae_reverse_scan/gae_reverse_scan.cu) |
| 125 | [Scatter Add](medium/125_scatter_add) | Medium | [solution](medium/125_scatter_add/scatter_add.cu) |
| 126 | [Row-wise Argmax](medium/126_row_argmax) | Medium | [solution](medium/126_row_argmax/row_argmax.cu) |

## Matrix Multiplication & Linear Algebra

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 2 | [Matrix Multiplication](easy/2_matrix_multiplication) | Easy | [solution](easy/2_matrix_multiplication/matrix_multiplication.cu) |
| 18 | [Sparse Matrix-Vector Multiplication](medium/18_sparse_matrix_vector_multiplication) | Medium | [v1](medium/18_sparse_matrix_vector_multiplication/sparse_matrix_vector_multiplication.cu) one thread per row · [v2](medium/18_sparse_matrix_vector_multiplication/sparse_matrix_vector_multiplication_2.cu) packed non-zeros · [v3](medium/18_sparse_matrix_vector_multiplication/sparse_matrix_vector_multiplication_3.cu) one warp per row |
| 22 | [General Matrix Multiplication (GEMM)](medium/22_gemm) | Medium | [v1](medium/22_gemm/gemm.cu) naive · [v2](medium/22_gemm/gemm_2.cu) global memory coalescing · [v3](medium/22_gemm/gemm_3.cu) shared memory caching |
| 30 | [Batched Matrix Multiplication](medium/30_batched_matrix_multiplication) | Medium | [v1](medium/30_batched_matrix_multiplication/batched_matrix_multiplication.cu) · [v2](medium/30_batched_matrix_multiplication/batched_matrix_multiplication_2.cu) |
| 32 | [INT8 Quantized MatMul](medium/32_int8_quantized_matmul) | Medium | [v1](medium/32_int8_quantized_matmul/int8_quantized_matmul.cu) · [v2](medium/32_int8_quantized_matmul/int8_quantized_matmul_2.cu) |
| 33 | [Ordinary Least Squares](medium/33_ordinary_least_squares) | Medium | [solution](medium/33_ordinary_least_squares/ordinary_least_squares.cu) |
| 37 | [Matrix Power](medium/37_matrix_power) | Medium | [v1](medium/37_matrix_power/matrix_power.cu) naive matmul · [v2](medium/37_matrix_power/matrix_power_2.cu) tiled matmul · [v3](medium/37_matrix_power/matrix_power_3.cu) tiled + O(log P) |
| 57 | [FP16 Batched Matrix Multiplication](medium/57_fp16_batched_matmul) | Medium | [solution](medium/57_fp16_batched_matmul/fp16_batched_matmul.cu) |
| 75 | [Sparse Matrix-Dense Matrix Multiplication](medium/75_sparse_matrix_dense_matrix_multiplication) | Medium | [v1](medium/75_sparse_matrix_dense_matrix_multiplication/sparse_matrix_dense_matrix_multiplication.cu) · [v2](medium/75_sparse_matrix_dense_matrix_multiplication/sparse_matrix_dense_matrix_multiplication_2.cu) |
| 81 | [INT4 Weight-Only Quantized MatMul](medium/81_int4_matmul) | Medium | [solution](medium/81_int4_matmul/int4_matmul.cu) |
| 99 | [Grouped GEMM](medium/99_grouped_gemm) | Medium | [v1](medium/99_grouped_gemm/grouped_gemm.cu) one launch per group · [v2](medium/99_grouped_gemm/grouped_gemm_2.cu) single launch · [v3](medium/99_grouped_gemm/grouped_gemm_3.cu) CUDA streams |

## Convolution, Stencils & Pooling

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 9 | [1D Convolution](easy/9_1d_convolution) | Easy | [solution](easy/9_1d_convolution/1d_convolution.cu) |
| 10 | [2D Convolution](medium/10_2d_convolution) | Medium | [v1](medium/10_2d_convolution/2d_convolution.cu) naive · [v2](medium/10_2d_convolution/2d_convolution_2.cu) shared memory tiling · [v3](medium/10_2d_convolution/2d_convolution_3.cu) baseline · [v4](medium/10_2d_convolution/2d_convolution_4.cu) tiling + constant memory · [v5](medium/10_2d_convolution/2d_convolution_5.cu) templated loop unrolling |
| 11 | [3D Convolution](medium/11_3d_convolution) | Medium | [solution](medium/11_3d_convolution/3d_convolution.cu) |
| 28 | [Gaussian Blur](medium/28_gaussian_blur) | Medium | [solution](medium/28_gaussian_blur/gaussian_blur.cu) |
| 42 | [2D Max Pooling](medium/42_2d_max_pooling) | Medium | [solution](medium/42_2d_max_pooling/2d_max_pooling.cu) |
| 69 | [2D Jacobi Stencil](medium/69_jacobi_stencil_2d) | Medium | [solution](medium/69_jacobi_stencil_2d/jacobi_stencil_2d.cu) |
| 90 | [Causal Depthwise Conv1d](medium/90_causal_depthwise_conv1d) | Medium | [v1](medium/90_causal_depthwise_conv1d/causal_depthwise_conv1d.cu) · [v2](medium/90_causal_depthwise_conv1d/causal_depthwise_conv1d_2.cu) |
| 118 | [Vision Transformer Patch Embedding](medium/118_vit_patch_embedding) | Medium | [solution](medium/118_vit_patch_embedding/vit_patch_embedding.cu) |

## Normalization

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 5 | [Softmax](medium/5_softmax) | Medium | [v1](medium/5_softmax/softmax.cu) three kernels · [v2](medium/5_softmax/softmax_2.cu) baseline · [v3](medium/5_softmax/softmax_3.cu) single kernel · [v4](medium/5_softmax/softmax_4.cu) online softmax · [v5](medium/5_softmax/softmax_5.cu) cuDNN · [v6](medium/5_softmax/softmax_6.cu) online partials |
| 40 | [Batch Normalization](medium/40_batch_normalization) | Medium | [solution](medium/40_batch_normalization/batch_normalization.cu) |
| 50 | [RMS Normalization](medium/50_rms_normalization) | Medium | [solution](medium/50_rms_normalization/rms_normalization.cu) |
| 83 | [Fused Residual Add and RMS Norm](medium/83_fused_residual_add_rms_norm) | Medium | [v1](medium/83_fused_residual_add_rms_norm/fused_residual_add_rms_norm.cu) · [v2](medium/83_fused_residual_add_rms_norm/fused_residual_add_rms_norm_2.cu) |
| 105 | [Group Normalization](medium/105_group_normalization) | Medium | [solution](medium/105_group_normalization/group_normalization.cu) |
| 113 | [Layer Normalization](medium/113_layer_normalization) | Medium | [solution](medium/113_layer_normalization/layer_normalization.cu) |
| 142 | [RMS Norm Backward](medium/142_rms_norm_backward) | Medium | [solution](medium/142_rms_norm_backward/rms_norm_backward.cu) |
| 143 | [Fused Residual Add and LayerNorm with Saved Statistics](hard/143_fused_residual_add_layernorm) | Hard | [solution](hard/143_fused_residual_add_layernorm/fused_residual_add_layernorm.cu) |
| 144 | [Layer Norm Backward](medium/144_layer_norm_backward) | Medium | [solution](medium/144_layer_norm_backward/layer_norm_backward.cu) |

## Attention

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 6 | [Softmax Attention](medium/6_softmax_attention) | Medium | [v1](medium/6_softmax_attention/softmax_attention.cu) · [v2](medium/6_softmax_attention/softmax_attention_2.cu) |
| 12 | [Multi-Head Attention](hard/12_multi_head_attention) | Hard | [v1](hard/12_multi_head_attention/multi_head_attention.cu) · [v2](hard/12_multi_head_attention/multi_head_attention_2.cu) |
| 26 | [Multi-Head Cross-Attention](hard/26_multi_head_cross_attention) | Hard | [solution](hard/26_multi_head_cross_attention/multi_head_cross_attention.cu) |
| 53 | [Causal Self-Attention](hard/53_casual_attention) | Hard | [v1](hard/53_casual_attention/casual_attention.cu) · [v2](hard/53_casual_attention/casual_attention_2.cu) templated masked matmul |
| 55 | [Attention with Linear Biases](medium/55_attn_w_linear_bias) | Medium | [v1](medium/55_attn_w_linear_bias/attn_w_linear_bias.cu) · [v2](medium/55_attn_w_linear_bias/attn_w_linear_bias_2.cu) |
| 56 | [Linear Self-Attention](hard/56_linear_attention) | Hard | [v1](hard/56_linear_attention/linear_attention.cu) · [v2](hard/56_linear_attention/linear_attention_2.cu) |
| 59 | [Sliding Window Self-Attention](hard/59_sliding_window_attn) | Hard | [v1](hard/59_sliding_window_attn/sliding_window_attn.cu) · [v2](hard/59_sliding_window_attn/sliding_window_attn_2.cu) one thread per token |
| 61 | [Rotary Positional Embedding](medium/61_rope_embedding) | Medium | [v1](medium/61_rope_embedding/rope_embedding.cu) · [v2](medium/61_rope_embedding/rope_embedding_2.cu) · [v3](medium/61_rope_embedding/rope_embedding_3.cu) |
| 80 | [Grouped Query Attention](medium/80_grouped_query_attention) | Medium | [solution](medium/80_grouped_query_attention/grouped_query_attention.cu) |
| 86 | [Paged KV-Cache Attention](medium/86_paged_attention) | Medium | [solution](medium/86_paged_attention/paged_attention.cu) |
| 92 | [Decaying Causal Attention](medium/92_decaying_causal_attention) | Medium | [solution](medium/92_decaying_causal_attention/decaying_causal_attention.cu) |
| 96 | [INT8 KV-Cache Attention](medium/96_int8_kv_cache_attention) | Medium | [solution](medium/96_int8_kv_cache_attention/int8_kv_cache_attention.cu) |
| 102 | [Variable-Length Causal Attention](medium/102_varlen_causal_attention) | Medium | [solution](medium/102_varlen_causal_attention/varlen_causal_attention.cu) |
| 111 | [Softmax Attention Backward](medium/111_softmax_attention_backward) | Medium | [v1](medium/111_softmax_attention_backward/softmax_attention_backward.cu) naive · [v2](medium/111_softmax_attention_backward/softmax_attention_backward_2.cu) precomputed row sums + tiled matmul |
| 112 | [Attention with Sinks](medium/112_attention_with_sinks) | Medium | [v1](medium/112_attention_with_sinks/attention_with_sinks.cu) · [v2](medium/112_attention_with_sinks/attention_with_sinks_2.cu) · [v3](medium/112_attention_with_sinks/attention_with_sinks_3.cu) · [v4](medium/112_attention_with_sinks/attention_with_sinks_4.cu) |
| 114 | [Multi-Head Latent Attention Decode](hard/114_multi_head_latent_attention) | Hard | [solution](hard/114_multi_head_latent_attention/multi_head_latent_attention.cu) |
| 115 | [Fused QKV Projection with RoPE and KV Cache Update](medium/115_fused_qkv_rope_kv_cache_update) | Medium | [solution](medium/115_fused_qkv_rope_kv_cache_update/fused_qkv_rope_kv_cache_update.cu) |
| 119 | [Block-Sparse KV Selection Attention](hard/119_block_sparse_kv_selection) | Hard | [solution](hard/119_block_sparse_kv_selection/block_sparse_kv_selection.cu) |
| 128 | [Split-KV Attention Reduction](medium/128_split_kv_attention_reduction) | Medium | [solution](medium/128_split_kv_attention_reduction/split_kv_attention_reduction.cu) |
| 147 | [Gated Attention](hard/147_gated_attention) | Hard | [solution](hard/147_gated_attention/gated_attention.cu) |

## Transformer Blocks & LLM Layers

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 64 | [Weight Dequantization](medium/64_weight_dequantization) | Medium | [solution](medium/64_weight_dequantization/weight_dequantization.cu) |
| 67 | [MoE Top-K Gating](medium/67_moe_topk_gating) | Medium | [solution](medium/67_moe_topk_gating/moe_topk_gating.cu) |
| 74 | [GPT-2 Transformer Block](hard/74_gpt2_block) | Hard | [solution](hard/74_gpt2_block/gpt2_block.cu) |
| 76 | [Adder Transformer Inference](medium/76_adder_transformer) | Medium | [v1](medium/76_adder_transformer/adder_transformer.cu) baseline · [v2](medium/76_adder_transformer/adder_transformer_2.cu) KV cache |
| 84 | [SwiGLU MLP Block](medium/84_swiglu_mlp_block) | Medium | [v1](medium/84_swiglu_mlp_block/swiglu_mlp_block.cu) naive matmul · [v2](medium/84_swiglu_mlp_block/swiglu_mlp_block_2.cu) tiled matmul |
| 85 | [LoRA Linear](medium/85_lora_linear) | Medium | [v1](medium/85_lora_linear/lora_linear.cu) naive matmul · [v2](medium/85_lora_linear/lora_linear_2.cu) tiled matmul |
| 94 | [SSM Selective Scan](medium/94_ssm_selective_scan) | Medium | [solution](medium/94_ssm_selective_scan/ssm_selective_scan.cu) |
| 106 | [Token Embedding Layer](medium/106_token_embedding_layer) | Medium | [solution](medium/106_token_embedding_layer/token_embedding_layer.cu) |
| 133 | [Multi-LoRA Batched Linear](medium/133_multi_lora_batched_linear) | Medium | [v1](medium/133_multi_lora_batched_linear/multi_lora_batched_linear.cu) matmuls per token · [v2](medium/133_multi_lora_batched_linear/multi_lora_batched_linear_2.cu) one thread per token · [v3](medium/133_multi_lora_batched_linear/multi_lora_batched_linear_3.cu) batched tiled matmul · [v4](medium/133_multi_lora_batched_linear/multi_lora_batched_linear_4.cu) three batched kernels |

## Sampling & Decoding

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 29 | [Top K Selection](medium/29_top_k_selection) | Medium | [v1](medium/29_top_k_selection/top_k_selection.cu) rank sort · [v2](medium/29_top_k_selection/top_k_selection_2.cu) bitonic sort |
| 60 | [Top-p Sampling](medium/60_top_p_sampling) | Medium | [solution](medium/60_top_p_sampling/top_p_sampling.cu) |
| 87 | [Speculative Decoding Verification](medium/87_speculative_decoding_verification) | Medium | [solution](medium/87_speculative_decoding_verification/speculative_decoding_verification.cu) |
| 98 | [Beam Search Step](medium/98_beam_search_step) | Medium | [v1](medium/98_beam_search_step/beam_search_step.cu) rank sort · [v2](medium/98_beam_search_step/beam_search_step_2.cu) early-stop top-k |
| 104 | [Min-P Sampling](medium/104_min_p_sampling) | Medium | [solution](medium/104_min_p_sampling/min_p_sampling.cu) |

## Losses, Optimizers & Classic ML

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 20 | [K-Means Clustering](hard/20_kmeans_clustering) | Hard | [v1](hard/20_kmeans_clustering/kmeans_clustering.cu) · [v2](hard/20_kmeans_clustering/kmeans_clustering_2.cu) |
| 25 | [Categorical Cross Entropy Loss](medium/25_categorical_cross_entropy_loss) | Medium | [v1](medium/25_categorical_cross_entropy_loss/categorical_cross_entropy_loss.cu) extra buffer + warp reduction · [v2](medium/25_categorical_cross_entropy_loss/categorical_cross_entropy_loss_2.cu) warp shuffles only |
| 34 | [Logistic Regression](medium/34_logistic_regression) | Medium | [v1](medium/34_logistic_regression/logistic_regression.cu) gradient descent · [v2](medium/34_logistic_regression/logistic_regression_2.cu) Newton's method |
| 38 | [Nearest Neighbor](medium/38_nearest_neighbor) | Medium | [v1](medium/38_nearest_neighbor/nearest_neighbor.cu) one thread per point · [v2](medium/38_nearest_neighbor/nearest_neighbor_2.cu) `float3` loads · [v3](medium/38_nearest_neighbor/nearest_neighbor_3.cu) shared memory tiling |
| 107 | [PPO Clipped Surrogate Loss](medium/107_ppo_clipped_surrogate_loss) | Medium | [v1](medium/107_ppo_clipped_surrogate_loss/ppo_clipped_surrogate_loss.cu) · [v2](medium/107_ppo_clipped_surrogate_loss/ppo_clipped_surrogate_loss_2.cu) |
| 108 | [DPO Sequence Loss](medium/108_dpo_sequence_loss) | Medium | [solution](medium/108_dpo_sequence_loss/dpo_sequence_loss.cu) |
| 109 | [GRPO Surrogate Loss](medium/109_grpo_surrogate_loss) | Medium | [solution](medium/109_grpo_surrogate_loss/grpo_surrogate_loss.cu) |
| 117 | [Non-Maximum Suppression](hard/117_non_max_suppression) | Hard | [v1](hard/117_non_max_suppression/non_max_suppression.cu) · [v2](hard/117_non_max_suppression/non_max_suppression_2.cu) |
| 127 | [Fused AdamW](medium/127_fused_adamw) | Medium | [v1](medium/127_fused_adamw/fused_adamw.cu) · [v2](medium/127_fused_adamw/fused_adamw_2.cu) |

## Sorting, Graphs & Simulation

| # | Problem | Difficulty | Solutions |
| ---: | --- | --- | --- |
| 14 | [Multi-Agent Simulation](hard/14_multi_agent_sim) | Hard | [v1](hard/14_multi_agent_sim/multi_agent_sim.cu) one thread per agent · [v2](hard/14_multi_agent_sim/multi_agent_sim_2.cu) `float4` loads · [v3](hard/14_multi_agent_sim/multi_agent_sim_3.cu) shared memory tiling |
| 15 | [Sorting](hard/15_sorting) | Hard | [v1](hard/15_sorting/sorting.cu) bitonic sort · [v2](hard/15_sorting/sorting_2.cu) Thrust · [v3](hard/15_sorting/sorting_3.cu) CUB radix sort |
| 46 | [BFS Shortest Path](hard/46_bfs_shortest_path) | Hard | [solution](hard/46_bfs_shortest_path/bfs_shortest_path.cu) |
| 71 | [Parallel Merge](medium/71_parallel_merge) | Medium | [v1](medium/71_parallel_merge/parallel_merge.cu) two kernels · [v2](medium/71_parallel_merge/parallel_merge_2.cu) single kernel · [v3](medium/71_parallel_merge/parallel_merge_3.cu) |
| 72 | [Stream Compaction](medium/72_stream_compaction) | Medium | [solution](medium/72_stream_compaction/stream_compaction.cu) |
| 73 | [All-Pairs Shortest Paths](hard/73_all_pairs_shortest_paths) | Hard | [solution](hard/73_all_pairs_shortest_paths/all_pairs_shortest_paths.cu) |
