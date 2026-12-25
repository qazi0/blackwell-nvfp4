// PyTorch TORCH_LIBRARY schema declarations and CPython Stable ABI (_C) module
// entry point for blackwell-turbo.
//
// Uses TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) so csrc/cpu/suffix_matcher.cpp
// can register the 8 CPU suffix_store_* ops in its own fragment without
// duplicate-library conflicts.

#include <Python.h>
#include <torch/library.h>

#if defined(BLACKWELL_TURBO_STABLE_ABI) && __has_include(<torch/csrc/stable/library.h>)
#include <torch/csrc/stable/library.h>
#endif

namespace blackwell_turbo {

#if !defined(BLACKWELL_TURBO_CPU_ONLY)
void init_w4a4_carveouts();
void init_w4a8_carveouts();
void init_w4a16_carveouts();
#endif

bool has_cuda_kernels_impl() {
#if defined(BLACKWELL_TURBO_CPU_ONLY)
  return false;
#else
  return true;
#endif
}

void init_carveouts_impl() {
#if !defined(BLACKWELL_TURBO_CPU_ONLY)
  init_w4a4_carveouts();
  init_w4a8_carveouts();
  init_w4a16_carveouts();
#endif
}

}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  // Lifecycle & capability queries (no tensor arguments).
  m.def("has_cuda_kernels() -> bool");
  m.def("init_carveouts() -> ()");

  // Group B: Dense W4A4 NVFP4 Swap-AB + Split-K + Fused Norm/SwiGLU/Quant.
  m.def(
      "fused_rmsnorm_fp4_quant("
      "Tensor x, Tensor norm_w, Tensor scale_inv, float eps, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf) -> ()");
  m.def(
      "bf16_to_fp4_quant("
      "Tensor x, Tensor scale_inv, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf) -> ()");
  m.def(
      "fused_gate_up_swiglu_fp4("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, "
      "Tensor alpha, Tensor down_in_scale_inv, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf) -> ()");
  m.def(
      "w4a4_gemm("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, "
      "Tensor alpha, Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "w4a4_gemm_res("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, "
      "Tensor alpha, Tensor residual, Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "w4a4_gemm_postnorm_res("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, "
      "Tensor alpha, Tensor norm_w, Tensor residual, float eps, "
      "Tensor(a!) partials, Tensor(b!) out) -> ()");

  // Group C: Dynamic 1x128 W4A8 (FP8 E4M3 x NVFP4), optional 2x unit-scale mxf8f6f4.
  m.def(
      "quant_bf16_to_fp8_1x128("
      "Tensor x, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
  m.def(
      "w4a8_gemm_1x128("
      "Tensor act_fp8, Tensor act_scale, Tensor w_fp4, Tensor w_sf, "
      "Tensor w_global_scale, Tensor(a!) partials, Tensor(b!) out, "
      "bool use_mxf8=False) -> ()");

  // Group D: Small-M Swap-AB + Split-K W4A16_NVFP4 + Generalized Post-Norm Residual.
  m.def(
      "w4a16_gemm("
      "Tensor x, Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, "
      "Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "w4a16_gemm_postnorm_res("
      "Tensor x, Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, "
      "Tensor norm_w, Tensor residual, float eps, "
      "Tensor(a!) partials, Tensor(b!) out) -> ()");

  // Group E (GPU): DFlash-2 Best-First Tree Extractor + Hybrid Suffix Merger.
  m.def(
      "extract_dflash_tree("
      "Tensor anchor_ids, Tensor? candidate_ids, Tensor? scores, "
      "Tensor suffix_tokens, Tensor suffix_lens, Tensor prefix_lens, "
      "Tensor tau_sel, Tensor spine_thresh, "
      "Tensor(a!) out_draft_tokens, Tensor(b!) out_positions, "
      "Tensor(c!) out_ret_index, Tensor(d!) out_next_token, "
      "Tensor(e!) out_next_sibling, Tensor(f!) out_local_mask) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("has_cuda_kernels", &blackwell_turbo::has_cuda_kernels_impl);
  m.impl("init_carveouts", &blackwell_turbo::init_carveouts_impl);
}

namespace {

static PyMethodDef kBlackwellTurboMethods[] = {
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kBlackwellTurboModule = {
    PyModuleDef_HEAD_INIT,
    "_C",
    "Native C++/CUDA extension for blackwell-turbo (registers torch.ops.blackwell_turbo.*).",
    -1,
    kBlackwellTurboMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__C(void) {
  return PyModule_Create(&kBlackwellTurboModule);
}
