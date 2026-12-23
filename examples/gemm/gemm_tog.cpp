// A GEMM-like tile: C = A x B over K reduction steps. Each step loads a 64x64 tile of A and of B and runs MAC in
// place on ACC; EPILOGUE then turns ACC into OUT, which is stored. MAC is tile 0 of the cycle table, EPILOGUE 1.
// Its dispatch states its spad: four TxT f32 tiles, 4 x 16384 bytes over tpuv6e's 128 lanes.
#include "togsim.hpp"
using namespace togsim;

struct Gemm : Tog<Gemm> {
  static constexpr int64_t T = 64, K = 2;
  static constexpr int64_t SPAD = per_lane(4 * f32(T, T), 128);
  static constexpr Node MAC{.id = 0, .count = 2}, EPILOGUE{.id = 1, .count = 2};

  void entry(Kernel& k) const { dispatch<&Gemm::body>(k, {.spad = SPAD}); }

  // A is T x (K*T) and B is (K*T) x T, so step k's tiles start at elements k*T and k*T*T. The MACs run one after
  // another because a compute blocks its work-item: the call order is all that orders them.
  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    for (int64_t k = 0; k < K; k++) {
      load(w, {.src = {.ptr = 0, .type = f32, .offset = k * T, .dims = {T, T}, .strides = {K * T, 1}}, .sem = ready});
      wait(w, {.sem = ready});
      load(w, {.src = {.ptr = 1, .type = f32, .offset = k * T * T, .dims = {T, T}, .strides = {T, 1}}, .sem = ready});
      wait(w, {.sem = ready});
      compute(w, {.node = MAC});
    }
    compute(w, {.node = EPILOGUE});
    store(w, {.dst = {.ptr = 2, .type = f32, .offset = 0, .dims = {T, T}, .strides = {T, 1}}});
  }
};
