// One work-item with 3000 scalar attributes: it loads 16 f32 elements of tensor 0 from the element offset each records,
// in id order, waits for them all and computes.
#include "togsim.hpp"
using namespace togsim;

struct ManyAttributes : Tog<ManyAttributes> {
  static constexpr int64_t N = 3000, T = 16;
  static constexpr int64_t SPAD = per_lane(f32(N, T), 128);
  static constexpr auto attributes = [] {
    std::array<Attribute, N> a{};
    for (int32_t i = 0; i < N; i++) a[i] = Attribute{.id = i, .rank = 0};
    return a;
  }();
  static constexpr Node STEP{.id = 0, .count = 1};

  void entry(Kernel& k) const { dispatch<&ManyAttributes::tile>(k, {.key = 0, .spad = SPAD}); }

  void tile(Item& w) const {
    Semaphore ready = semaphore(w);
    for (const Attribute& a : attributes)
      load(w, {.src = {.ptr = 0, .type = f32, .offset = scalar(w, a), .dims = {T}, .strides = {1}}, .sem = ready});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP});
  }
};
