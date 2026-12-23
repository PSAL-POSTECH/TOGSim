// One work-item (key 0): two trips of an 8 x 16 f32 row gather of tensor 0, element (r, c) of trip t at the position
// ROWS[t][r][c] (the trip as `at`), then a 4 x 8 f32 element gather of tensor 1, element (i, j) at ELEMS[i][j], each
// computed and stored densely to tensor 2. Each gather's index is an i32 tile of tensor 3, loaded and fully waited
// before it. -D<BROKEN> as cases.py names.
#include "togsim.hpp"
using namespace togsim;

struct Gathers : Tog<Gathers> {
  static constexpr int64_t SPAD = per_lane(f32(8, 16) + f32(4, 8) + f32(8, 16) + i32(8) + i32(4, 8), 128);
  static constexpr Attribute ROWS{.id = 0, .rank = 3}, ELEMS{.id = 1, .rank = 2};
  static constexpr std::array attributes{ROWS, ELEMS};
  static constexpr Node STEP{.id = 0, .count = 1};

  void entry(Kernel& k) const { dispatch<&Gathers::tile>(k, {.key = 0, .spad = SPAD}); }

  void tile(Item& w) const {
    Semaphore ready = semaphore(w);
    for (int64_t t = 0; t < 2; ++t) {
      load(w, {.src = {.ptr = 3, .type = i32, .offset = 8 * t, .dims = {8}, .strides = {1}}, .sem = ready});
      wait(w, {.sem = ready});
#if defined(AT_PAST_EXTENT)
      const Offsets rows{.values = ROWS, .at = Dims(t + 2)};
#elif defined(NO_AT)
      const Offsets rows{.values = ROWS};
#elif defined(FROM_ROW)
      const Offsets rows{.values = ROWS, .at = Dims(t), .from = Dims(1, 0)};
#else
      const Offsets rows{.values = ROWS, .at = Dims(t)};
#endif
      load(w, {.src = {.ptr = 0, .type = f32, .offset = 0, .dims = {8, 16}, .offsets = rows}, .sem = ready});
      wait(w, {.sem = ready});
      compute(w, {.node = STEP});
      store(w, {.dst = {.ptr = 2, .type = f32, .offset = t * 128, .dims = {8, 16}, .strides = {16, 1}}});
    }
    load(w, {.src = {.ptr = 3, .type = i32, .offset = 16, .dims = {4, 8}, .strides = {8, 1}}, .sem = ready});
    wait(w, {.sem = ready});
    load(w, {.src = {.ptr = 1, .type = f32, .offset = 0, .dims = {4, 8}, .offsets = Offsets{.values = ELEMS}},
             .sem = ready});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP});
    store(w, {.dst = {.ptr = 2, .type = f32, .offset = 256, .dims = {8, 16}, .strides = {16, 1}}});
  }
};
