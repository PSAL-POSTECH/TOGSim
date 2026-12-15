// One work-item (key 0): two trips of an 8 x 16 f32 row gather of tensor 0, element (r, c) of trip t at the position
// ROWS[t][r][c] (the trip as `at`), then a 4 x 8 f32 element gather of tensor 1, element (i, j) at ELEMS[i][j], each
// computed and stored densely to tensor 2. Each gather's index is an i32 tile of tensor 3, loaded and fully waited
// before it. -D<BROKEN> as cases.py names; -DINDEX_BY_COMPUTE writes the row gathers' index with a compute instead.
#include "togsim.hpp"
using namespace togsim;

struct Gathers : Tog<Gathers> {
  static constexpr Buf ROWBUF{.id = 1}, ELEMBUF{.id = 2}, OUT{.id = 3}, ROWIDX{.id = 4}, ELEMIDX{.id = 5};
  static constexpr std::array buffers{ROWBUF, ELEMBUF, OUT, ROWIDX, ELEMIDX};
  static constexpr int64_t SPAD = per_lane(f32(8, 16) + f32(4, 8) + f32(8, 16) + i32(8) + i32(4, 8), 128);
  static constexpr Attribute ROWS{.id = 0, .rank = 3}, ELEMS{.id = 1, .rank = 2};
  static constexpr std::array attributes{ROWS, ELEMS};
  static constexpr Node STEP{.id = 0, .count = 1};

  void entry(Kernel& k) const { dispatch<&Gathers::tile>(k, {.key = 0, .spad = SPAD}); }

  void tile(Item& w) const {
    Semaphore ready = semaphore(w);
    for (int64_t t = 0; t < 2; ++t) {
#if defined(INDEX_BY_COMPUTE)
      compute(w, {.node = STEP, .writes = {ROWIDX}});
#else
      load(w, {.src = {.ptr = 3, .type = i32, .offset = 8 * t, .dims = {8}, .strides = {1}}, .dst = ROWIDX,
               .sem = ready});
#if !defined(NO_INDEX_WAIT)
      wait(w, {.sem = ready});
#endif
#endif
#if defined(AT_PAST_EXTENT)
      const Offsets rows{.index = ROWIDX, .values = ROWS, .at = Dims(t + 2)};
#elif defined(NO_AT)
      const Offsets rows{.index = ROWIDX, .values = ROWS};
#elif defined(NO_INDEX)
      const Offsets rows{.values = ROWS, .at = Dims(t)};
#elif defined(INDEX_IS_DST)
      const Offsets rows{.index = ROWBUF, .values = ROWS, .at = Dims(t)};
#else
      const Offsets rows{.index = ROWIDX, .values = ROWS, .at = Dims(t)};
#endif
#if defined(STRIDES_AND_OFFSETS)
      load(w, {.src = {.ptr = 0, .type = f32, .offset = 0, .dims = {8, 16}, .strides = {16, 1}, .offsets = rows},
               .dst = ROWBUF, .sem = ready});
#elif defined(NEITHER)
      load(w, {.src = {.ptr = 0, .type = f32, .offset = 0, .dims = {8, 16}}, .dst = ROWBUF, .sem = ready});
#else
      load(w, {.src = {.ptr = 0, .type = f32, .offset = 0, .dims = {8, 16}, .offsets = rows}, .dst = ROWBUF,
               .sem = ready});
#endif
      wait(w, {.sem = ready});
      compute(w, {.node = STEP, .reads = {ROWBUF}, .writes = {OUT}});
      store(w, {.src = OUT, .dst = {.ptr = 2, .type = f32, .offset = t * 128, .dims = {8, 16}, .strides = {16, 1}}});
    }
    load(w, {.src = {.ptr = 3, .type = i32, .offset = 16, .dims = {4, 8}, .strides = {8, 1}}, .dst = ELEMIDX,
             .sem = ready});
    wait(w, {.sem = ready});
    load(w, {.src = {.ptr = 1, .type = f32, .offset = 0, .dims = {4, 8},
                     .offsets = Offsets{.index = ELEMIDX, .values = ELEMS}},
             .dst = ELEMBUF, .sem = ready});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP, .reads = {ELEMBUF}, .writes = {OUT}});
    store(w, {.src = OUT, .dst = {.ptr = 2, .type = f32, .offset = 256, .dims = {8, 16}, .strides = {16, 1}}});
  }
};
