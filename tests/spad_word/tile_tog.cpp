// One work-item that moves one tile of tensor 0: -DLOAD=1 a load and its wait, 0 a store. -DTILE is what its Desc says
// past the offset, -DELEM its element type.
#include "togsim.hpp"
using namespace togsim;

struct Tile : Tog<Tile> {
  void entry(Kernel& k) const { dispatch<&Tile::body>(k, {.spad = 0}); }
  void body(Item& w) const {
    const Desc tile{.ptr = 0, .type = ELEM, .offset = 0, TILE};
    if constexpr (LOAD) {
      const Semaphore s = semaphore(w);
      load(w, {.src = tile, .sem = s});
      wait(w, {.sem = s});
    } else {
      store(w, {.dst = tile});
    }
  }
};
