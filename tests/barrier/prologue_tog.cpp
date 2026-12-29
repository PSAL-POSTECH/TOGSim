// A prologue and two programs. The prologue is -DPROLOGUE, statements over `w` and the semaphore `s`, then a full wait
// on `s` when it loaded or transferred any; -DBARRIER puts a barrier behind it. Each program is one compute of tile 0.
#include "togsim.hpp"
using namespace togsim;

struct Prologue : Tog<Prologue> {
  void prologue(Item& w) const {
    Semaphore s = semaphore(w);
    PROLOGUE;
  }
  void program(Item& w) const { compute(w, {.node = {.id = 0, .count = 1}}); }
  void entry(Kernel& k) const {
    dispatch<&Prologue::prologue>(k, {.spad = 0});
#ifdef BARRIER
    barrier(k);
#endif
    for (int i = 0; i < 2; ++i) dispatch<&Prologue::program>(k, {.spad = 0});
  }
};
