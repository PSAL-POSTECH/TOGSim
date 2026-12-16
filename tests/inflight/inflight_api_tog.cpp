#include "togsim.hpp"
using namespace togsim;

struct InflightApi : Tog<InflightApi> {
  static constexpr Buf X{.id = 1};
  static constexpr std::array buffers{X};
  static constexpr Node STEP{.id = 0, .count = 1};

  void entry(Kernel& k) const {
    inflight(k, 3);
    for (int64_t i = 0; i < 4; i++) dispatch<&InflightApi::body>(k, {.spad = 256});
  }

  void body(Item& w) const { compute(w, {.node = STEP, .writes = {X}}); }
};
