#pragma once
// togsim.hpp -- the TOGSim API, of TOGSim's one version (togsim_runtime.h): a TOG as one C++20 struct over the C ABI,
// every call with one struct of named arguments (docs/tog-api.md). A rule broken at run time prints "togsim.hpp: ..."
// and exits 1; one broken in a constant expression fails to compile.

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "togsim_runtime.h"

namespace togsim {
inline constexpr int API_MAJOR = TOGSIM_VERSION_MAJOR, API_MINOR = TOGSIM_VERSION_MINOR, API_PATCH = TOGSIM_VERSION_PATCH;
inline constexpr char API_VERSION[] = TOGSIM_VERSION_STRING;
inline constexpr int32_t VERSION = TOGSIM_VERSION;
inline constexpr int32_t MAX_BUFFERS = 1024;
inline constexpr int32_t MAX_RUNTIME_ATTRIBUTES = TOGSIM_MAX_RUNTIME_ATTRIBUTES;
inline constexpr int32_t MAX_ATTRIBUTE_RANK = TOGSIM_MAX_ATTRIBUTE_RANK;
}  // namespace togsim

// The ABI's attribute table, filled from the TOG's attributes when the .so is loaded. Protected: TOGs load
// RTLD_GLOBAL, and this .so's writes must land in its own table.
extern "C" {
__attribute__((visibility("protected"))) int32_t togsim_runtime_attribute_count = 0;
__attribute__((visibility("protected"))) int32_t togsim_runtime_attribute_rank[togsim::MAX_RUNTIME_ATTRIBUTES] = {};
}

namespace togsim {
namespace {

[[noreturn]] inline void fail_(const char* what) {
  std::fprintf(stderr, "togsim.hpp: %s\n", what);
  std::exit(1);
}

// fail_ with a printf-formatted message.
[[noreturn]] __attribute__((format(printf, 1, 2))) inline void failf_(const char* format, ...) {
  std::fprintf(stderr, "togsim.hpp: ");
  va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  std::fprintf(stderr, "\n");
  std::exit(1);
}

// An element type; f32(TM, TK) is the bytes of a TM x TK tile of it. `kind` tells f16 from bf16 and i32 from f32,
// the ABI sees only `bits`.
struct Elem {
  int32_t bits;
  int32_t kind;
  template <class... D>
  constexpr int64_t operator()(D... extents) const {
    return ((int64_t)extents * ... * int64_t{1}) * bits / 8;
  }
};
constexpr Elem u8{8, 0}, i8{8, 1}, i16{16, 2}, f16{16, 3}, bf16{16, 4}, i32{32, 5}, f32{32, 6}, i64{64, 7}, f64{64, 8};

// A buffer: an id that names what a call fills, drains, reads or writes; TOGSim checks that a loaded buffer is read
// only after a full wait on its load's semaphore. It has no size: a work-item's spad is its dispatch's `.spad`.
struct Buf {
  int64_t id;
};

// One to four extents or strides: {tm, tk}, or Dims(tm, tk).
struct Dims {
  int64_t v[4]{};
  int32_t n = 0;
  constexpr Dims() = default;
  constexpr Dims(std::initializer_list<int64_t> l) {
    if (l.size() < 1 || l.size() > 4) fail_("one to four dims");
    for (int64_t x : l) v[n++] = x;
  }
  template <class... D, class = std::enable_if_t<(sizeof...(D) >= 1 && (std::is_integral_v<D> && ...))>>
  constexpr explicit Dims(D... d) : Dims({(int64_t)d...}) {}
};

// A runtime attribute: an int64 value or array the functional run recorded for each work-item, by `id`; `rank` 0 is a
// scalar. Its extents are the record's, not the declaration's.
struct Attribute {
  int32_t id;
  int32_t rank;
};

// The positions of an indirect DMA (a gather from Load.src, a scatter to Store.dst), one per tile element: `values`
// is recorded by the functional run, and its row `at` (leading coordinates, e.g. Dims(j) for the j-th call of a loop)
// holds a box of extents E (its last dims.n extents, each at least the tile's dim): element i of the tile takes the
// box's entry e_E(i) = sum_k i_k * prod_{j>k} E_j, so a tile smaller than the box (a loop's short tail) takes its
// leading corner. `index` is the spad buffer holding the index
// those positions were made from: the DMA reads it, so a load that fills it needs a full wait before this DMA.
struct Offsets {
  // A Buf with no default: an Offsets without `.index` does not compile.
  struct Index {
    Buf buf;
    constexpr Index(Buf b) : buf(b) {}
  };
  Index index;
  Attribute values;
  Dims at = Dims();
};

// What a DMA moves: `dims` elements of kernel argument `ptr` (its line of tog_tensor_bytes.txt), of type `type`, from
// `offset` elements into it. Exactly one of the two places them: `strides` (dense, one per dim: element i at
// offset + sum_k strides_k * i_k) or `offsets` (indirect: element i at offset + V[at, e_E(i)], V the record of
// `offsets->values`, E its last dims.n extents and e_E(i) i's row-major number over E).
struct Desc {
  int32_t ptr;
  Elem type;
  int64_t offset;
  Dims dims;
  Dims strides = Dims();
  std::optional<Offsets> offsets = {};
};

// Compute node `id` of `count`: the tile id gem5 names its samples with, and how many there are. A compute takes
// the row `id + count * variant` of the cycle and unit tables.
struct Node {
  uint64_t id;
  uint64_t count;
};

// What is left of a `tile`-long step at `at` on an axis `dim` long.
struct Extent {
  int64_t dim;
  int64_t at;
  int64_t tile;
};
constexpr int64_t extent(const Extent& e) { return e.tile < e.dim - e.at ? e.tile : e.dim - e.at; }

// The variant bit of axis `axis`: set when a step of `extent` is short of its `tile`.
struct ShortAxis {
  int32_t axis;
  int64_t extent;
  int64_t tile;
};
constexpr int64_t short_axis(const ShortAxis& s) { return s.extent < s.tile ? (int64_t)1 << s.axis : 0; }

constexpr int32_t SEMAPHORES = 64;
uint64_t items_ = 0;
struct Ops_;

// A semaphore made by semaphore(w): a byte counter of its Item, which its loads add to and its waits take from. It
// has no default: a load without `.sem` does not compile.
class Semaphore {
 private:
  friend class Item;
  friend struct Ops_;
  constexpr Semaphore(int32_t slot, uint64_t item) : slot_(slot), item_(item) {}
  int32_t slot_;
  uint64_t item_;
};

// One run of a work-item, serial 1, 2, ... in construction order, and its semaphores, ABI sem ids 1, 2, ... in
// creation order, each with the bytes its loads added and its waits did not consume.
class Item {
 public:
  Item(const Item&) = delete;
  Item& operator=(const Item&) = delete;

 private:
  friend struct Ops_;
  explicit Item(EmitCtx* c) : c_(c), serial_(++items_) {}
  Semaphore make_() {
    if (made_ == SEMAPHORES) fail_("more than 64 semaphores in one work-item");
    return Semaphore(made_++, serial_);
  }
  void check_(Semaphore s) const {
    if (s.item_ != serial_)
      fail_("a semaphore this work-item did not make with semaphore()");
  }
  void add_(Semaphore s, int64_t bytes) {
    check_(s);
    held_[s.slot_] += bytes;
  }
  int64_t held_by_(Semaphore s) const {
    check_(s);
    return held_[s.slot_];
  }
  void consume_(Semaphore s, int64_t bytes) {
    check_(s);
    held_[s.slot_] -= bytes;
  }
  EmitCtx* c_;
  uint64_t serial_;
  int32_t made_ = 0;
  int64_t held_[SEMAPHORES]{};
};

// The kernel scope: its shape and how it keys its dispatches (counted 0, 1, ... or each given).
class Kernel {
 public:
  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;

 private:
  friend struct Ops_;
  Kernel(EmitCtx* c, const int64_t* shape, int32_t n) : c_(c), shape_(shape), n_(n) {}
  EmitCtx* c_;
  const int64_t* shape_;
  int32_t n_;
  int64_t next_ = 0;
  int32_t keyed_ = -1;
};

// The few places that reach the ABI context of an Item or a Kernel.
struct Ops_ {
  static EmitCtx* ctx(Item& w) { return w.c_; }
  static Semaphore make(Item& w) { return w.make_(); }
  static void add(Item& w, Semaphore s, int64_t bytes) { w.add_(s, bytes); }
  static int64_t held(const Item& w, Semaphore s) { return w.held_by_(s); }
  static void consume(Item& w, Semaphore s, int64_t bytes) { w.consume_(s, bytes); }
  static uint64_t id(Semaphore s) { return (uint64_t)s.slot_ + 1; }
  static EmitCtx* ctx(Kernel& k) { return k.c_; }
  static int32_t n_shape(const Kernel& k) { return k.n_; }
  static int64_t shape(const Kernel& k, int32_t i) { return k.shape_[i]; }
  static int64_t key(Kernel& k, bool keyed, int64_t given) {
    if (!keyed && togsim_runtime_attribute_count > 0) fail_("a TOG with runtime attributes dispatches without .key");
    if (k.keyed_ == (keyed ? 0 : 1)) fail_("a kernel mixes dispatches with and without .key");
    k.keyed_ = keyed ? 1 : 0;
    return keyed ? given : k.next_++;
  }
  template <class F>
  static void run_item(EmitCtx* c, F&& f) {
    Item w(c);
    f(w);
  }
  template <class F>
  static void run_kernel(EmitCtx* c, const int64_t* shape, int32_t n, F&& f) {
    Kernel k(c, shape, n);
    f(k);
  }
};

inline std::vector<int64_t> ids_(const std::vector<Buf>& bufs) {
  std::vector<int64_t> ids;
  for (const Buf& b : bufs) {
    if (b.id < 0 || b.id >= MAX_BUFFERS) fail_("a buffer id outside 0..1023");
    ids.push_back(b.id);
  }
  return ids;
}

inline int64_t elements_(const Dims& d) {
  int64_t e = 1;
  for (int32_t i = 0; i < d.n; ++i) e *= d.v[i];
  return e;
}

// `n` extents as text: "[2, 4]".
inline std::string list_(const int64_t* v, int32_t n) {
  std::string out = "[";
  for (int32_t i = 0; i < n; ++i) out += (i ? ", " : "") + std::to_string(v[i]);
  return out + "]";
}

// The record of `a` for the work-item `w` runs as: its values; *extents gets its extents. `a` must be declared as is.
inline const int64_t* record_(Item& w, const Attribute& a, const int64_t** extents) {
  if (a.id < 0 || a.id >= togsim_runtime_attribute_count || togsim_runtime_attribute_rank[a.id] != a.rank)
    failf_("runtime attribute %d is not declared", (int)a.id);
  int32_t rank = -1;
  return togsim_runtime_attribute(Ops_::ctx(w), a.id, &rank, extents);
}

// The value of scalar attribute `a` (rank 0) for this work-item.
inline int64_t scalar(Item& w, const Attribute& a) {
  if (a.rank != 0) failf_("scalar(w, a) of attribute %d of rank %d", (int)a.id, (int)a.rank);
  const int64_t* extents = nullptr;
  return record_(w, a, &extents)[0];
}

// Element `i...` (one index per rank) of array attribute `a` for this work-item, each index within its extent.
template <class... I>
  requires(std::is_integral_v<I> && ...)
int64_t element(Item& w, const Attribute& a, I... i) {
  const int64_t at[sizeof...(I) + 1] = {(int64_t)i..., 0};
  if ((int32_t)sizeof...(I) != a.rank)
    failf_("element(w, a, i...) of attribute %d: %d indices for rank %d", (int)a.id, (int)sizeof...(I), (int)a.rank);
  const int64_t* extents = nullptr;
  const int64_t* values = record_(w, a, &extents);
  int64_t linear = 0;
  for (int32_t d = 0; d < a.rank; ++d) {
    if (at[d] < 0 || at[d] >= extents[d])
      failf_("element(w, a, i...) of attribute %d: index %lld on dim %d outside its extent %lld", (int)a.id,
             (long long)at[d], (int)d, (long long)extents[d]);
    linear = linear * extents[d] + at[d];
  }
  return values[linear];
}

// Extent `d` of array attribute `a` as this work-item's record has it.
inline int64_t extent(Item& w, const Attribute& a, int64_t d) {
  if (d < 0 || d >= a.rank)
    failf_("extent(w, a, d) of attribute %d: dim %lld outside rank %d", (int)a.id, (long long)d, (int)a.rank);
  const int64_t* extents = nullptr;
  record_(w, a, &extents);
  return extents[d];
}

// The position of each element of `d`'s tile, row-major over `dims`: entry e_E(i) of the row `at` of its offsets'
// record. The record is of rank at.n + dims.n, `at` within its leading extents and its trailing extents E at least
// the tile's dims (1 <= dims_k <= E_k).
inline std::vector<int64_t> positions_(Item& w, const Desc& d) {
  const Offsets& o = *d.offsets;
  const int32_t id = o.values.id;
  const int64_t* extents = nullptr;
  const int64_t* values = record_(w, o.values, &extents);
  if (o.at.n + d.dims.n != o.values.rank)
    failf_("offsets on attribute %d of rank %d: %d indices at and a %d-dim tile", (int)id, (int)o.values.rank,
           (int)o.at.n, (int)d.dims.n);
  const std::string at = list_(o.at.v, o.at.n);
  int64_t row = 0;
  for (int32_t k = 0; k < o.at.n; ++k) {
    if (o.at.v[k] < 0 || o.at.v[k] >= extents[k])
      failf_("offsets on attribute %d at %s: index %lld on dim %d outside its extent %lld", (int)id, at.c_str(),
             (long long)o.at.v[k], (int)k, (long long)extents[k]);
    row = row * extents[k] + o.at.v[k];
  }
  const int64_t* box = extents + o.at.n;
  for (int32_t k = 0; k < d.dims.n; ++k) {
    if (d.dims.v[k] < 1)
      failf_("offsets on attribute %d of a %s tile: a dim of 0 or less", (int)id, list_(d.dims.v, d.dims.n).c_str());
    if (d.dims.v[k] > box[k])
      failf_("offsets on attribute %d at %s: its row holds %s positions, fewer than a %s tile on dim %d", (int)id,
             at.c_str(), list_(box, d.dims.n).c_str(), list_(d.dims.v, d.dims.n).c_str(), (int)k);
  }
  int64_t box_n = 1;
  for (int32_t k = 0; k < d.dims.n; ++k) box_n *= box[k];
  const int64_t* first = values + row * box_n;
  std::vector<int64_t> positions;
  positions.reserve(elements_(d.dims));
  int64_t i[4] = {};
  for (int64_t e = 0, n = elements_(d.dims); e < n; ++e) {
    int64_t at_box = 0;
    for (int32_t k = 0; k < d.dims.n; ++k) at_box = at_box * box[k] + i[k];
    positions.push_back(first[at_box]);
    for (int32_t k = d.dims.n - 1; k >= 0 && ++i[k] == d.dims.v[k]; --k) i[k] = 0;
  }
  return positions;
}

inline void dma_(Item& w, int32_t dir, const Desc& at, uint64_t sem, Buf buf) {
  const int64_t id = ids_({buf})[0];
  if (at.dims.n < 1) fail_("a DMA with no dims");
  if (at.offsets && at.strides.n != 0) fail_("a DMA gives both strides and offsets");
  if (!at.offsets && at.strides.n == 0) fail_("a DMA gives neither strides nor offsets");
  if (!at.offsets && at.strides.n != at.dims.n) fail_("a DMA gives another count of strides than of dims");
  if (at.type.bits < 8 || at.type.bits % 8) fail_("a DMA's descriptor has no byte-sized element type");
  if (!at.offsets) {
    togsim_dma(Ops_::ctx(w), dir, at.ptr, (uint64_t)at.offset, at.dims.n, at.dims.v, at.strides.v, at.type.bits,
               sem, id, nullptr, 0, -1);
    return;
  }
  // Indirect: every stride 0, each element's position its offset past `offset`.
  const int64_t index = ids_({at.offsets->index.buf})[0];
  const std::vector<int64_t> positions = positions_(w, at);
  const int64_t zeros[4] = {};
  togsim_dma(Ops_::ctx(w), dir, at.ptr, (uint64_t)at.offset, at.dims.n, at.dims.v, zeros, at.type.bits, sem, id,
             positions.data(), (int64_t)positions.size(), index);
}

// A new semaphore, at 0: load(w, {..., .sem = s}) adds its bytes to it, wait(w, {.sem = s}) waits for them.
inline Semaphore semaphore(Item& w) { return Ops_::make(w); }

// DRAM -> spad: `src` into `dst`, adding togsim_bytes(its elements, its type's bits) to `sem` as its data arrives. It
// issues in call order and does not hold the work-item: the next call issues while its data is on the way. A full
// wait on `sem` holds the work-item until its data has arrived, and `dst` is read only after one.
struct Load {
  Desc src;
  Buf dst;
  Semaphore sem;
};
inline void load(Item& w, const Load& l) {
  Ops_::add(w, l.sem, togsim_bytes(elements_(l.src.dims), l.src.type.bits));
  dma_(w, TOGSIM_DMA_LOAD, l.src, Ops_::id(l.sem), l.dst);
}

// spad -> DRAM: `src` into `dst`. It issues in call order and does not hold the work-item: a compute before it that
// wrote `src` has finished, as every compute holds the work-item until it finishes.
struct Store {
  Buf src;
  Desc dst;
};
inline void store(Item& w, const Store& s) { dma_(w, TOGSIM_DMA_STORE, s.dst, 0, s.src); }

// Holds the work-item's next call until `sem` counts `bytes`, then takes `consume` from it. `bytes` defaults to every
// byte loaded on `sem` and not yet consumed (the full wait, which a read of the loaded buffers needs), `consume` to
// `bytes`; later loads may add to `sem` again.
struct Wait {
  Semaphore sem;
  std::optional<int64_t> bytes = std::nullopt;
  std::optional<int64_t> consume = std::nullopt;
};
inline void wait(Item& w, const Wait& x) {
  const int64_t bytes = x.bytes.value_or(Ops_::held(w, x.sem));
  const int64_t consume = x.consume.value_or(bytes);
  Ops_::consume(w, x.sem, consume);
  togsim_memory_barrier(Ops_::ctx(w), Ops_::id(x.sem), bytes, consume);
}

struct CoreSem {
  uint64_t id;
};

struct Send {
  std::optional<Buf> src;
  int64_t bytes;
  std::vector<int32_t> to;
  CoreSem at;
  Semaphore sem;
};
inline void send(Item& w, const Send& s) {
  if (s.bytes < 1) fail_("a send of less than 1 byte");
  if (s.to.empty()) fail_("a send to no core");
  Ops_::add(w, s.sem, s.bytes * (int64_t)s.to.size());
  togsim_send(Ops_::ctx(w), s.to.data(), (int32_t)s.to.size(), s.bytes, s.src ? ids_({*s.src})[0] : -1, s.at.id,
              Ops_::id(s.sem));
}

struct Recv {
  CoreSem sem;
  int64_t bytes;
  std::optional<int64_t> consume = std::nullopt;
  std::vector<Buf> into = {};
};
inline void recv(Item& w, const Recv& x) {
  const std::vector<int64_t> into = ids_(x.into);
  togsim_recv(Ops_::ctx(w), x.sem.id, x.bytes, x.consume.value_or(x.bytes), into.data(), (int32_t)into.size());
}

// A compute of `node` at row `node.id + node.count * variant` of the cycle and unit tables (a short last tile, or
// one of gem5's calls); it reads `reads` and writes `writes`. It holds its work-item until it finishes: the next call
// issues after its cycles. Another work-item's calls go on meanwhile, and its computes wait for this one.
struct Compute {
  Node node;
  int64_t variant = 0;
  std::vector<Buf> reads = {};
  std::vector<Buf> writes = {};
};
inline void compute(Item& w, const Compute& c) {
  if (c.node.id >= c.node.count) fail_("a Node whose id is not below its count");
  if (c.variant < 0) fail_("a negative variant");
  const uint64_t row = c.node.id + (uint64_t)c.variant * c.node.count;
  const std::vector<int64_t> reads = ids_(c.reads), writes = ids_(c.writes);
  togsim_compute(Ops_::ctx(w), row, 0, 0, nullptr, reads.empty() ? nullptr : reads.data(), (int32_t)reads.size(),
                 writes.empty() ? nullptr : writes.data(), (int32_t)writes.size());
}

// The kernel's shape: tog_shape_args.txt's N values, else `example`. The first `extents` (default all) must be at least
// 1, the rest at least 0.
template <int N>
struct ShapeOf {
  const char* kernel;
  const char* names;
  std::array<int64_t, N> example;
  int32_t extents = N;
};
template <int N>
std::array<int64_t, N> shape(const Kernel& k, const ShapeOf<N>& s) {
  const int32_t given = Ops_::n_shape(k);
  if (given != 0 && given != N) {
    std::fprintf(stderr, "kernel %s: it takes %d shape arguments (%s), tog_shape_args.txt gives %d\n", s.kernel, (int)N,
                 s.names, (int)given);
    std::exit(1);
  }
  std::array<int64_t, N> r{};
  for (int32_t i = 0; i < N; ++i) {
    r[i] = given ? Ops_::shape(k, i) : s.example[i];
    const int64_t least = i < s.extents ? 1 : 0;
    if (r[i] < least) {
      std::fprintf(stderr, "kernel %s: shape argument %d of (%s) is %lld, it must be at least %d\n", s.kernel, (int)i,
                   s.names, (long long)r[i], (int)least);
      std::exit(1);
    }
  }
  return r;
}

// A work-item function: a const member of a TOG struct taking its arguments by const&, or a free function
// (generated code) taking them by value; the arguments are a struct of int64_t fields.
template <class F>
struct work_fn_;
template <class K>
struct work_fn_<void (K::*)(Item&) const> {
  using owner = K;
  using args = void;
};
template <class K, class A>
struct work_fn_<void (K::*)(Item&, const A&) const> {
  using owner = K;
  using args = A;
};
template <>
struct work_fn_<void (*)(Item&)> {
  using owner = void;
  using args = void;
};
template <class A>
struct work_fn_<void (*)(Item&, A)> {
  using owner = void;
  using args = A;
};
template <auto F>
using args_of_ = typename work_fn_<decltype(F)>::args;

template <class A>
constexpr bool int64_fields_() {
  return std::is_aggregate_v<A> && std::is_trivially_copyable_v<A> && sizeof(A) % sizeof(int64_t) == 0 &&
         alignof(A) == alignof(int64_t);
}

template <auto F>
void work_item_(EmitCtx* c, int64_t* iv, int32_t n) {
  using W = work_fn_<decltype(F)>;
  Ops_::run_item(c, [&](Item& w) {
    if constexpr (std::is_void_v<typename W::args>) {
      if (n != 0) fail_("a work-item without arguments was dispatched with some");
      if constexpr (std::is_void_v<typename W::owner>) F(w);
      else (typename W::owner{}.*F)(w);
    } else {
      using A = typename W::args;
      if (n != (int32_t)(sizeof(A) / sizeof(int64_t))) fail_("a work-item was dispatched with other arguments");
      A a;
      std::memcpy(&a, iv, sizeof(A));
      if constexpr (std::is_void_v<typename W::owner>) F(w, a);
      else (typename W::owner{}.*F)(w, a);
    }
  });
}

template <auto F, class A>
void dispatch_(Kernel& k, const A* args, bool keyed, int64_t key, int64_t spad, int32_t core = -1) {
  if (spad < 0) fail_("a dispatch with a negative .spad");
  int64_t packed[sizeof(A) / sizeof(int64_t) + 1] = {};
  if (args) std::memcpy(packed, args, sizeof(A));
  const int32_t n = args ? (int32_t)(sizeof(A) / sizeof(int64_t)) : 0;
  if (core < 0)
    togsim_dispatch(Ops_::ctx(k), work_item_<F>, args ? packed : nullptr, n, Ops_::key(k, keyed, key), spad);
  else
    togsim_dispatch_on(Ops_::ctx(k), core, work_item_<F>, args ? packed : nullptr, n, Ops_::key(k, keyed, key), spad);
}

// A dispatch's key and its `.spad`, the most bytes per lane its work-item holds in the spad at once. Neither has a
// default: a dispatch that leaves one out does not compile.
struct Key {
  int64_t value;
  constexpr Key(int64_t v) : value(v) {}
};
struct Spad {
  int64_t bytes_per_lane;
  constexpr Spad(int64_t b) : bytes_per_lane(b) {}
};

// A dispatch under the kernel's next key, 0, 1, ...: {.spad = N, .args = Args{...}}, or {.spad = N} with no args.
template <class A>
struct Counted {
  Spad spad;
  A args;
};
template <>
struct Counted<void> {
  Spad spad;
};

// A dispatch that names its own key (its program's key, under which its attributes are recorded):
// {.key = key, .spad = N, .args = Args{...}}. A TOG with runtime attributes dispatches only so.
template <class A>
struct Keyed {
  Key key;
  Spad spad;
  A args;
};
template <>
struct Keyed<void> {
  Key key;
  Spad spad;
};

// The bytes per lane of `bytes` spread over `lanes` lanes, rounded up.
constexpr int64_t per_lane(int64_t bytes, int64_t lanes) { return (bytes + lanes - 1) / lanes; }

// Runs one work-item, F with `d.args` (a struct of int64_t fields) or none, under the kernel's next key.
template <auto F>
void dispatch(Kernel& k, const Counted<args_of_<F>>& d) {
  if constexpr (std::is_void_v<args_of_<F>>) {
    dispatch_<F, int64_t>(k, nullptr, false, 0, d.spad.bytes_per_lane);
  } else {
    static_assert(int64_fields_<args_of_<F>>(), "a work-item's arguments are a struct of int64_t fields");
    dispatch_<F, args_of_<F>>(k, &d.args, false, 0, d.spad.bytes_per_lane);
  }
}

template <auto F>
void dispatch(Kernel& k, int32_t core, const Counted<args_of_<F>>& d) {
  if (core < 0) fail_("a dispatch on a negative core");
  if constexpr (std::is_void_v<args_of_<F>>) {
    dispatch_<F, int64_t>(k, nullptr, false, 0, d.spad.bytes_per_lane, core);
  } else {
    static_assert(int64_fields_<args_of_<F>>(), "a work-item's arguments are a struct of int64_t fields");
    dispatch_<F, args_of_<F>>(k, &d.args, false, 0, d.spad.bytes_per_lane, core);
  }
}

// Runs one work-item under `d.key`.
template <auto F>
void dispatch(Kernel& k, const Keyed<args_of_<F>>& d) {
  if constexpr (std::is_void_v<args_of_<F>>) {
    dispatch_<F, int64_t>(k, nullptr, true, d.key.value, d.spad.bytes_per_lane);
  } else {
    static_assert(int64_fields_<args_of_<F>>(), "a work-item's arguments are a struct of int64_t fields");
    dispatch_<F, args_of_<F>>(k, &d.args, true, d.key.value, d.spad.bytes_per_lane);
  }
}

inline void inflight(Kernel& k, int32_t n) { togsim_inflight(Ops_::ctx(k), n); }
inline int32_t cores(Kernel& k) { return togsim_cores(Ops_::ctx(k)); }
inline int32_t cores(Item& w) { return togsim_cores(Ops_::ctx(w)); }

template <auto F>
void dispatch(Kernel& k, int32_t core, const Keyed<args_of_<F>>& d) {
  if (core < 0) fail_("a dispatch on a negative core");
  if constexpr (std::is_void_v<args_of_<F>>) {
    dispatch_<F, int64_t>(k, nullptr, true, d.key.value, d.spad.bytes_per_lane, core);
  } else {
    static_assert(int64_fields_<args_of_<F>>(), "a work-item's arguments are a struct of int64_t fields");
    dispatch_<F, args_of_<F>>(k, &d.args, true, d.key.value, d.spad.bytes_per_lane, core);
  }
}

using EntryFn_ = void (*)(EmitCtx*, int64_t*, int32_t);
EntryFn_ entry_ = nullptr;

// A TOG's buffer list: ids from 0 below MAX_BUFFERS, each once.
constexpr bool buffers_ok_(const Buf* bufs, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (bufs[i].id < 0 || bufs[i].id >= MAX_BUFFERS) fail_("a buffer id outside 0..1023");
    for (std::size_t j = 0; j < i; ++j)
      if (bufs[j].id == bufs[i].id) fail_("two buffers with one id");
  }
  return true;
}

// A TOG's attribute list: ids exactly 0..n-1, each once, of rank 0 to MAX_ATTRIBUTE_RANK.
constexpr bool attributes_ok_(const Attribute* attrs, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (attrs[i].id < 0 || attrs[i].id >= MAX_RUNTIME_ATTRIBUTES) fail_("an attribute id outside 0..63");
    if (attrs[i].rank < 0 || attrs[i].rank > MAX_ATTRIBUTE_RANK) fail_("an attribute of rank outside 0..8");
    if ((std::size_t)attrs[i].id >= n) fail_("attribute ids are not 0..n-1 once each");
    for (std::size_t j = 0; j < i; ++j)
      if (attrs[j].id == attrs[i].id) fail_("attribute ids are not 0..n-1 once each");
  }
  return true;
}

inline bool register_(EntryFn_ entry, const Attribute* attrs, std::size_t m) {
  if (entry_) fail_("two TOGs registered in one .so");
  entry_ = entry;
  for (std::size_t i = 0; i < m; ++i) togsim_runtime_attribute_rank[attrs[i].id] = attrs[i].rank;
  togsim_runtime_attribute_count = (int32_t)m;
  return true;
}

template <void (*Entry)(Kernel&)>
void run_free_entry_(EmitCtx* c, int64_t* shape, int32_t n) {
  Ops_::run_kernel(c, shape, n, [](Kernel& k) { Entry(k); });
}

// For generated code, which has no base classes: static const bool tog = register_tog<entry>({Buf{...}, ...}), and
// register_tog<entry>({Buf{...}, ...}, {Attribute{...}, ...}) for a TOG that reads runtime attributes.
template <void (*Entry)(Kernel&)>
bool register_tog(std::initializer_list<Buf> bufs, std::initializer_list<Attribute> attrs = {}) {
  buffers_ok_(bufs.begin(), bufs.size());
  attributes_ok_(attrs.begin(), attrs.size());
  return register_(run_free_entry_<Entry>, attrs.begin(), attrs.size());
}

template <class T>
void run_struct_entry_(EmitCtx* c, int64_t* shape, int32_t n) {
  Ops_::run_kernel(c, shape, n, [](Kernel& k) { T{}.entry(k); });
}

// A TOG struct's `attributes`: none when it has no such member.
template <class T>
constexpr std::array<Attribute, 0> no_attributes_{};
template <class T>
constexpr const auto& attributes_of_() {
  if constexpr (requires { T::attributes; }) return T::attributes;
  else return no_attributes_<T>;
}

template <class T>
bool register_struct_() {
  static_assert(std::is_same_v<decltype(&T::entry), void (T::*)(Kernel&) const>,
                "a TOG struct has a member void entry(togsim::Kernel&) const");
  static_assert(buffers_ok_(T::buffers.data(), T::buffers.size()), "the TOG struct's buffers");
  constexpr const auto& attrs = attributes_of_<T>();
  static_assert(attributes_ok_(attrs.data(), attrs.size()), "the TOG struct's attributes");
  return register_(run_struct_entry_<T>, attrs.data(), attrs.size());
}

// Derive the TOG's struct from Tog<itself>: loading the .so registers its entry, checks its buffers' ids and fills
// the attribute table from its optional `attributes`. One TOG per .so, in one .cpp: the header
// defines the ABI's symbols.
template <class T>
struct Tog {
 private:
  static inline const bool registered_ = register_struct_<T>();
  template <const bool&>
  struct use_ {};
  using registered_use_ = use_<registered_>;
};

}  // namespace
}  // namespace togsim

// The ABI's entry point: the registered TOG's entry.
extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  if (!togsim::entry_) togsim::fail_("no TOG registered: derive the TOG's struct from togsim::Tog<itself>");
  togsim::entry_(ctx, shape_args, n_shape_args);
}
