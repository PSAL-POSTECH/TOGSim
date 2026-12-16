// togsim_trace_bridge.cc -- see togsim_trace_bridge.h
#include "togsim_trace_bridge.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Tile.h"
#include "Instruction.h"

namespace {

// `ids` as text, each run of consecutive ids folded: "1, 3 to 5, 9".
template <class T>
std::string id_list(const std::set<T>& ids) {
  std::string out;
  for (auto it = ids.begin(); it != ids.end();) {
    auto last = it;
    for (auto next = std::next(it); next != ids.end() && *next == *last + 1; ++next) last = next;
    out += (out.empty() ? "" : ", ") + std::to_string(*it) + (last == it ? "" : " to " + std::to_string(*last));
    it = std::next(last);
  }
  return out;
}

// Log `line` at warn level unless this run already logged it: a kernel launched again repeats nothing.
void warn_once(const std::string& line) {
  static std::set<std::string> said;
  if (said.insert(line).second) spdlog::warn("{}", line);
}

// `uniq` is a per-DMA-record tag key, unique within its work-item, that names the DMA in the trace.
std::shared_ptr<Instruction> make_dma(const togsim::TraceRec& t, int64_t uniq) {
  Opcode op = (t.dir == 1) ? Opcode::MOVOUT : Opcode::MOVIN;
  std::vector<size_t> tile_size(t.dims.begin(), t.dims.end());
  std::vector<int> tile_stride(t.strides.begin(), t.strides.end());
  std::vector<int64_t> tag_idx{0};
  std::vector<int64_t> tag_stride{1};
  auto inst = std::make_shared<Instruction>(
      op, /*compute_cycle=*/0, /*dram_addr=*/t.addr,
      tile_size, tile_stride, (size_t)t.elem_bits, tag_idx, tag_stride,
      /*accum_tag_idx_list=*/std::vector<int64_t>{});
  inst->set_addr_bit(t.addr_bit);
  inst->set_element_offsets(t.element_offsets);
  inst->set_addr_name("tag" + std::to_string(uniq), uniq);
  inst->prepare_tag_key();
  return inst;
}

std::shared_ptr<Instruction> make_send(const togsim::TraceRec& t, int64_t uniq) {
  auto inst = std::make_shared<Instruction>(
      Opcode::SEND, 0, 0, std::vector<size_t>{(size_t)t.bytes}, std::vector<int>{1}, 8,
      std::vector<int64_t>{0}, std::vector<int64_t>{1}, std::vector<int64_t>{});
  inst->set_addr_name("tag" + std::to_string(uniq), uniq);
  inst->prepare_tag_key();
  return inst;
}

// A MEMORY_BAR on `sem`: it issues once `loads`, its semaphore's loads since the wait before it, have sent their
// requests, and lets its work-item go on once `sem` counts `bytes`, taking `consume` from it (Core::issue_head).
// Named after `named`: the first of `loads`, or the semaphore's last load when there is none.
std::shared_ptr<Instruction> make_mem_bar(const std::vector<std::shared_ptr<Instruction>>& loads, Instruction& named,
                                          std::shared_ptr<Semaphore> sem, int64_t bytes, int64_t consume) {
  auto bar = std::make_shared<Instruction>(
      Opcode::MEMORY_BAR, 0, 0,
      std::vector<size_t>{}, std::vector<int>{}, 0,
      std::vector<int64_t>{0}, std::vector<int64_t>{1},
      std::vector<int64_t>{});
  bar->set_addr_name(named.get_addr_name(), named.get_addr_id());
  bar->prepare_tag_key();
  for (const auto& load : loads) bar->add_waited_load(load);
  bar->set_semaphore(std::move(sem));
  bar->set_wait(bytes, consume);
  return bar;
}

// The cycle table's overlapping column is DEPRECATED (kept for the ABI): it reaches the trace log
// only. A core runs one compute at a time (Core::_computing), which no overlap shortens.
std::shared_ptr<Instruction> make_compute(const togsim::TraceRec& t) {
  auto inst = std::make_shared<Instruction>(
      Opcode::COMP, /*compute_cycle=*/(cycle_type)t.cycle,
      /*dram_addr=*/0, std::vector<size_t>{}, std::vector<int>{}, /*elem_bits=*/0,
      std::vector<int64_t>{}, std::vector<int64_t>{}, std::vector<int64_t>{});
  inst->set_overlapping_cycle((cycle_type)t.overlapping);
  inst->set_tile_id((int64_t)t.tile_id);
  return inst;
}

// All builder state for one kernel, driven one dispatch tile at a time. Owned by
// the TileGraph's tile source, so it survives between materializations. append() checks
// a call's reads against the semaphores, feed() the waits, flush() the semaphores at the work-item's end.
struct BuildState {
  int64_t unit_tile_base = 0;    // see tog_to_tilegraph
  const UnitTable* units = nullptr;
  togsim::LazyTog tog;
  size_t next = 0;               // next work-item to materialize
  size_t spad_per_lane = 0;      // what a lane's spad holds (0: no limit)
  std::shared_ptr<TileSubGraph> sg_out;   // the tile just built

  std::shared_ptr<TileSubGraph> sg;
  std::shared_ptr<Tile> tile;
  // A semaphore of the work-item being built, by sem id: the Core's byte counter its loads and waits share, and what
  // the checks of its waits and of the reads need (docs/tog-abi.md, Waits).
  struct Sem {
    std::shared_ptr<Semaphore> count = std::make_shared<Semaphore>();
    int64_t held = 0;                // bytes its loads add and its waits do not consume
    bool waited = false;             // a wait on it so far
    bool partial = false;            // a partial wait on it since its last full wait
    bool ever_partial = false;       // a partial wait on it at all
    std::set<int64_t> bufs;          // the buffers its loads fill
    std::vector<int64_t> unread;     // the buffers of its loads no full wait covers yet
    std::vector<std::shared_ptr<Instruction>> unsent;   // its loads since its last wait
    std::shared_ptr<Instruction> last;                  // its last load
  };
  std::map<uint64_t, Sem> sems;
  std::map<std::pair<int32_t, uint64_t>, std::shared_ptr<Semaphore>> core_sems;
  std::shared_ptr<Semaphore>& core_sem(int32_t core, uint64_t id) {
    auto& s = core_sems[{core, id}];
    if (!s) s = std::make_shared<Semaphore>();
    return s;
  }
  std::string so_path;
  int64_t next_tag = 0;
  int cur_tile_group = -1;
  std::string attribute_path;             // the functional run's runtime attribute records
  std::vector<std::shared_ptr<const TensorTiling>> tilings;   // per arg_id; empty = row-major
  size_t item = 0;

  static size_t rec_numel(const togsim::TraceRec& t) {
    size_t numel = 1;
    for (auto d : t.dims) numel *= (size_t)d;
    return numel;
  }

  // ---- index ----------------------------------------------------------------
  // Replay every work-item once. Refused: a dispatch whose spad is negative or more than a lane's spad holds, a DMA
  // with a dim of 0 or less (it would move nothing, and a wait on it would never finish), a compute whose tile id
  // the cycle table does not hold, or whose unit table rows exceed what a unit takes in the tile's cycles. Named and still run: tile ids without unit rows and stray arg_ids (a warning each).
  bool index(const char* so_path, const int64_t* shape_args, int32_t n_shape,
             const uint64_t* tensor_base, int32_t n_tensors,
             const int64_t* cyc, const int64_t* ovl, int32_t n_tiles,
             const int32_t* partition_cores, int32_t n_partition_cores) {
    using togsim::TraceRec;
    this->so_path = so_path;
    if (!tog.open(so_path, shape_args, n_shape, tensor_base, n_tensors,
                   cyc, ovl, n_tiles, partition_cores, n_partition_cores, attribute_path))
      return false;
    std::set<uint64_t> unitless, fitted;
    std::set<int64_t> stray_args;
    std::map<std::pair<int32_t, uint64_t>, int64_t> sent;
    std::map<std::pair<int32_t, uint64_t>, size_t> receiver;
    std::map<std::pair<int32_t, uint64_t>, std::vector<std::pair<int64_t, int64_t>>> recvs;
    const std::vector<int32_t> part(partition_cores, partition_cores + std::max(n_partition_cores, 0));
    auto local = [&](auto cores) {
      auto one = [&](int32_t c) { return (int32_t)(std::find(part.begin(), part.end(), c) - part.begin()); };
      if constexpr (std::is_same_v<decltype(cores), int32_t>) return one(cores);
      else {
        std::vector<int32_t> out;
        for (int32_t c : cores) out.push_back(one(c));
        return out;
      }
    };
    for (size_t i = 0; i < tog.num_items(); i++) {
      const int64_t spad = tog.item_spad(i);
      if (spad < 0)
        throw std::runtime_error(fmt::format("[TOGSim] TOG {}: work-item {} (key {}) states a negative spad, {} "
                                             "bytes per lane", so_path, i, tog.item_key(i), spad));
      if (spad_per_lane && (uint64_t)spad > spad_per_lane)
        throw std::runtime_error(fmt::format(
            "[TOGSim] TOG {}: work-item {} (key {}) states {} bytes per lane of spad, and a lane's spad holds {} "
            "(vpu_spad_size_kb_per_lane: {})", so_path, i, tog.item_key(i), spad, spad_per_lane, spad_per_lane / 1024));
      const int32_t inflight = tog.item_inflight(i);
      if (inflight && spad_per_lane && (uint64_t)inflight * (uint64_t)spad > spad_per_lane)
        throw std::runtime_error(fmt::format(
            "[TOGSim] TOG {}: work-item {} (key {}) states inflight {} and {} bytes per lane of spad, and a lane's "
            "spad holds {} (vpu_spad_size_kb_per_lane: {}): {} x {} bytes do not fit", so_path, i, tog.item_key(i),
            inflight, spad, spad_per_lane, spad_per_lane / 1024, inflight, spad));
      int64_t dma = 0;   // the work-item's DMAs, counted from 0 in call order
      const std::vector<TraceRec>& recs = tog.run_item(i);
      std::set<int64_t> into, received;
      for (const TraceRec& t : recs)
        if (t.kind == TraceRec::RECV) into.insert(t.write_bufs.begin(), t.write_bufs.end());
      bool talks = false;
      for (const TraceRec& t : recs) {
        for (int64_t b : t.read_bufs)
          if (into.count(b) && !received.count(b))
            throw std::runtime_error(fmt::format(
                "[TOGSim] TOG {}: work-item {} (key {}) reads buffer {} before the recv that fills it", so_path, i,
                tog.item_key(i), b));
        if (t.kind == TraceRec::DMA && std::any_of(t.dims.begin(), t.dims.end(), [](int64_t d) { return d <= 0; }))
          throw std::runtime_error(fmt::format(
              "[TOGSim] TOG {}: work-item {} (key {}) DMA {}, a {} of arg_id {}, has dims [{}]: a DMA moves at least "
              "one element on every dim", so_path, i, tog.item_key(i), dma, t.dir == 1 ? "store" : "load", t.arg_id,
              fmt::join(t.dims, ", ")));
        if (t.kind == TraceRec::DMA) dma++;
        if (t.kind == TraceRec::COMPUTE && t.tile_id >= tog.num_tile_ids())
          throw std::runtime_error(fmt::format(
              "[TOGSim] TOG {}: work-item {} (key {}) computes tile id {}, which the cycle table does "
              "not hold ({})", so_path, i, tog.item_key(i), t.tile_id,
              tog.num_tile_ids() ? fmt::format("it has {} tile ids, 0 to {}", tog.num_tile_ids(), tog.num_tile_ids() - 1)
                                 : std::string("it has no line")));
        if (t.kind == TraceRec::COMPUTE && units && !units->has_rows(unit_tile_base + (int64_t)t.tile_id))
          unitless.insert(t.tile_id);
        if (t.kind == TraceRec::COMPUTE && units && fitted.insert(t.tile_id).second) {
          const std::string over = units->overfull(unit_tile_base + (int64_t)t.tile_id, (uint64_t)t.cycle);
          if (!over.empty())
            throw std::runtime_error(fmt::format("[TOGSim] TOG {}: work-item {} (key {}) computes tile id {}, {}",
                                                 so_path, i, tog.item_key(i), t.tile_id, over));
        }
        if (t.kind == TraceRec::COMPUTE && t.compute_type != 0)
          throw std::runtime_error(fmt::format(
              "[TOGSim] TOG {}: work-item {} (key {}) computes tile id {} with compute_type {}: only 0 is accepted "
              "(1, 2 and 3 were the typed grouping, removed)", so_path, i, tog.item_key(i), t.tile_id,
              t.compute_type));
        if (t.kind == TraceRec::DMA && (t.arg_id < 0 || t.arg_id >= n_tensors)) stray_args.insert(t.arg_id);
        if (t.kind == TraceRec::SEND) {
          const std::set<int32_t> dst(t.dst_cores.begin(), t.dst_cores.end());
          if (t.bytes < 1 || dst.empty() || dst.size() != t.dst_cores.size())
            throw std::runtime_error(fmt::format(
                "[TOGSim] TOG {}: work-item {} (key {}) sends {} bytes to cores [{}]: a send moves 1 byte or more to "
                "distinct cores", so_path, i, tog.item_key(i), t.bytes, fmt::join(local(t.dst_cores), ", ")));
          for (int32_t d : dst) sent[{d, t.core_sem}] += t.bytes;
          talks = true;
        }
        if (t.kind == TraceRec::RECV) {
          if (t.bytes < 1 || t.consume < 0 || t.consume > t.bytes)
            throw std::runtime_error(fmt::format(
                "[TOGSim] TOG {}: work-item {} (key {}) recvs {} bytes of core sem {} and consumes {}: a recv waits "
                "for 1 byte or more and consumes 0 to what it waits for", so_path, i, tog.item_key(i), t.bytes,
                t.core_sem, t.consume));
          const auto at = std::make_pair(t.core, t.core_sem);
          const auto [first, fresh] = receiver.emplace(at, i);
          if (first->second != i)
            throw std::runtime_error(fmt::format(
                "[TOGSim] TOG {}: work-items {} and {} both recv core sem {} on core {}: one work-item of a kernel "
                "recvs a core sem", so_path, first->second, i, t.core_sem, local(t.core)));
          recvs[at].push_back({t.bytes, t.consume});
          received.insert(t.write_bufs.begin(), t.write_bufs.end());
          talks = true;
        }
      }
      if (talks && !tog.item_inflight(i))
        throw std::runtime_error(fmt::format(
            "[TOGSim] TOG {}: work-item {} (key {}) sends or recvs and its kernel states no inflight", so_path, i,
            tog.item_key(i)));
    }
    std::set<std::pair<int32_t, uint64_t>> ats;
    for (const auto& [at, n] : sent) ats.insert(at);
    for (const auto& [at, r] : recvs) ats.insert(at);
    for (const auto& at : ats) {
      const int64_t total = sent.count(at) ? sent.at(at) : 0;
      int64_t taken = 0;
      for (const auto& [bytes, consume] : recvs[at]) {
        if (taken + bytes > total)
          throw std::runtime_error(fmt::format(
              "[TOGSim] TOG {}: a recv on core {} waits for {} bytes of core sem {}, and the kernel sends it {} that "
              "the recvs before consume {} of", so_path, local(at.first), bytes, at.second, total, taken));
        taken += consume;
      }
      if (taken != total)
        throw std::runtime_error(fmt::format(
            "[TOGSim] TOG {}: core sem {} on core {} is sent {} bytes and its recvs consume {}: a kernel's recvs "
            "consume every byte sent", so_path, at.second, local(at.first), total, taken));
    }
    if (!unitless.empty())
      warn_once(fmt::format("[TOGSim] TOG {}: the unit table has no rows for tile ids {}, which its computes "
                            "name: those computes add nothing to the units", so_path, id_list(unitless)));
    if (!stray_args.empty())
      warn_once(fmt::format("[TOGSim] TOG {}: its DMAs name arg_id {}, and tog_tensor_bytes.txt lists {} tensor(s): "
                            "those DMAs are addressed from base 0", so_path, id_list(stray_args),
                            std::max(n_tensors, 0)));
    return true;
  }

  // A TOG that breaks the semaphore contract: "[TOGSim] <what>: work-item <n> (key <k>) sem <s> <detail>".
  [[noreturn]] void sem_error(const char* what, uint64_t sem, const std::string& detail) const {
    throw std::runtime_error(
        fmt::format("[TOGSim] {}: work-item {} (key {}) sem {} {}", what, item, tog.item_key(item), sem, detail));
  }

  // ---- per-tile close -----------------------------------------------------
  // At its end a work-item's semaphores that were waited are at 0; a partial wait was on a semaphore whose loads
  // fill one buffer. A semaphore never waited is said once per TOG, and its loads still run.
  void flush() {
    for (const auto& [id, sem] : sems) {
      if (sem.ever_partial && sem.bufs.size() > 1)
        sem_error("partial wait on a semaphore of several buffers", id,
                  fmt::format("is waited for less than its loads add, and they fill buffers {}: a partial wait is on "
                              "a semaphore whose loads fill one buffer", fmt::join(sem.bufs, ", ")));
      if (sem.waited && sem.held)
        sem_error("semaphore not 0 at the end", id,
                  fmt::format("holds {} bytes its waits did not consume when the work-item ends", sem.held));
      if (!sem.waited)
        warn_once(fmt::format("[TOGSim] TOG {}: loads or sends on sem {} that no wait is on: a work-item ends without waiting "
                              "for them", so_path, id));
    }
    sems.clear();
    if (sg && tile) {
      tile->set_spad(tog.item_spad(item));
      tile->set_inflight(tog.item_inflight(item));
      sg->add_tile(tile);
      tile->set_owner(sg);
      sg_out = sg;   // hand this tile to the consumer
    }
    sg.reset();
    tile.reset();
    next_tag = 0;
  }

  // ---- validation of the reads -------------------------------------------
  // Nothing here orders instructions: a work-item issues in call order, and a compute and a wait block it until
  // they finish (Core::issue_head). A read of a buffer a load fills is refused until a full wait on that load's
  // semaphore, so a buffer's data is read after it all arrived.
  void append(std::shared_ptr<Instruction> inst, const std::vector<int64_t>& reads) {
    for (int64_t b : reads)
      for (const auto& [id, sem] : sems)
        if (std::find(sem.unread.begin(), sem.unread.end(), b) != sem.unread.end())
          throw std::runtime_error(fmt::format(
              "[TOGSim] read before its wait: work-item {} (key {}) reads buffer {}, which a load on sem {} fills, "
              "before a full wait on sem {}{}", item, tog.item_key(item), b, id, id,
              sem.partial ? " (it has only a partial wait since)" : ""));
    tile->append_instuction(inst);
  }


  // ---- the record consumer (one record at a time) -------------------------
  // A load adds togsim_bytes of its elements to its semaphore; a wait waits for 1 byte or more, at most what the
  // loads before it added and no wait consumed (more would never come: the wait holds the work-item's next load),
  // and consumes 0 to what it waits for. A wait for all of it is a full wait: the buffers of the loads before it may
  // be read after it.
  void feed(const togsim::TraceRec& t) {
    using togsim::TraceRec;
    if (t.kind == TraceRec::TILE_BEGIN) {
      // togsim_dispatch opened a work-item -> new subgraph (bound to its core) +
      // tile. The scope runs until the matching TILE_END (the dispatch wrapper
      // brackets the tile fn call), not until the next begin.
      flush();
      sg = std::make_shared<TileSubGraph>();
      sg->set_core_id(t.core);
      tile = std::make_shared<Tile>(Tile::Status::INITIALIZED);
      cur_tile_group++;
      return;
    }
    if (t.kind == TraceRec::TILE_END) {
      flush();   // close the work-item explicitly (scope = the tile fn call)
      return;
    }
    if (!tile) return;  // defensive: ops before the first TILE_BEGIN

    if (t.kind == TraceRec::DMA) {
      int64_t uniq = next_tag++;                         // fresh Core tag key per dma record
      auto inst = make_dma(t, uniq);
      inst->set_tile_group(cur_tile_group);
      if (t.arg_id >= 0 && (size_t)t.arg_id < tilings.size()) inst->set_tensor_tiling(tilings[t.arg_id]);
      if (t.dir == 1) {                                  // STORE
        append(inst, t.read_bufs);                       // it reads the buffer it drains, and its index
      } else {                                           // LOAD
        // It reads its index buffer, if any; its own buffer is read only after a full wait on its semaphore.
        append(inst, t.read_bufs);
        Sem& sem = sems[t.sem];
        inst->set_semaphore(sem.count);
        sem.held += togsim_bytes((int64_t)rec_numel(t), t.elem_bits);
        sem.bufs.insert(t.write_bufs.begin(), t.write_bufs.end());
        sem.unread.insert(sem.unread.end(), t.write_bufs.begin(), t.write_bufs.end());
        sem.unsent.push_back(inst);
        sem.last = inst;
      }
    } else if (t.kind == TraceRec::MEMORY_BAR) {
      Sem& sem = sems[t.sem];
      if (t.bytes < 1 || t.consume < 0 || t.consume > t.bytes)
        sem_error("wait out of range", t.sem,
                  fmt::format("waits for {} bytes and consumes {}: a wait waits for 1 byte or more and consumes 0 to "
                              "what it waits for", t.bytes, t.consume));
      if (t.bytes > sem.held)
        sem_error("wait never reached", t.sem,
                  fmt::format("waits for {} bytes, and the loads before it add {} that no wait consumed", t.bytes,
                              sem.held));
      auto bar = make_mem_bar(sem.unsent, sem.unsent.empty() ? *sem.last : *sem.unsent.front(), sem.count, t.bytes,
                              t.consume);
      bar->set_tile_group(cur_tile_group);
      tile->append_instuction(bar);
      const bool full = t.bytes == sem.held;
      if (full) sem.unread.clear();
      sem.partial = !full;
      sem.ever_partial |= !full;
      sem.waited = true;
      sem.held -= t.consume;
      sem.unsent.clear();
    } else if (t.kind == TraceRec::SEND) {
      auto inst = make_send(t, next_tag++);
      std::vector<std::shared_ptr<Semaphore>> at;
      for (int32_t d : t.dst_cores) at.push_back(core_sem(d, t.core_sem));
      inst->set_send(t.dst_cores, std::move(at), t.signal);
      inst->set_tile_group(cur_tile_group);
      append(inst, t.read_bufs);
      Sem& sem = sems[t.sem];
      inst->set_semaphore(sem.count);
      sem.held += t.bytes * (int64_t)t.dst_cores.size();
      sem.unsent.push_back(inst);
      sem.last = inst;
    } else if (t.kind == TraceRec::RECV) {
      auto bar = std::make_shared<Instruction>(
          Opcode::MEMORY_BAR, 0, 0, std::vector<size_t>{}, std::vector<int>{}, 0,
          std::vector<int64_t>{0}, std::vector<int64_t>{1}, std::vector<int64_t>{});
      const int64_t uniq = next_tag++;
      bar->set_addr_name("core_sem" + std::to_string(t.core_sem), uniq);
      bar->prepare_tag_key();
      bar->set_semaphore(core_sem(t.core, t.core_sem));
      bar->set_wait(t.bytes, t.consume);
      bar->set_tile_group(cur_tile_group);
      tile->append_instuction(bar);
    } else if (t.kind == TraceRec::COMPUTE) {
      auto inst = make_compute(t);
      inst->set_tile_id(unit_tile_base + (int64_t)t.tile_id);
      inst->set_tile_group(cur_tile_group);
      append(inst, t.read_bufs);
    }
  }

  // ---- materialize exactly one dispatch tile ------------------------------
  // Returns the work-item `next`'s subgraph; nullptr once the TOG is
  // exhausted. Called from the TileGraph's tile source, on demand.
  std::shared_ptr<TileSubGraph> build_one_tile() {
    if (next >= tog.num_items()) return nullptr;
    item = next;
    for (const togsim::TraceRec& t : tog.run_item(next++)) feed(t);
    auto out = std::move(sg_out);
    sg_out.reset();
    return out;
  }

};

}  // namespace

std::unique_ptr<TileGraph> tog_to_tilegraph(
    const char* so_path, const int64_t* shape_args, int32_t n_shape,
    const uint64_t* tensor_base, int32_t n_tensors,
    const int64_t* cyc, const int64_t* ovl, int32_t n_tiles,
    const int32_t* partition_cores, int32_t n_partition_cores,
    const std::string& attribute_path, const std::string& name,
    const std::vector<std::shared_ptr<const TensorTiling>>& tilings, int64_t unit_tile_base,
    const UnitTable* units, size_t spad_per_lane) {
  using togsim::TraceRec;
  auto S = std::make_shared<BuildState>();
  S->unit_tile_base = unit_tile_base;
  S->units = units;
  S->attribute_path = attribute_path;
  S->tilings = tilings;
  S->spad_per_lane = spad_per_lane;

  // Index the dispatches (records each work-item's fn/iv/core/spad). Builds no Instruction.
  if (!S->index(so_path, shape_args, n_shape, tensor_base, n_tensors,
                cyc, ovl, n_tiles, partition_cores, n_partition_cores))
    return nullptr;

  auto tg = std::make_unique<TileGraph>(name, name);
  // Empty cache plan (no L2/CMEM persistence) -- the tile source propagates it
  // to each subgraph, and DMA::is_cacheable dereferences it, so it must be a
  // valid (if empty) IntervalTree rather than null.
  tg->init_cache_plan({});
  tg->set_tile_source([S]() { return S->build_one_tile(); });
  return tg;
}
