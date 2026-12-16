#pragma once
#include <fstream>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <numeric>

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

#include "TensorTiling.h"

// MEMORY_BAR: a wait on a semaphore (togsim_memory_barrier).
enum class Opcode { MOVIN, MOVOUT, COMP, MEMORY_BAR, SEND, COUNT};

typedef uint64_t addr_type;
typedef uint64_t cycle_type;

std::string opcode_to_string(Opcode opcode);
std::string format_tag_key_list_hex(const std::vector<int64_t>& tag_keys);

class Instruction;

// A semaphore of one work-item: the bytes its loads delivered and its waits have not consumed, and the wait held on
// it until it counts that wait's bytes (a work-item holds at most one wait at a time).
struct Semaphore {
  int64_t bytes = 0;
  std::shared_ptr<Instruction> waiter;
};


class Instruction : public std::enable_shared_from_this<Instruction> {
 public:
  Instruction(Opcode opcode, cycle_type compute_cycle, addr_type dram_addr,
              std::vector<size_t> tile_size, std::vector<int> tile_stride, size_t elem_bits,
              std::vector<int64_t> tag_idx_list, std::vector<int64_t> tag_stride_list,
              std::vector<int64_t> accum_tag_idx_list);
  void finish_instruction();
  // Trace-only: which work-item (togsim_dispatch tile) this op belongs to, for
  // grouping/coloring in the timeline. Set by the bridge per TILE_BEGIN.
  void set_tile_group(int g) { _tile_group = g; }
  int get_tile_group() const { return _tile_group; }
  // The TOG's tile_id of a compute (-1 = none): keys the --unit_table rows.
  void set_tile_id(int64_t id) { _tile_id = id; }
  int64_t get_tile_id() const { return _tile_id; }
  const Opcode get_opcode() { return opcode; }
  bool is_dma_read() { return opcode == Opcode::MOVIN; }
  bool is_dma_write() { return opcode == Opcode::MOVOUT; }
  bool is_send() { return opcode == Opcode::SEND; }
  void set_send(std::vector<int32_t> dst_cores, std::vector<std::shared_ptr<Semaphore>> dst_sems, bool signal) {
    _dst_cores = std::move(dst_cores); _dst_sems = std::move(dst_sems); _signal = signal;
  }
  const std::vector<int32_t>& get_dst_cores() const { return _dst_cores; }
  std::shared_ptr<Semaphore> dst_sem(int core) const {
    for (size_t i = 0; i < _dst_cores.size(); i++) if (_dst_cores[i] == core) return _dst_sems[i];
    return nullptr;
  }
  bool is_signal() const { return _signal; }
  bool has_element_offsets() const { return !_element_offsets.empty(); }
  size_t get_elem_bits() const { return _elem_bits; }
  void inc_waiting_request();
  void dec_waiting_request();
  size_t get_waiting_request() { return _nr_waiting_request; }
  // trace: log only the FIRST DRAM response of a load (when data starts arriving).
  bool got_first_response() const { return _got_first_response; }
  void mark_first_response() { _got_first_response = true; }
  std::vector<size_t>& get_tile_size() { return tile_size; }
  std::vector<int>& get_tile_stride() { return tile_stride; }
  void set_overlapping_cycle(cycle_type cycle) { overlapping_cycle = cycle; }
  cycle_type get_overlapping_cycle() { return overlapping_cycle; }
  cycle_type get_compute_cycle() { return compute_cycle; }
  void set_tensor_tiling(std::shared_ptr<const TensorTiling> t) { _tiling = std::move(t); }
  // A gather or scatter: element e of the tile (row-major) also moves by offsets[e] elements.
  void set_element_offsets(std::vector<int64_t> offsets) { _element_offsets = std::move(offsets); }
  // The bit of the base byte (dram_addr) the tile's first element starts at: 0 unless its elements are sub-byte.
  void set_addr_bit(int64_t bit) { _addr_bit = bit; }
  // The dram_req_size-aligned requests of the tile, each with how many of its elements it carries.
  std::shared_ptr<std::map<addr_type, int64_t>> get_dram_address(addr_type dram_req_size);
  addr_type get_base_dram_address() { return dram_addr; }
  void* get_owner() { return _owner; }
  void set_owner(void *owner) { _owner = owner;}
  void set_numa_id(int numa_id) { _numa_id = numa_id; }
  uint32_t get_numa_id() { return _numa_id; }
  std::vector<int64_t>& get_tag_idx_list() { return _tag_idx_list; }
  std::vector<int64_t>& get_tag_stride_list() { return _tag_stride_list; }
  std::vector<int64_t>& get_tag_id() { return _tag_key; }
  void set_addr_name(std::string name, int64_t id) { _addr_name = name; _addr_id = id; }
  std::string get_addr_name() { return _addr_name; }
  int64_t get_addr_id() { return _addr_id; }
  void prepare_tag_key();
  // MOVIN: the semaphore it adds its bytes to; MEMORY_BAR: the semaphore it waits.
  void set_semaphore(std::shared_ptr<Semaphore> s) { _semaphore = std::move(s); }
  Semaphore& semaphore() { return *_semaphore; }
  // MOVIN: `elements` more of its elements arrived; returns the bytes that adds, togsim_bytes of the elements
  // delivered so far less what the ones before made, so a load adds togsim_bytes of all its elements in the end.
  int64_t deliver(int64_t elements);
  // MEMORY_BAR: it holds its work-item until its semaphore counts `bytes`, then takes `consume` from it.
  void set_wait(int64_t bytes, int64_t consume) { _wait_bytes = bytes; _consume = consume; }
  int64_t get_wait_bytes() const { return _wait_bytes; }
  int64_t get_consume() const { return _consume; }
  // MEMORY_BAR: the loads on its semaphore since the wait before it. It issues once each has sent its requests
  // (finished), not before.
  void add_waited_load(std::shared_ptr<Instruction> load) { _waited_loads.push_back(std::move(load)); }
  bool waited_loads_sent() const {
    for (const auto& l : _waited_loads)
      if (!l->finished) return false;
    return true;
  }
  uint64_t get_global_inst_id() const { return _global_inst_id; }
  cycle_type finish_cycle = 0;

  bool finished=false;
  int subgraph_id = 0;
 private:
  uint64_t _global_inst_id = 0;
  static uint64_t _next_global_inst_id;

  void *_owner = nullptr;
  Opcode opcode;
  cycle_type compute_cycle = 0;
  cycle_type overlapping_cycle = 0;
  std::vector<size_t> tile_size;
  std::vector<int> tile_stride;
  size_t _nr_waiting_request=0;
  bool _got_first_response=false;
  size_t _elem_bits = 0;
  addr_type dram_addr = 0;
  uint32_t _numa_id = 0; // For DMA instruction
  std::vector<int64_t> _tag_idx_list;
  std::vector<int64_t> _tag_stride_list;
  std::vector<int64_t> _tag_key;
  std::shared_ptr<Semaphore> _semaphore;   // MOVIN, MEMORY_BAR (see set_semaphore)
  int64_t _delivered = 0;                  // MOVIN: its elements that arrived
  int64_t _wait_bytes = 0, _consume = 0;   // MEMORY_BAR (see set_wait)
  std::vector<std::shared_ptr<Instruction>> _waited_loads;   // MEMORY_BAR (see add_waited_load)
  std::vector<int64_t> _accum_tag_idx_list;
  std::string _addr_name;
  int64_t _addr_id = 0;
  std::vector<int64_t> _element_offsets;   // empty = dense (see set_element_offsets)
  std::vector<int32_t> _dst_cores;
  std::vector<std::shared_ptr<Semaphore>> _dst_sems;
  bool _signal = false;
  int64_t _addr_bit = 0;                    // see set_addr_bit
  std::shared_ptr<const TensorTiling> _tiling;   // null = row-major (see set_tensor_tiling)
  int _tile_group = -1;   // trace-only work-item id (see set_tile_group)
  int64_t _tile_id = -1;  // compute tile_id (see set_tile_id)
};