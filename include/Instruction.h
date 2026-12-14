#pragma once
#include <fstream>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <numeric>

#include <algorithm>
#include <array>
#include <set>
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

#include "TensorTiling.h"

// MEMORY_BAR: the DMA/memory barrier (waits a DMA tag in the tag table).
enum class Opcode { MOVIN, MOVOUT, COMP, MEMORY_BAR, COUNT};

typedef uint64_t addr_type;
typedef uint64_t cycle_type;

std::string opcode_to_string(Opcode opcode);
std::string format_tag_key_list_hex(const std::vector<int64_t>& tag_keys);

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
  void set_compute_cycle(cycle_type cycle) { compute_cycle = cycle; }
  void set_tensor_tiling(std::shared_ptr<const TensorTiling> t) { _tiling = std::move(t); }
  // A gather or scatter: element e of the tile (row-major) also moves by offsets[e] elements.
  void set_element_offsets(std::vector<int64_t> offsets) { _element_offsets = std::move(offsets); }
  std::shared_ptr<std::set<addr_type>> get_dram_address(addr_type dram_req_size);
  addr_type get_base_dram_address() { return dram_addr; }
  void* get_owner() { return _owner; }
  void set_owner(void *owner) { _owner = owner;}
  void set_compute_type(int type) { _compute_type = type; }
  int get_compute_type() { return _compute_type; }
  void set_numa_id(int numa_id) { _numa_id = numa_id; }
  uint32_t get_numa_id() { return _numa_id; }
  std::vector<int64_t>& get_tag_idx_list() { return _tag_idx_list; }
  std::vector<int64_t>& get_tag_stride_list() { return _tag_stride_list; }
  std::vector<int64_t>& get_tag_id() { return _tag_key; }
  void set_addr_name(std::string name, int64_t id) { _addr_name = name; _addr_id = id; }
  std::string get_addr_name() { return _addr_name; }
  int64_t get_addr_id() { return _addr_id; }
  void prepare_tag_key();
  // MEMORY_BAR: the tag keys of the loads it waits (make_mem_bar adds one per load, and a wait has at least one).
  void add_wait_key(const std::vector<int64_t>& k) { _wait_keys.push_back(k); }
  std::vector<std::vector<int64_t>>& get_wait_keys() { return _wait_keys; }
  // MEMORY_BAR: the loads it waits. It issues once each has sent its requests (finished), not before.
  void add_waited_load(std::shared_ptr<Instruction> load) { _waited_loads.push_back(std::move(load)); }
  bool waited_loads_sent() const {
    for (const auto& l : _waited_loads)
      if (!l->finished) return false;
    return true;
  }
  uint64_t get_global_inst_id() const { return _global_inst_id; }
  cycle_type finish_cycle = 0;
  bool held_for_core = false;   // counted once in Core's compute-hold statistic
  uint32_t array_split = 1;     // N_eff: the arrays systolic_array_split spread it over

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
  int _compute_type = 0;
  std::vector<int64_t> _tag_idx_list;
  std::vector<int64_t> _tag_stride_list;
  std::vector<int64_t> _tag_key;
  std::vector<std::vector<int64_t>> _wait_keys;
  std::vector<std::shared_ptr<Instruction>> _waited_loads;   // MEMORY_BAR (see add_waited_load)
  std::vector<int64_t> _accum_tag_idx_list;
  std::string _addr_name;
  int64_t _addr_id = 0;
  std::vector<int64_t> _element_offsets;   // empty = dense (see set_element_offsets)
  std::shared_ptr<const TensorTiling> _tiling;   // null = row-major (see set_tensor_tiling)
  int _tile_group = -1;   // trace-only work-item id (see set_tile_group)
  int64_t _tile_id = -1;  // compute tile_id (see set_tile_id)
};