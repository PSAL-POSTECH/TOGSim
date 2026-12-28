#pragma once

#include <map>
#include <optional>
#include <queue>
#include <filesystem>
#include <string>
#include <yaml-cpp/yaml.h>
#include "Common.h"
#include "Core.h"
#include "Dram.h"
#include "Interconnect.h"
#include "scheduler/Scheduler.h"

namespace fs = std::filesystem;

#define CORE_MASK 0x1 << 1
#define DRAM_MASK 0x1 << 2
#define ICNT_MASK 0x1 << 3
#define IS_CORE_CYCLE(x) (x & CORE_MASK)
#define IS_DRAM_CYCLE(x) (x & DRAM_MASK)
#define IS_ICNT_CYCLE(x) (x & ICNT_MASK)

class Simulator {
 public:
  Simulator(SimulationConfig config, YAML::Node hardware_config_yaml);
  void enqueue_graph(int partition_id, std::unique_ptr<TileGraph> tile_graph, bool blocking = true) {
    valid_partition(partition_id, "enqueue_graph").enqueue_graph(std::move(tile_graph), blocking);
  }
  void enqueue_join(int partition_id, unsigned int kernel_id) {
    valid_partition(partition_id, "enqueue_join").enqueue_join(kernel_id);
  }
  void run_simulator();
  cycle_type get_core_cycle() { return _core_cycles; }
  int get_partition_id(int core_id) { return _config.partiton_map[core_id]; }
  std::unique_ptr<Scheduler>& get_partition_scheduler(int core_id) { return _partition_scheduler.at(get_partition_id(core_id)); }
  void print_core_stat();
  // --unit_table: every core sums its compute completions into `t` (owned here).
  void set_unit_table(std::unique_ptr<UnitTable> t) {
    _unit_table = std::move(t);
    joined();
  }
  // The unit table the cores sum into, or nullptr when the run has none.
  const UnitTable* unit_table() const { return _unit_table.get(); }
  // A launched kernel's tog_unit_table.tsv joins the one table: the tile_id shift its computes carry.
  int64_t add_kernel_unit_table(const std::string& path) {
    auto it = _kernel_unit_base.find(path);
    if (it != _kernel_unit_base.end()) return it->second;
    int64_t base = 0;
    if (!_unit_table) set_unit_table(UnitTable::load(path));
    else {
      base = (int64_t)_unit_table->append(path);
      joined();
    }
    return _kernel_unit_base[path] = base;
  }
  void cycle();
  const SimulationConfig& get_config() const { return _config; }
  const YAML::Node& get_hardware_config_yaml() const { return _hardware_config_yaml; }
 private:
  // The scheduler of partition `partition_id`; `operation` is refused for one the machine does not have.
  Scheduler& valid_partition(int partition_id, const char* operation) {
    if (partition_id < 0 || static_cast<uint32_t>(partition_id) >= _config.num_partition) {
      const std::string refusal = fmt::format("[{}] Invalid partition_id: {} (valid range: 0 to {}). "
                                              "Total partitions: {}", operation, partition_id,
                                              _config.num_partition - 1, _config.num_partition);
      spdlog::error("{}", refusal);
      throw std::runtime_error(refusal);
    }
    return *_partition_scheduler.at(partition_id);
  }
  // The cores follow the table's units.
  void joined() {
    for (auto& core : _cores) core->set_unit_table(_unit_table.get());
  }
  void core_cycle();
  bool issue_next_tile(int core_id, std::optional<int> slot_id);
  bool return_finished_tile(int core_id);
  void dram_cycle();
  void icnt_cycle();
  void trace_request_to_memory(mem_fetch* req, int mem_id);
  bool running();
  // Spad-too-small guard: if the sim stays frozen (running() but nothing in
  // flight) past kWedgeThreshold cycles, error out and exit. Called each cycle.
  void check_frozen();
  void set_cycle_mask();
  uint32_t get_dest_node(mem_fetch *access);
  uint32_t get_reply_node(mem_fetch *access, uint32_t mem_id);
  SimulationConfig _config;
  YAML::Node _hardware_config_yaml;
  uint32_t _n_cores;
  uint32_t _noc_node_per_core;
  uint32_t _n_memories;
  uint32_t _memory_req_size;
  uint32_t _slot_id;  // Double buffer slot index
  uint32_t _max_slot; // Max number of slot

  // Components
  std::vector<std::unique_ptr<Core>> _cores;
  std::unique_ptr<UnitTable> _unit_table;
  std::map<std::string, int64_t> _kernel_unit_base;
  std::unique_ptr<Interconnect> _icnt;
  std::unique_ptr<Dram> _dram;
  std::vector<std::unique_ptr<Scheduler>> _partition_scheduler;
  // period information (ps)
  uint64_t _core_period;
  uint64_t _icnt_period;
  uint64_t _dram_period;

  // time information (ps)
  uint64_t _core_time;
  uint64_t _icnt_time;
  uint64_t _dram_time;

  // Cycle and mask
  uint64_t _core_cycles;
  uint32_t _cycle_mask;

  // Icnt stat
  uint64_t _nr_from_core = 0;
  uint64_t _nr_to_core = 0;
  uint64_t _nr_from_mem = 0;
  uint64_t _nr_to_mem = 0;
  cycle_type _icnt_cycle = 0;
  uint64_t _icnt_interval = 0;
};