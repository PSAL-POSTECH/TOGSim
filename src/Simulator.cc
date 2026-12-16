#include "Simulator.h"
#include "CoreTraceLog.h"
#include "Result.h"

#include <fstream>
#include <sstream>
#include <string>

Simulator::Simulator(SimulationConfig config, YAML::Node hardware_config_yaml)
    : _config(config),
      _hardware_config_yaml(std::move(hardware_config_yaml)),
      _core_cycles(0) {
  // Create dram object
  _core_period = 1000000 / (config.core_freq_mhz);
  _icnt_period = 1000000 / (config.icnt_freq_mhz);
  _dram_period = 1000000 / (config.dram_freq_mhz);
  _core_time = 0;
  _dram_time = 0;
  _icnt_time = 0;
  _n_cores = config.num_cores;
  _n_memories = config.dram_channels;
  _memory_req_size = config.dram_req_size;
  _noc_node_per_core = config.icnt_injection_ports_per_core;

  // Create core objects
  _cores.resize(_n_cores);
  for (int core_index = 0; core_index < _n_cores; core_index++) {
    if (config.core_type[core_index] == CoreType::WS_MESH) {
      spdlog::info("[Config/Core] Core {}: core_freq_mhz: {}", core_index, config.core_freq_mhz);
      _cores.at(core_index) = std::make_unique<Core>(core_index, _config);
    } else {
      throw std::runtime_error(fmt::format("Not implemented Core type {} ",
                                          (int)config.core_type[core_index]));
    }
  }

  if (config.dram_type == DramType::SIMPLE) {
    _dram = std::make_unique<SimpleDRAM>(config, &_core_cycles);
  } else if (config.dram_type == DramType::RAMULATOR2) {
    const std::string ramulator_config = config.dram_config_path;
    spdlog::info("[Config/DRAM] Ramulator2 config path: {}", ramulator_config);
    {
      std::ifstream in(ramulator_config);
      if (!in) {
        spdlog::warn("[Config/DRAM] Could not open Ramulator2 config: {}", ramulator_config);
      } else {
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string raw = ss.str();
        spdlog::info("[Config/DRAM] Ramulator2 configuration :\n{}", raw);
      }
    }
    _dram = std::make_unique<DramRamulator2>(config, &_core_cycles);
  } else {
    spdlog::error("[Configuration] Invalid DRAM type...!");
    exit(EXIT_FAILURE);
  }

  // Create interconnect object
  spdlog::info("[Config/Interconnect] interconnect_freq_mhz: {}", config.icnt_freq_mhz);
  if (config.icnt_type == IcntType::SIMPLE) {
    spdlog::info("[Config/Interconnect] Simple interconnect selected");
    _icnt = std::make_unique<SimpleInterconnect>(config);
  } else if (config.icnt_type == IcntType::BOOKSIM2) {
    spdlog::info("[Config/Interconnect] BookSim2 interconnect selected");
    _icnt = std::make_unique<Booksim2Interconnect>(config);
  } else {
    spdlog::error("[Configuration] Invalid interconnect type...!");
    exit(EXIT_FAILURE);
  }
  _icnt_interval = config.icnt_stats_print_period_cycles;

  // Initialize Scheduler
  for (int i=0; i<config.num_partition;i++)
    _partition_scheduler.push_back(std::make_unique<Scheduler>(config, &_core_cycles, &_core_time, i,
                                                               [this] { _dram->push_barriers(); }));
}

void Simulator::run_simulator() {
  spdlog::info("======Start Simulation=====");
  cycle();
}

void Simulator::core_cycle() {
  for (int core_id = 0; core_id < _n_cores; core_id++) {
    const std::shared_ptr<Tile> tile = get_partition_scheduler(core_id)->peek_tile(core_id, _config.core_type[core_id]);
    if (tile->get_status() == Tile::Status::EMPTY || !_cores[core_id]->can_issue(tile)) continue;
    if (tile->get_status() != Tile::Status::INITIALIZED) {
      spdlog::error("[Simulator] issued tile is not valid status...!");
      exit(EXIT_FAILURE);
    }
    _cores[core_id]->issue(get_partition_scheduler(core_id)->get_tile(core_id));
  }
  for (int core_id = 0; core_id < _n_cores; core_id++) {
    while (return_finished_tile(core_id)) {}   // every work-item the core ended in the cycle before
    _cores[core_id]->cycle();
  }
  /* L2 cache */
  _dram->cache_cycle();
  _core_cycles++;
}

// Core `core_id` hands a work-item it finished back to its partition's scheduler, which may end the kernel. False
// when it has none.
bool Simulator::return_finished_tile(int core_id) {
  std::shared_ptr<Tile> finished_tile = _cores[core_id]->pop_finished_tile();
  if (finished_tile->get_status() != Tile::Status::FINISH) return false;
  get_partition_scheduler(core_id)->finish_tile(std::move(finished_tile));
  return true;
}

void Simulator::dram_cycle() {
  _dram->cycle();
}

// A request of a core's DMA leaves the interconnect into the memory partition of channel `mem_id`.
void Simulator::trace_request_to_memory(mem_fetch* req, int mem_id) {
  core_trace_log::trace_memory_request(_core_cycles, req->get_core_id(), TraceLogTag::kRequestToMemory,
                                       req->is_write(), req->get_addr(), mem_id);
}

void Simulator::icnt_cycle() {
  _icnt_cycle++;

  for (int core_id = 0; core_id < _n_cores; core_id++) {
    for (int noc_id = 0; noc_id < _noc_node_per_core; noc_id++) {
    // PUHS core to ICNT. memory request
      int port_id = core_id * _noc_node_per_core + noc_id;
      if (_cores[core_id]->has_memory_request()) {
        mem_fetch *front = _cores[core_id]->top_memory_request();
        front->set_core_id(core_id);
        if (!_icnt->is_full(port_id, front) && front->get_type() == mf_type::CORE_WRITE) {
          front->set_port(noc_id);
          std::vector<uint32_t> dests;
          for (int32_t d : static_cast<Instruction*>(front->get_custom_data())->get_dst_cores())
            dests.push_back(d * _noc_node_per_core + noc_id);
          _icnt->push_multicast(port_id, dests, front);
          _cores[core_id]->pop_memory_request();
          _nr_from_core++;
        } else if (!_icnt->is_full(port_id, front) && front->get_type() == mf_type::CORE_ACK) {
          _icnt->push(port_id, get_dest_node(front), front);
          _cores[core_id]->pop_memory_request();
          _nr_from_core++;
        } else if (!_icnt->is_full(port_id, front)) {
          int node_id = _dram->get_channel_id(front) / _config.dram_channels_per_partitions;
          if (get_partition_id(core_id) == node_id)
            _cores[core_id]->inc_numa_local_access();
          else
            _cores[core_id]->inc_numa_remote_access();
          _icnt->push(port_id , get_dest_node(front), front);
          _cores[core_id]->pop_memory_request();
          _nr_from_core++;
        }
      }
      // Push response from ICNT. to Core.
      if (!_icnt->is_empty(port_id)) {
        _cores[core_id]->push_memory_response(_icnt->top(port_id));
        _icnt->pop(port_id);
        _nr_to_core++;
      }
    }
  }

  for (int mem_id = 0; mem_id < _n_memories; mem_id++) {
    // ICNT to memory
    int core_offset = _n_cores * _noc_node_per_core;
    if (!_icnt->is_empty(core_offset + mem_id) &&
        !_dram->is_full(mem_id, _icnt->top(core_offset + mem_id))) {
      if (core_trace_log::trace_enabled()) trace_request_to_memory(_icnt->top(core_offset + mem_id), mem_id);
      _icnt->top(core_offset + mem_id)->delivered();
      _dram->push(mem_id, _icnt->top(core_offset + mem_id));
      _icnt->pop(core_offset + mem_id);
      _nr_to_mem++;
    }
    // Pop response to ICNT from dram
    if (!_dram->is_empty(mem_id) &&
        !_icnt->is_full(core_offset + mem_id, _dram->top(mem_id))) {
      _icnt->push(core_offset + mem_id, get_dest_node(_dram->top(mem_id)),
                  _dram->top(mem_id));
      _dram->pop(mem_id);
      _nr_from_mem++;
    }
  }
  if (_icnt_interval!=0 && _icnt_cycle % _icnt_interval == 0) {
    spdlog::info("[ICNT] Core->ICNT request {}GB/Sec", ((_memory_req_size*_nr_from_core*(1000/_icnt_period)/_icnt_interval)));
    spdlog::info("[ICNT] Core<-ICNT request {}GB/Sec", ((_memory_req_size*_nr_to_core*(1000/_icnt_period)/_icnt_interval)));
    spdlog::info("[ICNT] ICNT->MEM request {}GB/Sec", ((_memory_req_size*_nr_to_mem*(1000/_icnt_period)/_icnt_interval)));
    spdlog::info("[ICNT] ICNT<-MEM request {}GB/Sec", ((_memory_req_size*_nr_from_mem*(1000/_icnt_period)/_icnt_interval)));
    _nr_from_core=0;
    _nr_to_core=0;
    _nr_to_mem=0;
    _nr_from_mem=0;
  }
  _icnt->cycle();
}

// Consecutive frozen cycles tolerated before declaring the sim wedged. Generous so
// transient idle never false-fires; a true freeze is constant.
static constexpr uint64_t kWedgeThreshold = 100000;

// Frozen-state guard: work remains but nothing is in flight to advance it. The state
// repeats every cycle, so error out instead of looping forever.
void Simulator::check_frozen() {
  static uint64_t stuck = 0;
  // In flight = anything that will produce a future state change: icnt/dram busy,
  // a core with DMA/compute pending, or a tile still schedulable.
  bool inflight = _icnt->running() || _dram->running();
  for (int id = 0; id < _n_cores && !inflight; id++) {
    if (_cores[id]->has_inflight()) inflight = true;
    else if (!get_partition_scheduler(id)->empty(id)) inflight = true;
  }
  if (running() && !inflight) {
    if (++stuck > kWedgeThreshold) {
      spdlog::error("[Simulator] simulation wedged at cycle {}: work remains but "
                    "nothing is in flight",
                    _core_cycles);
      for (auto& core : _cores) core->print_work_items();
      exit(EXIT_FAILURE);
    }
  } else {
    stuck = 0;
  }
}

// Runs until nothing is left to do, then hands back what the cores finished in the last cycle, so that the kernel
// it ends has ended before the caller (a DEVICE_SYNC, the end of the run) goes on.
void Simulator::cycle() {
  while (running() || _core_cycles < 1) {
    set_cycle_mask();
    // Core Cycle
    if (IS_CORE_CYCLE(_cycle_mask))
      core_cycle();

    // DRAM cycle
    if (IS_DRAM_CYCLE(_cycle_mask))
      dram_cycle();

    // Interconnect cycle
    if (IS_ICNT_CYCLE(_cycle_mask))
      icnt_cycle();

    check_frozen();   // spad-too-small guard (errors out if wedged)
  }
  for (int core_id = 0; core_id < _n_cores; core_id++)
    while (return_finished_tile(core_id)) {}
}

bool Simulator::running() {
  bool running = false;
  for (auto &core : _cores) {
    running = running || core->running();
  }
  for (int core_id = 0; core_id < _n_cores; core_id++) {
    running = running || !get_partition_scheduler(core_id)->empty(core_id);
  }
  running = running || _icnt->running();
  running = running || _dram->running();
  return running;
}

void Simulator::set_cycle_mask() {
  _cycle_mask = 0x0;
  uint64_t minimum_time = MIN3(_core_time, _dram_time, _icnt_time);
  if (_core_time <= minimum_time) {
    _cycle_mask |= CORE_MASK;
    _core_time += _core_period;
  }
  if (_dram_time <= minimum_time) {
    _cycle_mask |= DRAM_MASK;
    _dram_time += _dram_period;
  }
  if (_icnt_time <= minimum_time) {
    _cycle_mask |= ICNT_MASK;
    _icnt_time += _icnt_period;
  }
}

uint32_t Simulator::get_dest_node(mem_fetch *access) {
  switch (access->get_type())
  {
  case mf_type::READ_REQUEST:
  case mf_type::WRITE_REQUEST:
    return _config.num_cores * _noc_node_per_core + _dram->get_channel_id(access);
    break;
  case mf_type::READ_REPLY:
  case mf_type::WRITE_ACK:
    return access->get_core_id() * _noc_node_per_core + (_dram->get_channel_id(access) % _noc_node_per_core);
    break;
  case mf_type::CORE_ACK:
    return access->get_dst_core() * _noc_node_per_core + access->get_port();
  default:
    spdlog::error("Unexpected memfetc type...");
    return -1;
    break;
  }
}

void Simulator::print_core_stat()
{
  _icnt->print_stats();
  _dram->print_stat();
  _dram->print_cache_stats();
  for (int core_id = 0; core_id < _n_cores; core_id++) {
    _cores[core_id]->print_stats();
  }
  if (_unit_table && _n_cores > 1) {
    bool ok = true;
    for (size_t u = 0; u < _unit_table->num_units(); u++) {
      uint64_t admitted = 0, cycles = 0;
      for (auto& core : _cores) {
        admitted += core->get_tot_unit_admitted().at(u);
        cycles += core->get_core_cycle();
      }
      ok = _unit_table->print("Total", u, admitted, cycles, true) && ok;
    }
    if (!ok) {
      spdlog::error("[TOGSim] --unit_table: a unit admitted more than its capacity allows");
      exit(EXIT_FAILURE);
    }
  }
  spdlog::info("Total execution cycles: {}", _core_cycles);
  result().total_cycles(_core_cycles);
}
