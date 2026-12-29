#include "DMA.h"
#include "TileGraph.h"
#include "TraceLogTags.h"
#include "togsim_runtime.h"

DMA::DMA(uint32_t id, const SimulationConfig& config) {
  _id = id;
  _dram_req_size = config.dram_req_size;
  _l2_datacache_enabled = config.l2d_type != L2CacheType::NOCACHE;
  _word_lanes = config.spad_word_lanes;
  _word_bytes_per_lane = config.spad_word_bytes_per_lane;
  _current_inst = nullptr;
  _finished = true;
}

// The bytes of the spad words `inst` fills or empties, each word whole. The elements along its lane dim lie one on each
// lane, starting again at the first after the last, and a lane holds its elements packed, so its words are those that
// the lane of the most elements holds. 0: the TOG states no lane dim, the machine no word, or the tile is not what was
// measured, one that gives every element a place of its own: a gather or scatter, or one with a dim of stride 0.
int64_t DMA::spad_word_bytes(Instruction& inst) const {
  const int32_t lane_dim = inst.get_lane_dim();
  if (lane_dim < 0 || !_word_bytes_per_lane || inst.has_element_offsets()) return 0;
  int64_t in_a_lane = 1;
  const std::vector<size_t>& dims = inst.get_tile_size();
  const std::vector<int>& strides = inst.get_tile_stride();
  for (size_t k = 0; k < dims.size(); k++)
    if (dims[k] > 1 && strides[k] == 0) return 0;
  for (int32_t k = 0; k < (int32_t)dims.size(); k++)
    in_a_lane *= k == lane_dim ? ((int64_t)dims[k] + _word_lanes - 1) / _word_lanes : (int64_t)dims[k];
  const int64_t word = _word_lanes * _word_bytes_per_lane;
  const int64_t lane_bytes = togsim_bytes(in_a_lane, (int32_t)inst.get_elem_bits());
  return (lane_bytes + _word_bytes_per_lane - 1) / _word_bytes_per_lane * word;
}

// The engine holds `inst` `latency` cycles before its first request; the next DMA waits behind it.
void DMA::issue_tile(std::shared_ptr<Instruction> inst, uint32_t latency) {
  _current_inst = std::move(inst);
  std::vector<size_t>& tile_size = _current_inst->get_tile_size();
  if (tile_size.size() <= 0 || tile_size.size() > get_max_dim()) {
    spdlog::error("[DMA {}] issued tile is not supported format.. tile.size: {}, tile_size: [{}]", _id, tile_size.size(), fmt::join(tile_size, ", "));
    exit(EXIT_FAILURE);
  }
  _finished = false;
  _latency = latency;
  _path_bytes = spad_word_bytes(*_current_inst);
  _cycles = _sent = 0;
}

std::shared_ptr<std::vector<mem_fetch*>> DMA::get_memory_access(cycle_type core_cycle, int nr_req) {
  if (!_generated_once) {
    std::shared_ptr<std::map<addr_type, int64_t>> addr_set =
      _current_inst->get_dram_address(_dram_req_size);

    Tile* owner = (Tile*)_current_inst->get_owner();
    std::shared_ptr<TileSubGraph> owner_subgraph = owner->get_owner();
    unsigned long long base_daddr = _current_inst->get_base_dram_address();

    bool is_cacheable =
      owner_subgraph->is_cacheable(base_daddr, base_daddr + _dram_req_size);

    if (_l2_datacache_enabled && spdlog::should_log(spdlog::level::trace)) {
      spdlog::trace(
          "[{}][Core {}][{}][INST_ID={}] dram=0x{:016x} cacheable={}",
          core_cycle,
          _id,
          TraceLogTag::pad15(TraceLogTag::kL2CacheableStatusForAddress),
          _current_inst->get_global_inst_id(),
          base_daddr,
          is_cacheable);
    }
    if (spdlog::should_log(spdlog::level::trace))
    spdlog::trace(
        "[{}][Core {}][{}][INST_ID={}] core_id={} subgraph_id={} numa_id={} addr_name={} is_write={}",
        core_cycle,
        _id,
        TraceLogTag::pad15(TraceLogTag::kDmaNumaPlacement),
        _current_inst->get_global_inst_id(),
        owner_subgraph->get_core_id(),
        _current_inst->subgraph_id,
        _current_inst->get_numa_id(),
        _current_inst->get_addr_name(),
        _current_inst->is_dma_write());
    for (const auto& [addr, elements] : *addr_set) {
      mem_access_type acc_type =
        _current_inst->is_dma_write() ? mem_access_type::GLOBAL_ACC_W
                                          : mem_access_type::GLOBAL_ACC_R;
      mf_type type =
        _current_inst->is_dma_write() ? mf_type::WRITE_REQUEST
                                          : mf_type::READ_REQUEST;

      mem_fetch* access = new mem_fetch(
          addr, acc_type, type, _dram_req_size,
          _current_inst->get_numa_id(),
          static_cast<void*>(_current_inst.get()));

      access->set_cacheable(is_cacheable);
      access->set_elements(elements);
      if (type == mf_type::WRITE_REQUEST) access->count_until_delivered(&owner_subgraph->progress().writes);
      _current_inst->inc_waiting_request();
      _pending_accesses.push(access);
    }
    _generated_once = true;
    _requests = _pending_accesses.size();
  }

  // The path carries nr_req requests' bytes a cycle: of its requests the DMA has sent, by now, no larger a part than the
  // path has carried of its spad words. One whose requests hold more bytes than its words is held by nr_req alone.
  const int64_t carried = ++_cycles * nr_req * _dram_req_size;
  if (carried < _path_bytes)
    nr_req = std::min<int64_t>(nr_req, _requests * carried / _path_bytes - _sent);

  // Return pending accesses up to nr_req
  auto access_vec = std::make_shared<std::vector<mem_fetch *>>();
  for (int i = 0; i < nr_req; i++) {
      if (_pending_accesses.empty())
        break;
      access_vec->push_back(_pending_accesses.front());
      _pending_accesses.pop();
  }
  _sent += access_vec->size();

  if (_pending_accesses.empty()) {
    _finished = true;
    _generated_once = false;
  }

  return access_vec;
}

uint32_t DMA::generate_mem_access_id() {
  static uint32_t id_counter{0};
  return id_counter++;
}