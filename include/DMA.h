#ifndef DMA_H
#define DMA_H

#include <cstdint>
#include <memory>
#include <queue>
#include <map>
#include <vector>
#include "Instruction.h"
#include "SimulationConfig.h"
#include "Tile.h"
#include "Memfetch.h"

class DMA {
 public:
  DMA(uint32_t id, const SimulationConfig& config);

  void issue_tile(std::shared_ptr<Instruction> inst, uint32_t latency = 0);
  bool is_finished() const { return _finished; }
  bool empty() const { return _current_inst==nullptr; }
  bool holding() const { return _latency > 0; }
  void count_hold() { _latency--; }
  std::shared_ptr<Instruction>& get_current_inst() { return _current_inst; }
  // The requests the DMA it holds sends this cycle, at most `nr_req`: the width of the path between the chip's memory
  // side and the spad.
  std::shared_ptr<std::vector<mem_fetch*>> get_memory_access(cycle_type core_cycle, int nr_req);
  uint32_t generate_mem_access_id();
  const uint32_t get_max_dim() { return _max_dim; }

 protected:
  int64_t spad_word_bytes(Instruction& inst) const;
  uint32_t _id;
  const uint32_t _max_dim = 4;
  std::shared_ptr<Instruction> _current_inst;
  uint32_t _dram_req_size;
  uint32_t _tile_size_x=0;
  uint32_t _tile_size_y=0;
  size_t _tile_idx_stride=1;
  uint32_t _tile_idx;
  bool _finished=true;
  bool _l2_datacache_enabled = false;
  std::queue<mem_fetch*> _pending_accesses;
  bool _generated_once = false;
  uint32_t _latency = 0;
  int64_t _word_lanes, _word_bytes_per_lane;   // a word of the spad (SimulationConfig::spad_word_lanes)
  int64_t _path_bytes = 0;                     // the DMA it holds: what the path carries for it, whole spad words
  int64_t _requests = 0, _sent = 0;            // and its requests, all and sent
  int64_t _cycles = 0;                         // and the cycles it has had the path
};
#endif
