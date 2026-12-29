#ifndef DRAM_H
#define DRAM_H
#include <optional>
#include <cstdint>
#include <queue>
#include <utility>

#include "Common.h"
#include "DMA.h"
#include "ramulator2.hh"
#include "Hashing.h"
#include "Cache.h"
#include "DelayQueue.h"
#include "L2Cache.h"
#include "ChannelThreads.h"

class Dram {
 public:
  Dram(SimulationConfig config, cycle_type* core_cycle);
  virtual ~Dram();
  virtual bool running() = 0;
  virtual void cycle() = 0;
  virtual void cache_cycle() = 0;
  virtual bool is_full(uint32_t cid, mem_fetch* request) = 0;
  virtual void push(uint32_t cid, mem_fetch* request) = 0;
  virtual bool is_empty(uint32_t cid) = 0;
  virtual mem_fetch* top(uint32_t cid) = 0;
  virtual void pop(uint32_t cid) = 0;
  uint32_t get_channel_id(mem_fetch* request);
  virtual void print_stat() {}
  virtual void print_cache_stats() {};
  uint32_t get_channels_per_partition() { return _n_ch_per_partition; }
  new_addr_type partition_dram_address(new_addr_type raw_addr) const;
  // A kernel ended or passed a barrier, its writes all in the channels: a barrier enters every channel behind them.
  void push_barriers();

 protected:
  mem_fetch* to_dram(uint32_t ch, bool hold);
  void enter_dram(uint32_t ch, mem_fetch* req);
  bool to_cache(uint32_t ch, mem_fetch* req);
  SimulationConfig _config;
  CacheConfig _m_cache_config;
  uint32_t _n_ch;
  uint32_t _n_partitions;
  uint32_t _n_ch_per_partition;
  uint32_t _req_size;
  int _tx_log2 = 0;
  int _interleave_log2 = 0;
  cycle_type _cycles;
  cycle_type* _core_cycles;
  std::vector<DelayQueue<mem_fetch*>> m_cache_latency_queue;
  std::vector<std::queue<mem_fetch*>> m_from_crossbar_queue;
  std::vector<std::queue<mem_fetch*>> m_to_crossbar_queue;
  std::vector<std::queue<mem_fetch*>> m_to_mem_queue;
  std::vector<L2CacheBase*> _m_caches;
};

class DramRamulator2 : public Dram {
 public:
  static void apply_ramulator_config_to_simulation_config(
      SimulationConfig& cfg, const std::string& ramulator_config_path,
      std::optional<uint32_t> dram_freq_mhz_stated = std::nullopt);

  DramRamulator2(SimulationConfig config, cycle_type *core_cycle);

  virtual bool running() override;
  virtual void cycle() override;
  virtual void cache_cycle() override;
  virtual bool is_full(uint32_t cid, mem_fetch* request) override;
  virtual void push(uint32_t cid, mem_fetch* request) override;
  virtual bool is_empty(uint32_t cid) override;
  virtual mem_fetch* top(uint32_t cid) override;
  virtual void pop(uint32_t cid) override;
  virtual void print_stat() override;
  void print_cache_stats() override;

 private:
  void cycle_channel(uint32_t ch);
  std::vector<std::unique_ptr<Ramulator2>> _mem;
  // Set when the run takes more than one thread: thread t simulates the channels [_n_ch * t / n, _n_ch * (t + 1) / n).
  std::unique_ptr<ChannelThreads> _threads;
  std::vector<uint64_t> _wr_inflight;
  int _tx_ch_log2;
  int _tx_log2;
};

class SimpleDRAM: public Dram {
 public:
  static void apply_yaml_to_simulation_config(ConfigReader& config, SimulationConfig& cfg);

  SimpleDRAM(SimulationConfig config, cycle_type *core_cycle);

  virtual bool running() override;
  virtual void cycle() override;
  virtual void cache_cycle() override;
  virtual bool is_full(uint32_t cid, mem_fetch* request) override;
  virtual void push(uint32_t cid, mem_fetch* request) override;
  virtual bool is_empty(uint32_t cid) override;
  virtual mem_fetch* top(uint32_t cid) override;
  virtual void pop(uint32_t cid) override;
  virtual void print_stat() override;
  void print_cache_stats() override;
 private:
  int _latency = 1;
  std::vector<std::unique_ptr<DelayQueue<mem_fetch*>>> _mem;
  std::vector<double> _bw_credit_bytes;
  double _bytes_per_dram_cycle = 0.;
};

#endif