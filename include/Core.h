#pragma once
#include <unordered_set>
#include <map>
#include <memory>
#include <queue>
#include <vector>
#include <fmt/core.h>
#include <fmt/ranges.h>

#include "Dram.h"
#include "Tile.h"
#include "SimulationConfig.h"
#include "DMA.h"
#include "TraceLogTags.h"
#include "UnitTable.h"

/** Log tag kind for Core::finish_instruction (see TraceLogTag names in TraceLogTags.h). */
enum class InstFinishTraceTag {
  Fnshed,
  DmaIssueComplete,
  DmaRespComplete,
};

// A timed effect due at a cycle: release a MEMORY_BAR, end a DMA's ready latency, or count a load's `elements` that
// a response delivered once the ready latency after it ran out.
struct DueAction {
  enum Kind { WakeBar, LoadReady, StoreDrained, Delivered } kind;
  std::shared_ptr<Instruction> inst;
  int64_t elements = 0;
};

class Core {
 public:
  Core(uint32_t id, SimulationConfig config);
  ~Core()=default;
  virtual bool running();
  // True if this core has work actively in flight (DMA / compute / queues)
  // that will produce a future finish event -- i.e. running() minus "tiles waiting".
  // Used by the frozen-state guard.
  bool has_inflight();
  // Frozen-state guard report: each work-item's head pc and opcode, and its blocker.
  void print_work_items() const;
  virtual bool can_issue(const std::shared_ptr<Tile>& op);
  bool can_hold(const std::shared_ptr<Tile>& op) const;
  void issue_copy(std::shared_ptr<Tile> op);
  int max_dispatch(const std::shared_ptr<Tile>& op) const;
  virtual void issue(std::shared_ptr<Tile> tile);
  virtual std::shared_ptr<Tile> pop_finished_tile();
  virtual void cycle();
  virtual void print_stats();
  virtual void print_current_stats();
  virtual void finish_instruction(std::shared_ptr<Instruction>& inst,
                                  InstFinishTraceTag tag = InstFinishTraceTag::Fnshed);
  virtual bool has_memory_request();
  virtual void pop_memory_request();
  virtual mem_fetch* top_memory_request() { return _request_queue.front(); }
  virtual void push_memory_response(mem_fetch* response);
  void inc_numa_local_access() { _stat_numa_local_access++; }
  void inc_numa_remote_access() { _stat_numa_remote_access++; }
  // --unit_table: sum each completed compute's per-unit admissions on this core.
  void set_unit_table(const UnitTable* t) {
    _unit_table = t;
    _stat_unit_admitted.resize(t->num_units(), 0);
    _stat_tot_unit_admitted.resize(t->num_units(), 0);
    _stat_unit_spread.resize(t->num_units(), 0.0);
    _stat_tot_unit_spread.resize(t->num_units(), 0.0);
    _stat_tot_unit_credit.resize(t->num_units(), 0.0);
  }
  const std::vector<uint64_t>& get_tot_unit_admitted() const { return _stat_tot_unit_admitted; }
  cycle_type get_core_cycle() const { return _core_cycle; }


 protected:
  void dma_cycle();
  void compute_cycle();
  bool issue_head(Tile& tile);   // in-order issue of one work-item's head (see Core.cc)
  void vu_cycle();
  void retire_compute();   // the compute that finishes this cycle (see Core.cc)
  void update_stats();
  // Called once per finished instruction; counts a compute's tile into the unit table, and into
  // _stat_tot_unit_credit, against which the periodic credit is checked.
  void count_unit_admitted(const std::shared_ptr<Instruction>& inst) {
    if (!_unit_table || inst->get_opcode() != Opcode::COMP) return;
    _unit_table->accumulate(inst->get_tile_id(), _stat_unit_admitted);
    _unit_table->accumulate(inst->get_tile_id(), 1.0, _stat_tot_unit_credit);
  }
  // Periodic --unit_table credit: a compute with unit rows spreads its tile's admissions
  // evenly over its execution window [finish - compute_cycle, finish); a zero-length
  // window credits the interval being accumulated now.
  void record_unit_window(const std::shared_ptr<Instruction>& inst);
  // Credit every recorded window's share of [lo, hi) into _stat_unit_spread; drop windows ended by hi.
  void credit_unit_windows(cycle_type lo, cycle_type hi);
  // A work-item ended: the spad it took when it entered is free again.
  void release_spad(const std::shared_ptr<Tile>& tile);
  void process_due_events();   // drain _due_events due this cycle
  // One of the DMA engine's two threads. It sends the DMAs it was issued one at a time, in the order they issued.
  struct DmaThread {
    DMA dma;
    std::queue<std::shared_ptr<Instruction>> issued;
    bool empty() { return dma.empty() && issued.empty(); }
  };
  bool ready_to_send(DmaThread& thread);
  bool next_dma(DmaThread& thread);
  void start_dma(DmaThread& thread, std::shared_ptr<Instruction> inst, uint32_t latency);
  void apply_due(const DueAction& a);
  void release_wait(std::shared_ptr<Instruction>& bar);

  /* Core id & config file */
  const uint32_t _id;
  const SimulationConfig _config;

  /* DMA Unit */
  DmaThread _kernel_dmas;
  DmaThread _copy_dmas;       // of the copies beside the kernels
  bool _copy_sent = false;    // the last requests sent were a copy's: the kernel's go next, if it has some

  /* cycle */
  cycle_type _core_cycle;
  cycle_type _stat_tot_vu_compute_cycle = 0;
  cycle_type _stat_tot_dma_cycle = 0;
  cycle_type _stat_tot_dma_idle_cycle = 0;
  cycle_type _stat_tot_vu_compute_idle_cycle = 0;
  std::vector<uint64_t> _stat_inst_count;
  std::vector<uint64_t> _stat_tot_skipped_inst;
  uint64_t _stat_tot_mem_response = 0;
  uint64_t _stat_numa_local_access = 0;
  uint64_t _stat_numa_remote_access = 0;
  const UnitTable* _unit_table = nullptr;
  std::vector<uint64_t> _stat_unit_admitted;
  std::vector<uint64_t> _stat_tot_unit_admitted;
  struct UnitWindow { cycle_type start, end; int64_t tile_id; };
  std::vector<double> _stat_tot_unit_credit;   // admissions of the finished computes
  std::vector<UnitWindow> _unit_windows;
  std::vector<double> _stat_unit_spread;       // this interval's time-spread credit
  std::vector<double> _stat_tot_unit_spread;   // summed over the printed intervals
  cycle_type _unit_spread_from = 0;            // start of the interval being accumulated

  cycle_type _stat_vu_compute_cycle = 0;
  cycle_type _stat_dma_cycle = 0;
  cycle_type _stat_dma_idle_cycle = 0;
  cycle_type _stat_vu_compute_idle_cycle = 0;
  uint64_t _stat_mem_response = 0;

  std::vector<std::shared_ptr<Tile>> _tiles;
  size_t _issue_next = 0;   // index in _tiles of the work-item whose turn it is to issue first
  std::queue<std::shared_ptr<Tile>> _finished_tiles;

  // The compute in the core's compute unit, null when it is idle. One compute at a time per core: a compute with
  // cycles is held at its work-item's head until this one finished; a compute of 0 cycles takes no unit.
  std::shared_ptr<Instruction> _computing;

  std::unordered_map<Instruction*, std::shared_ptr<Instruction>> _dma_waiting_queue;
  std::vector<std::shared_ptr<Instruction>> _dma_finished_queue;
  // Responses of loads whose elements count on their semaphores in the next dma_cycle, as a load's last response
  // completes it there (_dma_finished_queue).
  std::vector<std::pair<std::shared_ptr<Instruction>, int64_t>> _delivered;
  /* Interconnect queue */
  std::queue<mem_fetch*> _request_queue;

  // A lane's spad: the bytes the work-items in flight state, and the limit (0: none).
  size_t _spad_used = 0;
  int _copies = 0;   // work-items in flight that are a copy's
  size_t _spad_capacity = 0;
  std::multimap<cycle_type, DueAction> _due_events;
  uint64_t _dma_ready_pending = 0;   // DMAs whose data is done and whose ready latency is still running
};