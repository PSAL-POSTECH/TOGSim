#include "Core.h"
#include "CoreTraceLog.h"
#include "Result.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>

Core::Core(uint32_t id, SimulationConfig config)
    : _id(id),
      _config(config),
      _core_cycle(0),
      _stat_dma_cycle(0),
      _dma_threads{DmaThread{DMA(id, config), {}}, DmaThread{DMA(id, config), {}}} {
  _stat_inst_count.resize(static_cast<size_t>(Opcode::COUNT), 0);
  _stat_tot_skipped_inst.resize(static_cast<size_t>(Opcode::COUNT), 0);
  _spad_capacity = config.spad_bytes_per_lane;  // 0 = no limit
}

void Core::apply_due(const DueAction& a) {
  switch (a.kind) {
    case DueAction::WakeBar: {     // its semaphore counted its bytes in the cycle before
      auto bar = a.inst;
      release_wait(bar);
      break;
    }
    case DueAction::Delivered:     // a load's ready latency after a response ran out: its bytes count from now on
      _dma_ready_pending--;
      _delivered.push_back({a.inst, a.elements});
      break;
    case DueAction::LoadReady:     // a load's ready latency ran out: it completes as its last data had just come
      _dma_ready_pending--;
      _dma_finished_queue.push_back(a.inst);
      break;
    case DueAction::StoreDrained:  // a store's ready latency ran out; only its kernel's end waited for it
      _dma_ready_pending--;
      a.kernel->stores--;
      break;
  }
}

// A wait whose semaphore counts its bytes lets its work-item go on, and takes its consume from the semaphore.
void Core::release_wait(std::shared_ptr<Instruction>& bar) {
  bar->semaphore().bytes -= bar->get_consume();
  finish_instruction(bar);
}

void Core::process_due_events() {
  while (!_due_events.empty() && _due_events.begin()->first <= _core_cycle) {
    apply_due(_due_events.begin()->second);
    _due_events.erase(_due_events.begin());
  }
}

// Two work-items in flight when twice the spad `op` states fits a lane's spad, else one.
int Core::max_dispatch(const std::shared_ptr<Tile>& op) const {
  if (!_spad_capacity) return 2;
  return 2 * op->get_spad() > _spad_capacity ? 1 : 2;
}

// A work-item enters while its spad fits and, if it occupies a dispatch slot, fewer than max_dispatch(op) are taken.
bool Core::can_issue(const std::shared_ptr<Tile>& op) {
  return (!op->occupies_slot || _slots_used < max_dispatch(op)) && fits_scratchpad(op);
}

// The spad `op` states fits beside that of the work-items in flight.
bool Core::fits_scratchpad(const std::shared_ptr<Tile>& op) const {
  return !_spad_capacity || _spad_used + op->get_spad() <= _spad_capacity;
}

// A work-item takes the spad it states, and its dispatch slot, when it enters; both are free again when it ends.
void Core::issue(std::shared_ptr<Tile> op) {
  _spad_used += op->get_spad();
  _slots_used += op->occupies_slot;
  if (op->get_instructions().size())
    core_trace_log::trace_tile_scheduled(_core_cycle, _id,
                                         TraceLogTag::pad15(TraceLogTag::kTileScheduled),
                                         op->get_spad(), max_dispatch(op));
  _tiles.push_back(std::move(op));
}

void Core::release_spad(const std::shared_ptr<Tile>& tile) {
  _spad_used -= tile->get_spad();
}

std::shared_ptr<Tile> Core::pop_finished_tile() {
  std::shared_ptr<Tile> result = std::make_unique<Tile>(Tile(Tile::Status::EMPTY));
  if (_finished_tiles.size() > 0) {
    result = std::move(_finished_tiles.front());
    _finished_tiles.pop();
  }
  return result;
}

void Core::vu_cycle() {
  // Count the cycle: active when a compute is in the unit, idle otherwise. A compute of c cycles issued at t is in
  // the unit in cycles t to t+c-1, c active cycles (retire_compute takes it out at t+c), and active + idle is the
  // core's cycles. An asynchronous kernel's compute is not in the unit.
  if (_computing[0])
    _stat_vu_compute_cycle++;
  else
    _stat_vu_compute_idle_cycle++;
}

void Core::compute_cycle() {
  vu_cycle();
}

// A compute issued at t with c cycles finishes at t+c, before that cycle's issue: its work-item's next instruction
// may issue at t+c, the cycle another work-item's compute may take the unit.
void Core::retire_compute() {
  for (std::shared_ptr<Instruction>& compute : _computing)
    if (compute && compute->finish_cycle <= _core_cycle) {
      finish_instruction(compute);
      compute.reset();
    }
}

// Hand `inst` to a thread of the DMA engine, which holds it `latency` cycles before its first request.
void Core::start_dma(DmaThread& thread, std::shared_ptr<Instruction> inst, uint32_t latency) {
  if (latency && core_trace_log::trace_enabled())
    core_trace_log::trace_instruction_line(_core_cycle, _id, TraceLogTag::pad15(TraceLogTag::kDmaLatency),
                                           inst->get_global_inst_id(),
                                           core_trace_log::format_dma_latency_line(*inst, latency));
  thread.dma.issue_tile(std::move(inst), latency);
}

void Core::dma_cycle() {
  /* The bytes of the responses taken in: they count on their loads' semaphores now, and wake the wait held on one
     that now counts its bytes */
  for (auto& [load, elements] : _delivered) {
    Semaphore& sem = load->semaphore();
    sem.bytes += load->deliver(elements);
    if (sem.waiter && sem.bytes >= sem.waiter->get_wait_bytes())
      _due_events.emplace(_core_cycle, DueAction{DueAction::WakeBar, std::move(sem.waiter)});
  }
  _delivered.clear();

  /* Check finished dma operation */
  while(_dma_finished_queue.size()) {
    std::shared_ptr<Instruction>& instruction = _dma_finished_queue.at(0);
    assert(instruction->get_waiting_request()==0);

    /* A load's data has all arrived */
    if (instruction->is_dma_read()) {
      spdlog::trace(
          "[{}][Core {}] TOG async DMA response (table notify): tag_addr=0x{:016x} global_inst_id={} "
          "subgraph_id={}",
          _core_cycle,
          _id,
          static_cast<uint64_t>(static_cast<uintptr_t>(instruction->get_addr_id())),
          instruction->get_global_inst_id(),
          instruction->subgraph_id);
      finish_instruction(instruction, InstFinishTraceTag::DmaRespComplete);
    }
    _dma_finished_queue.erase(_dma_finished_queue.begin());
  }

  for (DmaThread& thread : _dma_threads) advance(thread);
  DmaThread* granted = grant_dma_thread();
  if (!granted) {
    _stat_dma_idle_cycle++;
    return;
  }
  /* Generate memfetch */
  auto access_vec = granted->dma.get_memory_access(_core_cycle, _config.icnt_injection_ports_per_core);
  for (auto access : *access_vec) {
    access->set_start_cycle(_core_cycle);
    _request_queue.push(access);
  }
  _stat_dma_cycle++;
}

// Takes `thread` into this cycle: a DMA held before its first request counts a cycle of its hold, and one whose
// requests are all sent finishes and gives way to the next the thread was issued.
void Core::advance(DmaThread& thread) {
  if (thread.dma.holding()) {
    thread.dma.count_hold();
    return;
  }
  if (!thread.dma.is_finished()) return;
  if (!thread.dma.empty()) finish_dma(thread);
  if (thread.issued.empty()) return;
  std::shared_ptr<Instruction> next = std::move(thread.issued.front());
  thread.issued.pop();
  if (next->is_scalar_transfer()) return send_scalar_transfer(std::move(next));
  const uint32_t latency = next->is_dma_read() ? _config.dma_load_latency : _config.dma_store_latency;
  start_dma(thread, std::move(next), latency);
}

// A transfer to the scalar memory has no request to send: it takes the engine this cycle, and its bytes count on its
// semaphore dma_scalar_ready_cycles later, waited and not held as a load's ready latency.
void Core::send_scalar_transfer(std::shared_ptr<Instruction> inst) {
  int64_t elements = 1;
  for (size_t extent : inst->get_tile_size()) elements *= (int64_t)extent;
  finish_instruction(inst);
  if (_config.dma_scalar_ready_cycles) {
    _dma_ready_pending++;
    _due_events.emplace(_core_cycle + _config.dma_scalar_ready_cycles,
                        DueAction{DueAction::Delivered, std::move(inst), elements});
  } else
    _delivered.push_back({std::move(inst), elements});
}

// The thread that sends requests this cycle: the first that has some, null when none does. So an asynchronous kernel's
// thread 1 sends only in the cycles in which thread 0 has nothing to send.
DmaThread* Core::grant_dma_thread() {
  for (DmaThread& thread : _dma_threads)
    if (thread.has_pending()) return &thread;
  return nullptr;
}

// The DMA `thread` holds has sent all its requests: it now waits for their responses.
void Core::finish_dma(DmaThread& thread) {
  std::shared_ptr<Instruction> finished_inst = std::move(thread.dma.get_current_inst());
  if (finished_inst->is_dma_write()) {
    /* Only DMA write operation is finished! A store is asynchronous: its work-item goes on (and its
       dispatch slot frees) once the requests are out, and its ready latency only holds its kernel's end
       or the barrier behind it, so it shows between kernels, not between the work-items beside it. */
    if (_config.dma_store_ready_cycles) {
      KernelProgress& kernel = static_cast<Tile*>(finished_inst->get_owner())->get_owner()->progress();
      _dma_ready_pending++;
      kernel.stores++;
      _due_events.emplace(_core_cycle + _config.dma_store_ready_cycles,
                          DueAction{DueAction::StoreDrained, nullptr, 0, &kernel});
    }
    finish_instruction(finished_inst);
  } else if (finished_inst->is_dma_read()) {
    /* A load is done once its requests are sent; see TraceLogTag::kAsyncDmaAllRequestsIssued */
    finish_instruction(finished_inst, InstFinishTraceTag::DmaIssueComplete);
  } else {
    core_trace_log::log_error_dma_instruction_invalid(_core_cycle, _id);
    exit(EXIT_FAILURE);
  }
  /*Pass to waiting queue */
  _dma_waiting_queue[finished_inst.get()] = std::move(finished_inst);
}

// In-order issue of one work-item: its head issues when no blocker is pending and its unit
// takes it. A compute with cycles waits for the compute in flight (another work-item's) and,
// once issued, blocks its work-item until it finishes; an asynchronous kernel's waits for those
// of asynchronous kernels only, and none waits for it. A DMA always goes to its thread's queue
// and the work-item goes on; a wait issues once its loads have sent their requests, and blocks
// its work-item until its semaphore counts its bytes (it finishes at once if it does). A zero-cycle compute finishes
// at issue and does not take the core's issue slot: the next head is tried in the same
// cycle. True if an instruction took the slot.
bool Core::issue_head(Tile& tile) {
  auto& program = tile.get_instructions();
  while (tile.pc < program.size() && !tile.blocked()) {
    std::shared_ptr<Instruction>& inst = program[tile.pc];

    switch (inst->get_opcode()) {
      case Opcode::MOVSCALAR:
      case Opcode::MOVIN:
        if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                                 _id,
                                                 TraceLogTag::pad15(TraceLogTag::kInstructionIssued),
                                                 inst->get_global_inst_id(),
                                                 core_trace_log::format_dma_inst_issued_trace_line(
                                                     *inst));
        _dma_threads.at(tile.dma_thread).issued.push(inst);
        break;
      case Opcode::MOVOUT:
        if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                                 _id,
                                                 TraceLogTag::pad15(TraceLogTag::kInstructionIssued),
                                                 inst->get_global_inst_id(),
                                                 core_trace_log::format_dma_inst_issued_trace_line(
                                                     *inst));
        _dma_threads.at(tile.dma_thread).issued.push(inst);
        break;
      case Opcode::COMP: {
        std::shared_ptr<Instruction>& computing = _computing.at(tile.dma_thread);
        if (inst->get_compute_cycle() > 0 && computing) return false;
        inst->finish_cycle = _core_cycle + inst->get_compute_cycle();
        record_unit_window(inst);
        if (inst->get_compute_cycle() == 0) {   // finishes at issue, takes no slot
          inst->finish_instruction();
          count_unit_admitted(inst);
          tile.inc_finished_inst();
          _stat_tot_skipped_inst.at(static_cast<size_t>(inst->get_opcode()))++;
          tile.pc++;
          continue;
        }
        if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                                 _id,
                                                 TraceLogTag::pad15(TraceLogTag::kInstructionIssued),
                                                 inst->get_global_inst_id(),
                                                 core_trace_log::format_instruction_detail_line(*inst));
        computing = inst;
        break;
      }
      case Opcode::MEMORY_BAR: {
        if (!inst->waited_loads_sent()) return false;
        Semaphore& sem = inst->semaphore();
        if (sem.bytes >= inst->get_wait_bytes()) release_wait(inst);
        else sem.waiter = inst;
        if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                                 _id,
                                                 TraceLogTag::pad15(TraceLogTag::kInstructionIssued),
                                                 inst->get_global_inst_id(),
                                                 core_trace_log::format_instruction_detail_line(*inst));
        break;
      }
      default:
        core_trace_log::log_error_undefined_opcode();
        exit(EXIT_FAILURE);
    }

    // Issued: a compute that has not finished, or a wait whose semaphore does not count its bytes, blocks the next
    // head.
    const auto op = inst->get_opcode();
    if ((op == Opcode::MEMORY_BAR || op == Opcode::COMP) && !inst->finished) tile.blocker = inst;
    _stat_inst_count.at(static_cast<size_t>(op))++;
    tile.pc++;
    return true;
  }
  return false;
}

void Core::cycle() {
  /* Run compute unit and DMA unit */
  compute_cycle();
  dma_cycle();

  /* Increase core cycle counter */
  _core_cycle++;

  // What finishes this cycle releases its work-item before the issue: the computes that end now, and the waits
  // whose data arrived in the cycle before (a load's data taken in at t-1 releases its wait at t, as a compute in
  // the unit until t-1 does).
  process_due_events();  // DMA-arrival wakeups and ready latencies due this cycle
  retire_compute();

  // One issue per core per cycle, and the work-items take turns: the scan starts at the one after the work-item that
  // issued last.
  bool issued = false;
  for (size_t k = 0; k < _tiles.size() && !issued; k++) {
    const size_t i = (_issue_next + k) % _tiles.size();
    if ((issued = issue_head(*_tiles[i]))) _issue_next = i + 1;
  }

  // Every work-item whose instructions have all finished ends now, whether or not an instruction issued: its spad
  // and its dispatch slot are free for the next work-item. The simulator dispatches that one before the core's next
  // cycle, so its TILE_SCHEDULED line names this cycle, and its first instruction can issue in the next.
  for (auto it = _tiles.begin(); it != _tiles.end();) {
    if (!(*it)->all_insts_finshed()) { ++it; continue; }
    if ((size_t)(it - _tiles.begin()) < _issue_next) _issue_next--;   // the turn stays with the same work-item
    (*it)->set_status(Tile::Status::FINISH);
    release_spad(*it);
    _slots_used -= (*it)->occupies_slot;
    _finished_tiles.push(std::move(*it));
    it = _tiles.erase(it);
  }
  if(_config.core_print_interval && _core_cycle % _config.core_print_interval == 0) {
    print_current_stats();
  }
}

void Core::finish_instruction(std::shared_ptr<Instruction>& inst, InstFinishTraceTag tag) {
  if (tag == InstFinishTraceTag::DmaRespComplete) {
    if (!inst->finished) {
      core_trace_log::log_error_dram_responses_trace_not_finished(_core_cycle, _id);
      exit(EXIT_FAILURE);
    }
    if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                             _id,
                                             TraceLogTag::pad15(TraceLogTag::kAllDramResponsesReceived),
                                             inst->get_global_inst_id(),
                                             core_trace_log::format_instruction_detail_line(*inst));
    return;
  }
  if (inst->finished) {
    core_trace_log::log_error_instruction_already_finished(_core_cycle, _id,
                                                           opcode_to_string(inst->get_opcode()));
    exit(EXIT_FAILURE);
  }
  inst->finish_instruction();
  count_unit_admitted(inst);
  static_cast<Tile*>(inst->get_owner())->inc_finished_inst();
  const char* trace_tag = (tag == InstFinishTraceTag::DmaIssueComplete)
                              ? TraceLogTag::kAsyncDmaAllRequestsIssued
                              : TraceLogTag::kInstructionFinished;
  if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle,
                                           _id,
                                           TraceLogTag::pad15(trace_tag),
                                           inst->get_global_inst_id(),
                                           core_trace_log::format_instruction_detail_line(*inst));
}

bool Core::has_inflight() {
  // running() without the "_tiles.size() > 0" term: work that will produce a
  // finish event on its own (so the sim is NOT frozen). If this is false but
  // tiles remain, only work-items whose heads cannot issue are left. A DMA in _dma_waiting_queue moves only when a
  // response to a request it sent comes back: one with no request outstanding produces no event (the bridge
  // refuses a DMA of zero elements, which would send none).
  if (_computing[0] || _computing[1]) return true;
  for (const auto& [inst, dma] : _dma_waiting_queue)
    if (dma->get_waiting_request()) return true;
  if (!_dma_finished_queue.empty() || !_delivered.empty()) return true;
  if (_dma_ready_pending) return true;
  for (const DmaThread& thread : _dma_threads)
    if (!thread.empty()) return true;
  return false;
}

void Core::print_work_items() const {
  for (size_t i = 0; i < _tiles.size(); i++) {
    const Tile& tile = *_tiles[i];
    Instruction* head = tile.head();
    const std::string blocker = tile.blocker
        ? fmt::format("{} #{}{}", opcode_to_string(tile.blocker->get_opcode()), tile.blocker->get_global_inst_id(),
                      tile.blocker->finished ? " (finished)" : "")
        : std::string("none");
    if (head)
      spdlog::error("[Simulator]   core {} work-item {}: head pc {} of {}: {} #{}; blocker {}",
                    _id, i, tile.pc, tile.get_instructions().size(), opcode_to_string(head->get_opcode()),
                    head->get_global_inst_id(), blocker);
    else
      spdlog::error("[Simulator]   core {} work-item {}: all {} instructions issued; blocker {}",
                    _id, i, tile.get_instructions().size(), blocker);
  }
}

bool Core::running() {
  bool running = false;
  running = running || _tiles.size() > 0;
  running = running || _computing[0] || _computing[1];
  running = running || !_dma_waiting_queue.empty() || !_dma_finished_queue.empty() || !_delivered.empty();
  running = running || _dma_ready_pending;
  for (const DmaThread& thread : _dma_threads) running = running || !thread.empty();
  return running;
}

bool Core::has_memory_request() {
  return !_request_queue.empty();
}

void Core::pop_memory_request() {
  _request_queue.pop();
}

void Core::push_memory_response(mem_fetch* response) {
  Instruction* owner_inst = static_cast<Instruction*>(response->get_custom_data());
  assert(owner_inst->get_waiting_request());

  if (!owner_inst->got_first_response()) {   // first data of this load arrived
    owner_inst->mark_first_response();
    if (core_trace_log::trace_enabled()) core_trace_log::trace_instruction_line(_core_cycle, _id,
        TraceLogTag::pad15(TraceLogTag::kFirstDramResponse),
        owner_inst->get_global_inst_id(),
        core_trace_log::format_instruction_detail_line(*owner_inst));
  }
  if (owner_inst->is_dma_read()) {   // its elements count on its semaphore after the load's ready latency
    std::shared_ptr<Instruction> load = owner_inst->shared_from_this();
    if (_config.dma_load_ready_cycles) {
      _dma_ready_pending++;
      _due_events.emplace(_core_cycle + _config.dma_load_ready_cycles,
                          DueAction{DueAction::Delivered, std::move(load), response->get_elements()});
    } else
      _delivered.push_back({std::move(load), response->get_elements()});
  }
  owner_inst->dec_waiting_request();
  if (!owner_inst->get_waiting_request()) {
    auto it = _dma_waiting_queue.find(owner_inst);
    if (it != _dma_waiting_queue.end()) {
      std::shared_ptr<Instruction> moved_inst = std::move(it->second);
      _dma_waiting_queue.erase(it);
      if (moved_inst->is_dma_read() && _config.dma_load_ready_cycles) {
        // A load completes its ready latency after its last data: waited, not occupied, so the latencies of
        // loads in flight together overlap and a chain of loads pays one each (tpu-perf-archive data/v6e/dma).
        _dma_ready_pending++;
        _due_events.emplace(_core_cycle + _config.dma_load_ready_cycles,
                            DueAction{DueAction::LoadReady, std::move(moved_inst)});
      } else
        _dma_finished_queue.push_back(std::move(moved_inst));
    } else {
      assert(true || "Can't happend...!");
    }
  }
  _stat_mem_response++;
  delete response;
}

void Core::print_stats() {
  update_stats();
  spdlog::info("===== Instructions count =====");
  for (int i = 0; i < static_cast<size_t>(Opcode::COUNT); i++) {
    auto opcode  = static_cast<Opcode>(i);
    auto inst = _stat_inst_count.at(i);
    auto skipped = _stat_tot_skipped_inst.at(i);
    auto name = opcode_to_string(opcode);
    if (opcode == Opcode::MOVSCALAR && !inst) continue;   // listed only where there is one

    if (skipped)
      spdlog::info("Core [{}] : {:8} inst_count: {}, skipped inst_count: {}", _id, name, inst, skipped);
    else
      spdlog::info("Core [{}] : {:8} inst_count: {}", _id, name, inst);
  }
  spdlog::info("========= Core stat =========");
  bool units_ok = true;
  if (_unit_table) {
    for (size_t u = 0; u < _unit_table->num_units(); u++)
      units_ok = _unit_table->print(fmt::format("Core [{}]", _id), u, _stat_tot_unit_admitted.at(u), _core_cycle, true)
                 && units_ok;
  }
  float dram_bw = _config.dram_req_size * _stat_tot_mem_response * _config.core_freq_mhz / (_core_cycle * 1000); // B/cycle
  spdlog::info("Core [{}] : DMA active_cycles: {}, DMA idle_cycles: {}, DRAM BW: {:.3f} GB/s ({} responses)", _id, _stat_tot_dma_cycle, _stat_tot_dma_idle_cycle, dram_bw, _stat_tot_mem_response);
  result().dma(_id, {_stat_tot_dma_cycle, _stat_tot_dma_idle_cycle, dram_bw, _stat_tot_mem_response});
  if (!_unit_table) {
    spdlog::info("Core [{}] : Vector unit utilization(%): {:.2f}, active cycle: {}, idle_cycle: {}", _id,
      static_cast<float>(_stat_tot_vu_compute_cycle * 100) / _core_cycle, _stat_tot_vu_compute_cycle, _stat_tot_vu_compute_idle_cycle);
    result().unit(fmt::format("Core [{}]", _id), "Vector unit",
                  static_cast<float>(_stat_tot_vu_compute_cycle * 100) / _core_cycle, _stat_tot_vu_compute_cycle,
                  _stat_tot_vu_compute_idle_cycle);
  }
  spdlog::info("Core [{}] : NUMA local memory: {} requests, remote memory: {} requests", _id, _stat_numa_local_access, _stat_numa_remote_access);
  spdlog::info("Core [{}] : Total_cycles: {}", _id, _core_cycle);
  result().core_cycles(_id, _core_cycle);
  if (!units_ok) {
    spdlog::error("[TOGSim] --unit_table: a unit admitted more than its capacity allows");
    exit(EXIT_FAILURE);
  }
  if (_unit_table && _config.core_print_interval) {
    credit_unit_windows(_unit_spread_from, _core_cycle);
    bool spread_ok = _unit_windows.empty();
    if (!spread_ok)
      spdlog::error("Core [{}] : {} compute windows end after the run's {} cycles", _id, _unit_windows.size(), _core_cycle);
    for (size_t u = 0; u < _unit_table->num_units(); u++) {
      const double spread = _stat_tot_unit_spread.at(u) + _stat_unit_spread.at(u);
      const double admitted = _stat_tot_unit_credit.at(u);
      if (std::fabs(spread - admitted) <= 1e-6 * std::max(1.0, admitted)) continue;
      spdlog::error("Core [{}] : {} periodic credit sums to {} but the run admitted {}", _id, _unit_table->unit_name(u), spread, admitted);
      spread_ok = false;
    }
    if (!spread_ok) {
      spdlog::error("[TOGSim] --unit_table: periodic unit credit does not add up to the run's admissions");
      exit(EXIT_FAILURE);
    }
  }
}

void Core::record_unit_window(const std::shared_ptr<Instruction>& inst) {
  if (!_unit_table || !_config.core_print_interval || !_unit_table->has_rows(inst->get_tile_id())) return;
  const cycle_type cc = inst->get_compute_cycle();
  if (cc == 0) {
    _unit_table->accumulate(inst->get_tile_id(), 1.0, _stat_unit_spread);
    return;
  }
  _unit_windows.push_back({inst->finish_cycle - cc, inst->finish_cycle, inst->get_tile_id()});
}

void Core::credit_unit_windows(cycle_type lo, cycle_type hi) {
  for (const auto& w : _unit_windows) {
    const cycle_type a = std::max(w.start, lo), b = std::min(w.end, hi);
    if (b > a) _unit_table->accumulate(w.tile_id, (double)(b - a) / (double)(w.end - w.start), _stat_unit_spread);
  }
  _unit_windows.erase(std::remove_if(_unit_windows.begin(), _unit_windows.end(),
                                     [hi](const UnitWindow& w) { return w.end <= hi; }),
                      _unit_windows.end());
}

void Core::print_current_stats() {
  float dram_bw = _config.dram_req_size * _stat_mem_response * _config.core_freq_mhz / (_config.core_print_interval * 1000); // B/cycle
  auto level = spdlog::level::info;
  if(_id != 0)
    level = spdlog::level::debug;

  spdlog::info("========= Core stat =========");
  bool spread_ok = true;
  if (_unit_table) {
    credit_unit_windows(_unit_spread_from, _core_cycle);
    for (size_t u = 0; u < _unit_table->num_units(); u++) {
      spread_ok = _unit_table->print_spread(fmt::format("Core [{}]", _id), u, _stat_unit_spread.at(u), _config.core_print_interval) && spread_ok;
      _stat_tot_unit_spread.at(u) += _stat_unit_spread.at(u);
      _stat_unit_spread.at(u) = 0.0;
    }
    _unit_spread_from = _core_cycle;
  }
  spdlog::info("Core [{}] : DMA active_cycles: {}, DMA idle_cycles: {}, DRAM BW: {:.3f} GB/s ({} responses)", _id, _stat_dma_cycle, _stat_dma_idle_cycle, dram_bw, _stat_mem_response);
  if (!_unit_table) {
    spdlog::info("Core [{}] : Vector unit Utilization(%): {:.2f}, active_cycles: {}, idle_cycles: {}", _id,
      static_cast<float>(_stat_vu_compute_cycle * 100) / _config.core_print_interval, _stat_vu_compute_cycle, _stat_vu_compute_idle_cycle);
  }
  spdlog::info("Core [{}] : Total_cycles: {}", _id, _core_cycle);
  update_stats();
  if (!spread_ok) {
    spdlog::error("[TOGSim] --unit_table: a unit's periodic credit exceeds its capacity");
    exit(EXIT_FAILURE);
  }
}

void Core::update_stats() {
  _stat_tot_vu_compute_cycle += _stat_vu_compute_cycle;
  _stat_tot_vu_compute_idle_cycle += _stat_vu_compute_idle_cycle;
  _stat_tot_dma_cycle += _stat_dma_cycle;
  _stat_tot_dma_idle_cycle += _stat_dma_idle_cycle;
  _stat_tot_mem_response += +_stat_mem_response;
  for (size_t u = 0; u < _stat_unit_admitted.size(); u++) {
    _stat_tot_unit_admitted[u] += _stat_unit_admitted[u];
    _stat_unit_admitted[u] = 0;
  }

  _stat_vu_compute_cycle = 0;
  _stat_dma_cycle = 0;
  _stat_dma_idle_cycle = 0;
  _stat_vu_compute_idle_cycle = 0;
  _stat_mem_response = 0;
}
