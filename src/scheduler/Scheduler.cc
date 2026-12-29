#include "Scheduler.h"
#include "Result.h"
#include <algorithm>

Scheduler::Scheduler(SimulationConfig config, const cycle_type* core_cycle, const uint64_t* core_time, int id,
                     std::function<void()> kernel_ended)
    : _id(id), _config(config), _core_cycle(core_cycle), _core_time(core_time),
      _kernel_ended(std::move(kernel_ended)) {
}

void Scheduler::enqueue_graph(std::unique_ptr<TileGraph> tile_graph, bool blocking) {
  const unsigned int kernel_id = tile_graph->get_kernel_id();
  if (!blocking) {
    if (unjoined(kernel_id))
      throw std::runtime_error(fmt::format("kernel_id {} is that of an asynchronous kernel still under way on stream {}: "
                                           "join it before its kernel_id is launched again", kernel_id, _id));
    _async_ids.insert(kernel_id);
  }
  tile_graph->set_barrier_passed(_kernel_ended);
  _queue.push_back({Command::Kind::Launch, kernel_id, std::move(tile_graph), blocking});
  refresh_status();
}

void Scheduler::enqueue_join(unsigned int kernel_id) {
  if (!_async_ids.count(kernel_id))
    throw std::runtime_error(fmt::format("kernel_id {} names no asynchronous launch before the join on stream {}",
                                         kernel_id, _id));
  _queue.push_back({Command::Kind::Join, kernel_id});
  refresh_status();
}

// Whether an asynchronous launch of `kernel_id` has neither ended nor a join queued behind it.
bool Scheduler::unjoined(unsigned int kernel_id) const {
  bool found = std::any_of(_active.begin(), _active.end(),
                           [&](const Command& launch) { return launch.launches_async(kernel_id); });
  for (const Command& command : _queue) {
    if (command.launches_async(kernel_id)) found = true;
    if (command.kind == Command::Kind::Join && command.kernel_id == kernel_id) found = false;
  }
  return found;
}

// Only the kernels under way hand out work-items (see get_tile), so the one that finishes is of one of them.
void Scheduler::finish_tile(std::shared_ptr<Tile> tile) {
  KernelProgress& progress = tile->get_owner()->progress();
  if (std::none_of(_active.begin(), _active.end(),
                   [&](const Command& launch) { return &launch.graph->progress() == &progress; })) {
    spdlog::error("[Scheduler {}] a work-item finished that no kernel under way handed out", _id);
    exit(EXIT_FAILURE);
  }
  tile->get_owner()->finish_tile(tile);
  progress.tiles--;
  refresh_status();
}

// Hands out the next work-item for core `core_id`, EMPTY if there is none or `can_issue` refuses it: the blocking
// kernel's for dispatch slot `slot_id`, or without a slot the first an asynchronous kernel has. A handed-out
// work-item is in flight until finish_tile, and a kernel's first one sets its start time.
std::shared_ptr<Tile> Scheduler::get_tile(int core_id, std::optional<int> slot_id,
                                          const std::function<bool(const std::shared_ptr<Tile>&)>& can_issue) {
  for (Command& launch : _active) {
    if (launch.blocking != slot_id.has_value()) continue;
    TileGraph& graph = *launch.graph;
    const std::shared_ptr<Tile> next = graph.peek_tile(core_id, slot_id.value_or(0));
    if (next->get_status() == Tile::Status::EMPTY) continue;
    next->occupies_slot = launch.blocking;
    next->dma_thread = launch.blocking ? 0 : 1;
    if (!can_issue(next)) break;
    graph.progress().tiles++;
    if (graph.get_start_time() == 0) graph.set_start_time(*_core_cycle);
    return graph.get_tile(core_id, slot_id.value_or(0));
  }
  return std::make_shared<Tile>(Tile::Status::EMPTY);
}

bool Scheduler::empty() {
  return _queue.empty() && _active.empty();
}

// What waits in the queue, a join included, is work for the core as well as what is under way.
bool Scheduler::empty(int core_id) {
  for (const Command& launch : _active)
    if (!launch.graph->empty(core_id)) return false;
  for (const Command& command : _queue)
    if (command.kind == Command::Kind::Join || !command.graph->empty(core_id)) return false;
  return true;
}

void Scheduler::report_end(TileGraph& graph) {
  const unsigned int kernel_id = graph.get_kernel_id();
  // Fallback to arrival_time if start_time was not recorded
  const cycle_type start_time = graph.get_start_time() > 0 ? graph.get_start_time() : graph.get_arrival_time();
  spdlog::info("[Scheduler {}] Kernel {} has completed - TOG path: {} operation: {} finished at cycle {}",
               _id, kernel_id, graph.get_graph_path(), graph.get_name(), *_core_cycle);
  spdlog::info("[Scheduler {}] Kernel {} execution summary - Started at: {} cycles, Total compute time: {} cycles",
               _id, kernel_id, start_time, *_core_cycle - start_time);
  result().kernel({_id, kernel_id, (uint64_t)start_time, (uint64_t)*_core_cycle});
}

// Whether the stream waits before its command `next`: for the blocking kernel under way, for the arrival of the
// kernel `next` launches, or for the kernel it joins.
bool Scheduler::held(const Command& next) const {
  if (next.kind == Command::Kind::Launch && next.graph->get_arrival_time() > *_core_cycle) return true;
  return std::any_of(_active.begin(), _active.end(), [&](const Command& launch) {
    return launch.blocking || (next.kind == Command::Kind::Join && launch.kernel_id == next.kernel_id);
  });
}

// Ends the kernels under way that have finished, then takes the stream on to the first command that holds it.
void Scheduler::refresh_status() {
  for (auto it = _active.begin(); it != _active.end();) {
    if (!it->graph->is_finished()) { ++it; continue; }
    report_end(*it->graph);
    if (it->blocking) _kernel_ended();
    it = _active.erase(it);
  }
  while (!_queue.empty() && !held(_queue.front())) {
    if (_queue.front().kind == Command::Kind::Launch) _active.push_back(std::move(_queue.front()));
    _queue.pop_front();
  }
}
