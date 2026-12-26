#include "Scheduler.h"
#include "Result.h"

namespace {
std::shared_ptr<Tile> no_tile() { return std::make_shared<Tile>(Tile(Tile::Status::EMPTY)); }
}  // namespace

Scheduler::Scheduler(SimulationConfig config, const cycle_type* core_cycle, const uint64_t* core_time, int id,
                     std::function<void()> kernel_ended)
    : _id(id), _config(config), _core_cycle(core_cycle), _core_time(core_time),
      _kernel_ended(std::move(kernel_ended)) {
}

void Scheduler::enqueue_graph(std::unique_ptr<TileGraph> tile_graph) {
  _queue.push_back({std::move(tile_graph)});
  refresh_status();
}

void Scheduler::enqueue_copy(std::unique_ptr<TileGraph> copy) {
  _copy_ids.insert(copy->get_kernel_id());
  _queue.push_back({std::move(copy), true});
  refresh_status();
}

void Scheduler::enqueue_copy_done(unsigned int kernel_id) {
  if (!_copy_ids.count(kernel_id))
    throw std::runtime_error(fmt::format("COPY_DONE names {}, which no COPY_START before it on stream {} queued",
                                         kernel_id, _id));
  _queue.push_back({nullptr, false, kernel_id});
  refresh_status();
}

// A work-item that finished is the front kernel's or that of a copy under way: only those hand out work-items.
void Scheduler::finish_tile(std::shared_ptr<Tile> tile) {
  KernelProgress* owner = &tile->get_owner()->progress();
  bool known = front_kernel() && owner == &front_kernel()->progress();
  for (const auto& copy : _copies) known = known || owner == &copy->progress();
  if (!known) {
    spdlog::error("[Scheduler {}] a work-item finished that neither the front kernel nor a copy handed out", _id);
    exit(EXIT_FAILURE);
  }
  tile->get_owner()->finish_tile(tile);
  owner->tiles--;
  refresh_status();
}

// The front kernel leaves the queue once it has ended (TileGraph::is_finished).
const std::shared_ptr<Tile> Scheduler::peek_tile(int core_id, int slot_id, CoreType ctype) {
  refresh_status();
  TileGraph* kernel = front_kernel();
  if (!kernel || kernel->get_arrival_time() > *_core_cycle || ctype != CoreType::WS_MESH) return no_tile();
  if (!kernel->lanes_moved(*_core_cycle)) return no_tile();
  return kernel->peek_tile(core_id, slot_id);
}

// The front kernel hands out a work-item: it is in flight until finish_tile, and the first one sets the start time.
std::shared_ptr<Tile> Scheduler::get_tile(int core_id, int slot_id) {
  TileGraph* kernel = front_kernel();
  if (!kernel) return no_tile();
  std::shared_ptr<Tile> tile = kernel->get_tile(core_id, slot_id);
  if (tile->get_status() != Tile::Status::EMPTY) {
    kernel->progress().tiles++;
    if (kernel->get_start_time() == 0) kernel->set_start_time(*_core_cycle);
  }
  refresh_status();
  return tile;
}

TileGraph* Scheduler::copy_with_work(int core_id) {
  for (const auto& copy : _copies)
    if (copy->lanes_moved(*_core_cycle) && copy->peek_tile(core_id, 0)->get_status() != Tile::Status::EMPTY)
      return copy.get();
  return nullptr;
}

const std::shared_ptr<Tile> Scheduler::peek_copy(int core_id) {
  TileGraph* copy = copy_with_work(core_id);
  return copy ? copy->peek_tile(core_id, 0) : no_tile();
}

std::shared_ptr<Tile> Scheduler::get_copy(int core_id) {
  TileGraph* copy = copy_with_work(core_id);
  if (!copy) return no_tile();
  copy->progress().tiles++;
  if (copy->get_start_time() == 0) copy->set_start_time(*_core_cycle);
  return copy->get_tile(core_id, 0);
}

bool Scheduler::empty() {
  return _queue.empty() && _copies.empty();
}

// A kernel queued behind the front one, a copy and a wait for one are work for the core as well.
bool Scheduler::empty(int core_id) {
  for (const auto& entry : _queue)
    if (!entry.graph || !entry.graph->empty(core_id)) return false;
  for (const auto& copy : _copies)
    if (!copy->empty(core_id)) return false;
  return true;
}

void Scheduler::report_end(TileGraph& graph) {
  unsigned int kernel_id = graph.get_kernel_id();
  // Fallback to arrival_time if start_time was not recorded
  cycle_type start_time = graph.get_start_time() > 0 ? graph.get_start_time() : graph.get_arrival_time();
  spdlog::info("[Scheduler {}] Kernel {} has completed - TOG path: {} operation: {} finished at cycle {}",
               _id, kernel_id, graph.get_graph_path(), graph.get_name(), *_core_cycle);
  spdlog::info("[Scheduler {}] Kernel {} execution summary - Started at: {} cycles, Total compute time: {} cycles",
               _id, kernel_id, start_time, *_core_cycle - start_time);
  result().kernel({_id, kernel_id, (uint64_t)start_time, (uint64_t)*_core_cycle});
}

// Ends the copies and the kernel that have finished, and takes the stream on to its next kernel: a copy it reaches
// starts, and a wait it reaches holds it while its copy is under way.
void Scheduler::refresh_status() {
  for (auto it = _copies.begin(); it != _copies.end();) {
    if (!(*it)->is_finished()) { ++it; continue; }
    report_end(**it);
    it = _copies.erase(it);
  }
  while (!_queue.empty()) {
    Entry& front = _queue.front();
    if (front.copy) {
      if (front.graph->get_arrival_time() > *_core_cycle) return;
      _copies.push_back(std::move(front.graph));
    } else if (!front.graph) {
      for (const auto& copy : _copies)
        if (copy->get_kernel_id() == front.copy_id) return;
    } else {
      if (!front.graph->is_finished()) return;
      report_end(*front.graph);
      _kernel_ended();
    }
    _queue.pop_front();
  }
}
