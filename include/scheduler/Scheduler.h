#pragma once
#include "Tile.h"
#include "Common.h"
#include "TileGraph.h"
#include "SimulationConfig.h"
#include <functional>
#include <set>
#include <vector>

class Scheduler {
 public:
  // `kernel_ended` is called as the front kernel, ended, leaves the queue.
  Scheduler(SimulationConfig config, const cycle_type* core_cycle, const uint64_t* core_time, int id,
            std::function<void()> kernel_ended);
  void enqueue_graph(std::unique_ptr<TileGraph> tile_graph);
  // A copy node that runs beside what the stream queues behind it: it starts once what is ahead of it has ended.
  void enqueue_copy(std::unique_ptr<TileGraph> copy);
  // What the stream queues behind this waits until copy `kernel_id`, queued before, has ended.
  void enqueue_copy_done(unsigned int kernel_id);
  void finish_tile(std::shared_ptr<Tile> tile);

  /* For other schedulers */
  virtual std::shared_ptr<Tile> get_tile(int core_id=0, int slot_id=0);
  virtual const std::shared_ptr<Tile> peek_tile(int core_id=0, int slot_id=0, CoreType ctype=CoreType::WS_MESH);
  // The next work-item of a copy under way, EMPTY when none has one for the core.
  const std::shared_ptr<Tile> peek_copy(int core_id);
  std::shared_ptr<Tile> get_copy(int core_id);
  virtual bool empty();
  virtual bool empty(int core_id);
  virtual void refresh_status();

 protected:
  int _id;
  const cycle_type* _core_cycle;
  const uint64_t* _core_time;
  // What the stream runs in order: a kernel, the start of a copy, or (no graph) the wait for copy `copy_id`.
  struct Entry {
    std::unique_ptr<TileGraph> graph;
    bool copy = false;
    unsigned int copy_id = 0;
  };
  TileGraph* front_kernel() { return _queue.empty() || _queue.front().copy ? nullptr : _queue.front().graph.get(); }
  TileGraph* copy_with_work(int core_id);
  void report_end(TileGraph& graph);
  std::deque<Entry> _queue;
  std::vector<std::unique_ptr<TileGraph>> _copies;   // under way, beside the front kernel
  std::set<unsigned int> _copy_ids;                  // every copy queued so far
  SimulationConfig _config;
  std::function<void()> _kernel_ended;
};