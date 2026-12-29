#pragma once
#include "Tile.h"
#include "Common.h"
#include "TileGraph.h"
#include "SimulationConfig.h"
#include <functional>
#include <optional>
#include <set>
#include <vector>

class Scheduler {
 public:
  // `kernel_ended` is called as a blocking kernel, ended, lets the stream go on, and as a kernel passes a barrier.
  Scheduler(SimulationConfig config, const cycle_type* core_cycle, const uint64_t* core_time, int id,
            std::function<void()> kernel_ended);
  // Queues the launch of a kernel; what the stream queues behind it waits until it has ended if it is `blocking`.
  void enqueue_graph(std::unique_ptr<TileGraph> tile_graph, bool blocking);
  // What the stream queues behind this waits until the asynchronous kernel `kernel_id`, queued before, has ended.
  void enqueue_join(unsigned int kernel_id);
  void finish_tile(std::shared_ptr<Tile> tile);

  /* For other schedulers */
  virtual std::shared_ptr<Tile> get_tile(int core_id, std::optional<int> slot_id,
                                         const std::function<bool(const std::shared_ptr<Tile>&)>& can_issue);
  virtual bool empty();
  virtual bool empty(int core_id);
  virtual void refresh_status();

 protected:
  // A command of the stream. A Launch has the graph of kernel `kernel_id`; a Join names an asynchronous one.
  struct Command {
    enum class Kind { Launch, Join } kind;
    unsigned int kernel_id;
    std::unique_ptr<TileGraph> graph;
    bool blocking = true;
    bool launches_async(unsigned int id) const { return kind == Kind::Launch && !blocking && kernel_id == id; }
  };
  bool held(const Command& next) const;
  bool unjoined(unsigned int kernel_id) const;
  void report_end(TileGraph& graph);

  int _id;
  const cycle_type* _core_cycle;
  const uint64_t* _core_time;
  std::deque<Command> _queue;
  std::vector<Command> _active;
  std::set<unsigned int> _async_ids;
  SimulationConfig _config;
  std::function<void()> _kernel_ended;
};
