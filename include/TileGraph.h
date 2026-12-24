#pragma once

#include <memory>
#include <map>
#include <queue>
#include <set>
#include <functional>
#include "Tile.h"
#include "IntervalTree.h"

// What a kernel still has in flight: work-items handed to a core and not finished, and writes of its stores that
// have not yet left the interconnect into a memory partition (mem_fetch::count_until_delivered).
struct KernelProgress {
  int64_t tiles = 0;
  int64_t writes = 0;
};

class TileSubGraph {
 public:
  TileSubGraph();
  void add_tile(std::shared_ptr<Tile> tile);
  void finish_tile(std::shared_ptr<Tile> tile);
  bool is_finished() { return _ready_tile_queue.empty() && _tile_set.empty(); }
  const std::shared_ptr<Tile> peek_tile();
  std::shared_ptr<Tile> get_tile();
  int get_id() { return _id; }
  void set_core_id(int core_id) { _core_id = core_id; }
  int get_core_id() { return _core_id; }
  void init_cache_plan(std::shared_ptr<IntervalTree<unsigned long long,int>> plan) { _cache_plan = plan; }
  bool is_cacheable(unsigned long long start, unsigned long long end) { return _cache_plan->findOverlapping(start, end).size() != 0; }
  void set_progress(std::shared_ptr<KernelProgress> progress) { _progress = std::move(progress); }
  KernelProgress& progress() { return *_progress; }

 protected:
  std::queue<std::shared_ptr<Tile>> _ready_tile_queue;
  std::set<std::shared_ptr<Tile>> _tile_set;
  int _id;
  int _core_id = -1;
  static int _next_id;
  std::shared_ptr<IntervalTree<unsigned long long, int>> _cache_plan;
  std::shared_ptr<KernelProgress> _progress;
};

class TileGraph {
 public:
  TileGraph(std::string path, std::string name) : _path(path), _name(name), _subgraph_vec(), _cpu_graph_map() {}
  void append_subgraph(std::shared_ptr<TileSubGraph> subgraph);

  // On-demand construction: `_pull` materializes the NEXT dispatch tile, or returns
  // nullptr once the TOG is exhausted. allocate_subgraph calls it only when a
  // core needs work, so peak memory is O(tiles in flight), not O(dispatches).
  void set_tile_source(std::function<std::shared_ptr<TileSubGraph>()> pull) {
    _pull = std::move(pull);
  }

  bool empty(int core_id) {
    if (_pull && !_exhausted) return false;    // more tiles can still be made
    if (_vec_index != _subgraph_vec.size()) {
        return false;
    }

    auto it = _cpu_graph_map.find(core_id);
    if (it == _cpu_graph_map.end()) {
        return true;
    }
    for (const auto& pair : it->second) {
        if (pair.second != nullptr) {
            return false;
        }
    }
    return true;
  }
  bool is_finished();
  KernelProgress& progress() { return *_progress; }
  const std::shared_ptr<Tile> peek_tile(int core_id, int slot_id);
  std::shared_ptr<Tile> get_tile(int core_id, int slot_id);
  void allocate_subgraph(int core_id, int slot_id);
  void push_range(std::string loop_idx, std::tuple<int, int, int> range) {
    _loop_index_list.push_back(loop_idx);
    _ranges.push_back(range);
  }
  std::string get_graph_path() { return _path; }
  std::string get_name() { return _name; }
  void set_arrival_time(cycle_type arrival_time) { _arrival_time = arrival_time; }
  cycle_type get_arrival_time() { return _arrival_time; }
  void set_kernel_id(unsigned int kernel_id) { _kernel_id = kernel_id; }
  unsigned int get_kernel_id() { return _kernel_id; }
  void set_start_time(cycle_type start_time) { _start_time = start_time; }
  cycle_type get_start_time() { return _start_time; }
  // The cycles the kernel moves kept tensors between lanes for, from when it is at the front of its stream to its
  // first work-item; whether they are over at `now`, which starts them.
  void set_lane_move(cycle_type cycles) { _lane_move = cycles; }
  bool lanes_moved(cycle_type now) {
    if (_lane_move && !_lanes_moved_at) {
      _lanes_moved_at = now + _lane_move;
      _start_time = now;
    }
    return now >= _lanes_moved_at;
  }
  void init_cache_plan(IntervalTree<unsigned long long, int>::interval_vector it) {
    _cache_plan = std::make_shared<IntervalTree<unsigned long long, int>>(std::move(it));
  }

  class Iterator {
   public:
    Iterator(const std::vector<std::tuple<int, int, int>>& ranges, const std::vector<std::string>& loop_index_list, bool end = false) :
      _ranges(ranges), _loop_index_list(loop_index_list), finished_(end) {
      if (!end)
        for (const auto& range : _ranges)
          indices_.push_back(std::get<0>(range));  // Start with the first element of each range
    }

    Iterator& operator++() {
      for (int i = indices_.size() - 1; i >= 0; --i) {
        int& current = indices_[i];
        int step = std::get<2>(_ranges[i]);
        int end = std::get<1>(_ranges[i]);

        current += step;
        if (current < end)
            return *this;

        // If the current range is exhausted, reset and move to the previous one
        current = std::get<0>(_ranges[i]);
      }

      finished_ = true;  // All ranges are exhausted
      return *this;
    }

    // Inequality operator to check if iteration is done
    bool operator!=(const Iterator& other) const {
      return finished_ != other.finished_;
    }
    std::map<std::string, int> get_indices() {
      std::map<std::string, int> result;
      for (int i=0; i<_loop_index_list.size();i++)
        result[_loop_index_list.at(i)] = indices_.at(i);
      return result;
    }
   private:
    const std::vector<std::string>& _loop_index_list;
    const std::vector<std::tuple<int, int, int>>& _ranges;
    std::vector<int> indices_;
    bool finished_ = false;
  };

  // Begin iterator
  Iterator begin() const {
    return Iterator(_ranges, _loop_index_list);
  }

  // End iterator
  Iterator end() const {
    return Iterator(_ranges, _loop_index_list, true);
  }

 private:
  int _vec_index=0;
  std::function<std::shared_ptr<TileSubGraph>()> _pull;   // empty -> legacy
  bool _exhausted = false;
  bool refill();
  std::string _path;
  std::string _name = "?";
  unsigned int _kernel_id = 0;
  std::vector<std::string> _loop_index_list;
  std::vector<std::tuple<int, int, int>> _ranges;
  std::vector<std::shared_ptr<TileSubGraph>> _subgraph_vec;
  std::map<int, std::map<int, std::shared_ptr<TileSubGraph>>> _cpu_graph_map;
  std::shared_ptr<IntervalTree<unsigned long long, int>> _cache_plan;
  std::shared_ptr<KernelProgress> _progress = std::make_shared<KernelProgress>();
  cycle_type _arrival_time;
  cycle_type _start_time = 0;  // First tile issue time, 0 means not started yet
  cycle_type _lane_move = 0;
  cycle_type _lanes_moved_at = 0;
  static std::shared_ptr<Tile> null_tile;
};