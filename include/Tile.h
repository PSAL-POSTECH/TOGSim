#ifndef _TILE_H
#define _TILE_H

#include <memory>
#include <deque>
#include "Instruction.h"

class TileSubGraph;

class Tile : public std::enable_shared_from_this<Tile> {
 public:
  enum class Status {
    INITIALIZED,
    RUNNING,
    FINISH,
    EMPTY,
  };

  Tile(Status status);
  std::shared_ptr<TileSubGraph> get_owner() { return _onwer_graph; }
  void set_owner(std::shared_ptr<TileSubGraph> graph) { _onwer_graph = graph; }
  Status get_status() { return _status; }
  void set_status(Status status) { _status=status; }
  size_t get_ready_counter() { return _ready_counter; }
  void inc_ready_counter(); 
  void dec_ready_counter(); 
  // The most bytes per lane its work-item holds in the spad at once, as its dispatch states: a core takes them when
  // it enters and gives them back when it ends.
  size_t get_spad() const { return _spad; }
  void set_spad(size_t bytes_per_lane) { _spad = bytes_per_lane; }
  int get_inflight() const { return _inflight; }
  void set_inflight(int n) { _inflight = n; }
  void append_instuction(std::shared_ptr<Instruction>& inst);
  void append_child(std::shared_ptr<Tile> child);
  std::vector<std::shared_ptr<Tile>>& get_child_tile () { return _child_tiles; }
  void finish_tile();
  // The work-item's program: its instructions in call order (append_instuction).
  std::deque<std::shared_ptr<Instruction>>& get_instructions() { return _instructions; } 
  const std::deque<std::shared_ptr<Instruction>>& get_instructions() const { return _instructions; }
  // In-order issue: only the head, _instructions[pc], may issue. An issue advances pc;
  // a compute or a wait that has not finished becomes the blocker, and nothing
  // issues until it finishes.
  size_t pc = 0;
  std::shared_ptr<Instruction> blocker;
  // The head, or null once every instruction has issued.
  Instruction* head() const { return pc < _instructions.size() ? _instructions[pc].get() : nullptr; }
  bool blocked() const { return blocker && !blocker->finished; }
  void inc_finished_inst() {
    _nr_finished_insts++;
  };
  bool all_insts_finshed() { return _nr_insts == _nr_finished_insts; }
  void* get_custom_data() { return _custom_data; }
  void set_custom_data(void* custom_data ) { _custom_data = custom_data; }
  
 protected:
  std::shared_ptr<TileSubGraph> _onwer_graph;
  Status _status = Status::EMPTY;
  size_t _spad = 0;
  int _inflight = 0;
  size_t _ready_counter=0;
  size_t _nr_insts = 0;
  size_t _nr_finished_insts = 0;
  std::deque<std::shared_ptr<Instruction>> _instructions;
  std::vector<std::shared_ptr<Tile>> _child_tiles;
  void *_custom_data=NULL;
};

#endif