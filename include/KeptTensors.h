#pragma once
// KeptTensors.h -- which lane of the scratchpad holds each element of the tensors a graph keeps there from kernel to
// kernel, and what a launch moves between lanes to read them in the lanes its tiles want.
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "SimulationConfig.h"
#include "togsim_loader.h"

class KeptTensors {
 public:
  explicit KeptTensors(const LaneUnits& units) : _units(units) {}

  // One DMA record of the launch being read, kept (TOGSIM_KEPT_LOAD, TOGSIM_KEPT_STORE) or through DRAM.
  void add(const togsim::TraceRec& t);

  // The launch is read: its stores and what it reads first take their lanes. Returns the bytes its kept loads want in
  // a lane that does not hold them, each element once a lane, and the cycles the cross-lane units take to move them.
  struct Move {
    uint64_t bytes = 0;
    uint64_t cycles = 0;
  };
  Move end_launch();

 private:
  static constexpr int16_t NOWHERE = -1, EVERY_LANE = -2;
  static constexpr uint64_t PAGE = 1 << 16;
  using Page = std::vector<int16_t>;   // the lane of the element that starts at each byte
  int16_t lane_of(uint64_t addr) const;
  void place(uint64_t addr, int16_t lane);
  template <class F>
  void walk(const togsim::TraceRec& t, F&& f) const;

  LaneUnits _units;
  std::unordered_map<uint64_t, Page> _pages;
  std::vector<std::pair<uint64_t, int16_t>> _first;        // what this launch reads that no launch before it placed
  std::vector<togsim::TraceRec> _stores;                   // its kept stores
  std::map<int32_t, std::vector<uint64_t>> _wanted;        // element bits -> address x lanes + lane, as `_sorted` says
  std::map<int32_t, size_t> _sorted;                       // how many at the front of each are in order, once each
};
