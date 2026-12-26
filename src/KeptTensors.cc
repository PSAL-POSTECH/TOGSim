#include "KeptTensors.h"

#include <algorithm>
#include <stdexcept>

#include "togsim_runtime.h"

int16_t KeptTensors::lane_of(uint64_t addr) const {
  auto it = _pages.find(addr / PAGE);
  return it == _pages.end() ? NOWHERE : it->second[addr % PAGE];
}

void KeptTensors::place(uint64_t addr, int16_t lane) {
  auto it = _pages.find(addr / PAGE);
  if (it == _pages.end()) {
    if (lane == NOWHERE) return;
    it = _pages.emplace(addr / PAGE, Page(PAGE, NOWHERE)).first;
  }
  it->second[addr % PAGE] = lane;
}

// f(address, lane) of each element of a tile. The lanes ride its axis 0, or, for a tile every lane holds whole, the
// axis of vpu_num_lanes copies that moves no element: each lane then takes them all.
template <class F>
void KeptTensors::walk(const togsim::TraceRec& t, F&& f) const {
  const int32_t n = (int32_t)t.dims.size();
  int32_t copies = 0;
  if (t.element_offsets.empty())
    for (int32_t k = n - 1; k >= 0; k--)
      if (t.dims[k] == (int64_t)_units.lanes && !t.strides[k]) copies = k;
  std::vector<int64_t> at(n, 0);
  int64_t moved = 0;
  int64_t elements = 1;
  for (int64_t d : t.dims) elements *= d;
  for (int64_t e = 0; e < elements; e++) {
    const int64_t extra = t.element_offsets.empty() ? 0 : t.element_offsets[e];
    f(t.addr + (moved + extra) * (t.elem_bits / 8), (int16_t)(at[copies] % _units.lanes));
    for (int32_t k = n - 1; k >= 0; k--) {
      moved += t.strides[k];
      if (++at[k] < t.dims[k]) break;
      moved -= t.strides[k] * t.dims[k];
      at[k] = 0;
    }
  }
}

// Sorts what was added since and drops the repeats.
static void sort_once(std::vector<uint64_t>& v, size_t& sorted) {
  std::sort(v.begin() + sorted, v.end());
  std::inplace_merge(v.begin(), v.begin() + sorted, v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  sorted = v.size();
}

void KeptTensors::add(const togsim::TraceRec& t) {
  if (!_units.lanes || t.elem_bits < 8) return;
  if (t.dir == TOGSIM_KEPT_STORE) {
    _stores.push_back(t);
  } else if (t.dir == TOGSIM_KEPT_LOAD) {
    auto& wanted = _wanted[t.elem_bits];
    walk(t, [&](uint64_t addr, int16_t lane) {
      const int16_t held = lane_of(addr);
      if (held == NOWHERE) _first.push_back({addr, lane});
      else if (held != EVERY_LANE && held != lane) wanted.push_back(addr * _units.lanes + (uint64_t)lane);
    });
    size_t& sorted = _sorted[t.elem_bits];
    if (wanted.size() > 2 * sorted + (1 << 20)) sort_once(wanted, sorted);
  } else if (!_pages.empty()) {
    walk(t, [&](uint64_t addr, int16_t) { place(addr, NOWHERE); });
  }
}

KeptTensors::Move KeptTensors::end_launch() {
  Move out;
  uint64_t latency = 0;
  for (auto& [bits, wanted] : _wanted) {
    sort_once(wanted, _sorted[bits]);
    out.bytes += wanted.size() * (bits / 8);
    if (!wanted.empty())
      latency = std::max<uint64_t>(latency, bits == 16 ? _units.latency_16bit : _units.latency_32bit);
  }
  if (out.bytes) {
    if (!_units.units || !_units.bytes_per_cycle)
      throw std::runtime_error("[TOGSim] a kernel reads a tensor kept in the scratchpad in other lanes than hold it, "
                               "and the machine's coprocessor block states no tpu_xlu_units and "
                               "tpu_xlu_bytes_per_cycle to move it");
    const uint64_t rate = (uint64_t)_units.units * _units.bytes_per_cycle;
    out.cycles = (out.bytes + rate - 1) / rate + latency;
  }
  for (auto it = _first.rbegin(); it != _first.rend(); ++it) place(it->first, it->second);
  for (const auto& t : _stores) {
    const bool whole = t.element_offsets.empty() && [&] {
      for (size_t k = 0; k < t.dims.size(); k++)
        if (t.dims[k] == (int64_t)_units.lanes && !t.strides[k]) return true;
      return false;
    }();
    walk(t, [&](uint64_t addr, int16_t lane) { place(addr, whole ? EVERY_LANE : lane); });
  }
  _first.clear();
  _stores.clear();
  _wanted.clear();
  _sorted.clear();
  return out;
}
