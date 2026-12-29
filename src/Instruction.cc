#include "Instruction.h"

#include <utility>

#include "togsim_runtime.h"

#include <fmt/format.h>

uint64_t Instruction::_next_global_inst_id = 0;

std::string format_tag_key_list_hex(const std::vector<int64_t>& tag_keys) {
  if (tag_keys.empty()) {
    return {};
  }
  std::string out;
  for (size_t i = 0; i < tag_keys.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    out += fmt::format("0x{:016x}", static_cast<uint64_t>(tag_keys[i]));
  }
  return out;
}

std::string opcode_to_string(Opcode opcode) {
    switch (opcode) {
        case Opcode::MOVIN:        return "MOVIN";
        case Opcode::MOVOUT:       return "MOVOUT";
        case Opcode::COMP:         return "COMP";
        case Opcode::MEMORY_BAR:   return "MEMORY_BAR";
        case Opcode::MOVSCALAR:    return "MOVSCALAR";
        default:                   return "Unknown";
    }
}

Instruction::Instruction(Opcode opcode, cycle_type compute_cycle,
            addr_type dram_addr, std::vector<size_t> tile_size, std::vector<int> tile_stride, size_t elem_bits,
            std::vector<int64_t> tag_idx_list, std::vector<int64_t> tag_stride_list,
            std::vector<int64_t> accum_tag_idx_list)
  // The vectors are taken by value, so move them into the members: copying them
  // allocated a second buffer per vector for every DMA and barrier instruction.
  : opcode(opcode), compute_cycle(compute_cycle), dram_addr(dram_addr),
    tile_size(std::move(tile_size)), tile_stride(std::move(tile_stride)), _elem_bits(elem_bits),
    _tag_idx_list(std::move(tag_idx_list)), _tag_stride_list(std::move(tag_stride_list)),
    _accum_tag_idx_list(std::move(accum_tag_idx_list)) {
  _global_inst_id = _next_global_inst_id++;
  assert(_tag_idx_list.size()==_tag_stride_list.size());
}

void Instruction::finish_instruction() {
  finished = true;
}

void Instruction::inc_waiting_request() {
  _nr_waiting_request++;
}

void Instruction::dec_waiting_request() {
  assert(_nr_waiting_request!=0);
  _nr_waiting_request--;
}

void Instruction::prepare_tag_key() {
  /* Calculate tag key */
  int64_t key_offset = 0;
  // exact size: the two unconditional pushes otherwise grow 0 -> 1 -> 2, i.e. an
  // allocate + reallocate + free for every DMA and barrier.
  _tag_key.reserve(2 + _accum_tag_idx_list.size());
  _tag_key.push_back(_addr_id);
  for (size_t i = 0; i < _tag_idx_list.size(); i++)
    key_offset += _tag_idx_list.at(i) * _tag_stride_list.at(i);
  for (auto accum_dim : _accum_tag_idx_list)
    _tag_key.push_back(accum_dim);
  _tag_key.push_back(key_offset);
}

int64_t Instruction::deliver(int64_t elements) {
  const int64_t before = togsim_bytes(_delivered, (int32_t)_elem_bits);
  _delivered += elements;
  return togsim_bytes(_delivered, (int32_t)_elem_bits) - before;
}

// The dram_req_size-aligned requests of the tile, row-major over its (up to 4) dims, each with the count of the
// tile's elements in it. Element e, idx_e = sum of dim x stride elements past the first plus its element offset
// (a gather or scatter, set_element_offsets), is at byte floor((addr_bit + idx_e x elem_bits) / 8) past dram_addr:
// one floor of its whole bit position. A tiled tensor (set_tensor_tiling) then moves each element into its tile
// before the alignment. A dense tile (no element offsets, no tiling, no negative stride) is counted a row (its last
// dim) at a time: a row's elements are at nondecreasing bytes, so the ones in a request are consecutive, and the
// first past the request is the first whose bit position reaches the request's end.
std::shared_ptr<std::map<addr_type, int64_t>> Instruction::get_dram_address(addr_type dram_req_size) {
  auto address_set = std::make_shared<std::map<addr_type, int64_t>>();
  size_t index_count = 0;
  while (tile_size.size() < 4)
    tile_size.insert(tile_size.begin(), 1);

  while (tile_stride.size() < 4)
    tile_stride.insert(tile_stride.begin(), 0);

  if (_element_offsets.empty() && !_tiling &&
      std::none_of(tile_stride.begin(), tile_stride.end(), [](int s) { return s < 0; })) {
    const int64_t n = tile_size.at(3);
    const int64_t step = (int64_t)tile_stride.at(3) * (int64_t)_elem_bits;   // bits from one element of a row to the next
    for (int dim0=0; dim0<tile_size.at(0); dim0++) {
      for (int dim1=0; dim1<tile_size.at(1); dim1++) {
        for (int dim2=0; dim2<tile_size.at(2); dim2++) {
          // Element k of the row is at bit first + k x step past dram_addr.
          const int64_t first = _addr_bit + ((int64_t)dim0*tile_stride.at(0) + (int64_t)dim1*tile_stride.at(1) +
                                             (int64_t)dim2*tile_stride.at(2)) * (int64_t)_elem_bits;
          for (int64_t k = 0; k < n;) {
            const addr_type address = dram_addr + (addr_type)((first + k * step) / 8);
            const addr_type request = address - (address & dram_req_size-1);
            const int64_t end = 8 * (int64_t)(request + dram_req_size - dram_addr);   // the request's end, in bits
            const int64_t next = step == 0 ? n : std::min(n, (end - first + step - 1) / step);
            address_set->try_emplace(address_set->end(), request)->second += next - k;   // rows go up: the end is the hint
            k = next;
          }
        }
      }
    }
    return address_set;
  }

  for (int dim0=0; dim0<tile_size.at(0); dim0++) {
    for (int dim1=0; dim1<tile_size.at(1); dim1++) {
      for (int dim2=0; dim2<tile_size.at(2); dim2++) {
        for (int dim3=0; dim3<tile_size.at(3); dim3++) {
          int64_t idx = (int64_t)dim0*tile_stride.at(tile_stride.size() - 4) +
                        (int64_t)dim1*tile_stride.at(tile_stride.size() - 3) +
                        (int64_t)dim2*tile_stride.at(tile_stride.size() - 2) +
                        (int64_t)dim3*tile_stride.at(tile_stride.size() - 1);
          if (!_element_offsets.empty()) idx += _element_offsets[index_count++];
          const int64_t bit = _addr_bit + idx * (int64_t)_elem_bits;
          const int64_t byte = bit >= 0 ? bit / 8 : -((-bit + 7) / 8);   // floor, for a negative gather offset too
          addr_type address = dram_addr + (addr_type)byte;
          if (_tiling) address = _tiling->map(address);
          (*address_set)[address - (address & dram_req_size-1)]++;
        }
      }
    }
  }
  return address_set;
}
