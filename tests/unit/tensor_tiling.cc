// One (8,128) fp32 tile of a 512x512 tensor, loaded by a MOVIN: row-major it is eight 512 B runs at a 2 KiB
// pitch; in (8,128) tiles it is the tensor's first 4 KiB, contiguous. Each 32 B request carries 8 of its elements,
// and the bytes its responses deliver add up to the load's togsim_bytes, packed int4 too; 64 int4 elements are one
// 32 B request, two from an odd offset. tensor_tiling_test [check] runs the named check, or all of them: exit 1 if
// one failed, 2 if no check has that name.
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "Instruction.h"
#include "togsim_runtime.h"

static std::set<addr_type> requests(std::shared_ptr<const TensorTiling> tiling) {
  Instruction inst(Opcode::MOVIN, 0, 0x10000000, {8, 128}, {512, 1}, 32, {0}, {1}, {});
  inst.set_tensor_tiling(std::move(tiling));
  std::set<addr_type> addresses;
  const auto split = inst.get_dram_address(32);
  for (const auto& [address, elements] : *split) {
    if (elements != 8) return {};
    addresses.insert(address);
  }
  return addresses;
}

// A load of `n` elements of `bits` bits, its requests' bytes delivered one response at a time.
static int64_t delivered_bytes(size_t n, size_t bits) {
  Instruction inst(Opcode::MOVIN, 0, 0, {n}, {1}, bits, {0}, {1}, {});
  int64_t bytes = 0;
  const auto split = inst.get_dram_address(32);
  for (const auto& [address, elements] : *split) bytes += inst.deliver(elements);
  return bytes;
}

static bool responses_add_up_to_the_load() {
  return delivered_bytes(1000, 4) == 500 && delivered_bytes(999, 4) == 500 && delivered_bytes(999, 32) == 3996 &&
         togsim_bytes(999, 4) == 500 && togsim_bytes(1000, 4) == 500 && togsim_bytes(1, 4) == 1;
}

// 64 packed int4 elements are 32 bytes: element i is at byte floor(i x 4 / 8), so all of them are in the one 32 B
// request at their base. From an odd offset (bit 4 of the base byte) they span bytes 0..32: the last is in the next.
static bool int4_packs_into_its_request() {
  Instruction inst(Opcode::MOVIN, 0, 0x10000000, {64}, {1}, 4, {0}, {1}, {});
  const auto split = inst.get_dram_address(32);
  Instruction odd(Opcode::MOVIN, 0, 0x10000000, {64}, {1}, 4, {0}, {1}, {});
  odd.set_addr_bit(4);
  const auto odd_split = odd.get_dram_address(32);
  const std::map<addr_type, int64_t> odd_expected{{0x10000000, 63}, {0x10000020, 1}};
  return split->size() == 1 && split->begin()->first == 0x10000000 && split->begin()->second == 64 &&
         *odd_split == odd_expected;
}

static bool row_major_is_pitched_runs() {
  std::set<addr_type> pitched;
  for (addr_type r = 0; r < 8; ++r)
    for (addr_type a = 0; a < 512; a += 32) pitched.insert(0x10000000 + r * 2048 + a);
  return requests(nullptr) == pitched;
}

static bool tiled_is_one_run() {
  std::set<addr_type> run;
  for (addr_type a = 0; a < 4096; a += 32) run.insert(0x10000000 + a);
  return requests(std::make_shared<TensorTiling>(TensorTiling{0x10000000, 512, 512, 4, 8, 128})) == run;
}

static bool footprint_pads_to_whole_tiles() {
  return TensorTiling{0, 9, 130, 2, 16, 128}.footprint() == 16 * 256 * 2;
}

int main(int argc, char** argv) {
  const struct { const char* name; const char* what; bool (*holds)(); } checks[] = {
      {"row_major_is_pitched_runs", "row-major: eight 512 B runs at a 2 KiB pitch", row_major_is_pitched_runs},
      {"tiled_is_one_run", "(8,128) tiles: one contiguous 4 KiB run", tiled_is_one_run},
      {"footprint_pads_to_whole_tiles", "footprint pads to whole tiles", footprint_pads_to_whole_tiles},
      {"responses_add_up_to_the_load", "responses deliver togsim_bytes of the load, int4 packed",
       responses_add_up_to_the_load},
      {"int4_packs_into_its_request", "64 int4 elements: one 32 B request", int4_packs_into_its_request},
  };
  int ran = 0, failed = 0;
  for (const auto& check : checks) {
    if (argc > 1 && std::strcmp(argv[1], check.name) != 0) continue;
    const bool ok = check.holds();
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", check.what);
    ran++;
    failed += !ok;
  }
  if (!ran) {
    std::fprintf(stderr, "no check named %s\n", argv[1]);
    return 2;
  }
  return failed ? 1 : 0;
}
