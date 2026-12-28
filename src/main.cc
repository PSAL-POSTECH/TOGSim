#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <optional>
#include <sstream>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

#include "Simulator.h"
#include "helper/CommandLineParser.h"
#include "togsim_loader.h"        // load a compiled TOG (.so) and replay it
#include "togsim_trace_bridge.h"  // ... into a TileGraph
#include "Result.h"
#include "togsim_runtime.h"

namespace fs = std::filesystem;

// `tog_tensor_tile: [rows, cols]` lays every tensor argument of the TOG out in tiles of that many 4-byte
// elements; a tile keeps its bytes, so rows scale by 4/elem (bf16 (16,128), as TPU packs it).
// Shapes come from tog_tensor_shapes.txt beside the .so: rows cols elem_bytes per argument.
std::vector<std::shared_ptr<TensorTiling>> tog_tensor_tilings(const std::optional<std::vector<uint64_t>>& stated,
                                                              const fs::path& dir) {
  std::vector<std::shared_ptr<TensorTiling>> out;
  if (!stated) return out;
  const std::vector<uint64_t>& tile = *stated;
  if (tile.size() != 2 || !tile[0] || !tile[1]) {
    spdlog::error("[TOGSim] tog_tensor_tile wants [rows, cols], both nonzero");
    exit(EXIT_FAILURE);
  }
  std::ifstream sh(dir / "tog_tensor_shapes.txt");
  if (!sh.is_open()) {
    spdlog::error("[TOGSim] tog_tensor_tile is set but {} is absent", (dir / "tog_tensor_shapes.txt").string());
    exit(EXIT_FAILURE);
  }
  uint64_t rows, cols, elem;
  while (sh >> rows >> cols >> elem) {
    if (!rows || !cols || !elem) {
      spdlog::error("[TOGSim] tensor argument {} is {}x{}x{}B, which no tile holds", out.size(), rows, cols, elem);
      exit(EXIT_FAILURE);
    }
    out.push_back(std::make_shared<TensorTiling>(
        TensorTiling{0, rows, cols, elem, std::max<uint64_t>(1, tile[0] * 4 / elem), tile[1]}));
  }
  return out;
}

// One line of tog_tensor_addrs.txt, `name addr bytes align role`: where a tensor argument sits in DRAM.
struct TensorAddr {
  std::string name, role;
  uint64_t addr, bytes, align;
};

// The lines of tog_tensor_addrs.txt in `dir`, one per tensor argument in order; none when it is absent.
std::optional<std::vector<TensorAddr>> tog_tensor_addrs(const fs::path& dir) {
  std::ifstream in(dir / "tog_tensor_addrs.txt");
  if (!in.is_open()) return std::nullopt;
  std::vector<TensorAddr> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::istringstream words(line);
    TensorAddr a;
    std::string rest;
    if (!(words >> a.name >> a.addr >> a.bytes >> a.align >> a.role) || (words >> rest)) {
      spdlog::error("[TOGSim] {} line {}: \"{}\" is not `name addr bytes align role`",
                    (dir / "tog_tensor_addrs.txt").string(), out.size() + 1, line);
      exit(EXIT_FAILURE);
    }
    out.push_back(a);
  }
  return out;
}

// Warns once per launch when a tiled tensor's padded footprint reaches into another listed tensor that
// its own bytes do not already overlap (arguments aliasing one storage overlap by their bytes: not this).
void warn_tiles_past_their_tensor(const fs::path& dir, const std::vector<uint64_t>& bases,
                                  const std::vector<uint64_t>& sizes,
                                  const std::vector<std::shared_ptr<TensorTiling>>& tilings) {
  auto meet = [](uint64_t a, uint64_t an, uint64_t b, uint64_t bn) { return a < b + bn && b < a + an; };
  for (size_t i = 0; i < tilings.size(); i++) {
    const uint64_t padded = std::max(sizes[i], tilings[i]->footprint());
    for (size_t j = 0; j < bases.size(); j++) {
      if (j == i || meet(bases[i], sizes[i], bases[j], sizes[j]) || !meet(bases[i], padded, bases[j], sizes[j]))
        continue;
      spdlog::warn("[TOGSim] {}: tensor {}'s tiles span {} bytes from {:#x} and reach tensor {} at {:#x}",
                   dir.string(), i, padded, bases[i], j, bases[j]);
      return;
    }
  }
}

// Each tensor argument's DRAM base: the address tog_tensor_addrs.txt beside tog.so gives, else back to back
// from 0 in argument order at 16 KiB alignment (XLA's program HBM alignment), sized by tog_tensor_bytes.txt;
// a tiled tensor takes its padded footprint and learns its base.
std::vector<uint64_t> tog_tensor_bases(const fs::path& dir, const std::vector<std::shared_ptr<TensorTiling>>& tilings) {
  std::ifstream tt(dir / "tog_tensor_bytes.txt");
  if (!tt.is_open()) {
    spdlog::error("[TOGSim] {} is absent: the TOG's tensor arguments have no addresses", (dir / "tog_tensor_bytes.txt").string());
    exit(EXIT_FAILURE);
  }
  std::vector<uint64_t> sizes;
  for (uint64_t bytes; tt >> bytes;) sizes.push_back(bytes);
  if (!tilings.empty() && tilings.size() != sizes.size()) {
    spdlog::error("[TOGSim] tog_tensor_bytes.txt lists {} tensors, tog_tensor_shapes.txt {}", sizes.size(), tilings.size());
    exit(EXIT_FAILURE);
  }
  const auto given = tog_tensor_addrs(dir);
  std::vector<uint64_t> bases, spans;
  if (given) {
    if (given->size() != sizes.size()) {
      spdlog::error("[TOGSim] {} lists {} tensors, tog_tensor_bytes.txt {}", (dir / "tog_tensor_addrs.txt").string(),
                    given->size(), sizes.size());
      exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < sizes.size(); i++) {
      if ((*given)[i].bytes != sizes[i]) {
        spdlog::error("[TOGSim] {}: tensor {} ({}) is {} bytes there and {} in tog_tensor_bytes.txt",
                      (dir / "tog_tensor_addrs.txt").string(), i, (*given)[i].name, (*given)[i].bytes, sizes[i]);
        exit(EXIT_FAILURE);
      }
      bases.push_back((*given)[i].addr);
    }
    spdlog::info("[TOGSim] {}: {} tensors at the addresses tog_tensor_addrs.txt gives", dir.string(), bases.size());
  } else {
    const uint64_t align = 16 * 1024;
    uint64_t at = 0;
    for (size_t i = 0; i < sizes.size(); i++) {
      const uint64_t span = i < tilings.size() ? std::max(sizes[i], tilings[i]->footprint()) : sizes[i];
      bases.push_back(at);
      at = (at + span + align - 1) / align * align;
    }
    spdlog::info("[TOGSim] {}: no tog_tensor_addrs.txt, {} tensors laid out from address 0", dir.string(), bases.size());
  }
  for (size_t i = 0; i < tilings.size(); i++) tilings[i]->base = bases[i];
  if (given) warn_tiles_past_their_tensor(dir, bases, sizes, tilings);
  return bases;
}

// The `cycle overlapping` lines of the cycle table `path`, line n for tile id n. A table that cannot be opened
// throws: every TOG is replayed against a table, and there is no default for one that is missing. A table without
// a line holds no tile id.
void load_cycle_table(const std::string& path, std::vector<int64_t>& cyc, std::vector<int64_t>& ovl) {
  std::ifstream ct(path);
  if (!ct.is_open())
    throw std::runtime_error("[TOGSim] cycle table " + path + " cannot be opened: the TOG's computes take their "
                             "cycles from it");
  int64_t c, o;
  while (ct >> c >> o) { cyc.push_back(c); ovl.push_back(o); }
}

// Load a kernel's compiled TOG (.so) and bridge its replay to a TileGraph for `partition_id`, whose cores its
// work-items round-robin over. The cycle table gives per-tile latency and must open; the runtime attribute records
// are read from `attribute_path` (empty or "-": none).
// Refuses a TOG directory that still carries a sidecar under its name before 1.1.0, naming the one TOGSim reads now.
void refuse_renamed_sidecars(const fs::path& dir) {
  static const std::pair<const char*, const char*> renamed[] = {{"tog_shape.txt", "tog_shape_args.txt"},
                                                                {"tog_tensors.txt", "tog_tensor_bytes.txt"},
                                                                {"tog_cycles.tsv", "tog_tile_cycles.tsv"},
                                                                {"tog_units.tsv", "tog_unit_table.tsv"}};
  for (const auto& [old_name, new_name] : renamed)
    if (fs::exists(dir / old_name) && !fs::exists(dir / new_name)) {
      spdlog::error("[TOGSim] {}: {} is named {} since TOGSim 1.1.0; rename it", dir.string(), old_name, new_name);
      exit(EXIT_FAILURE);
    }
}

std::unique_ptr<TileGraph> build_tog_tilegraph(Simulator* simulator,
                                               const std::string& tog_so_path,
                                               const std::string& cycle_table_path,
                                               const std::string& attribute_path,
                                               int partition_id, int64_t unit_tile_base = 0) {
  refuse_renamed_sidecars(fs::path(tog_so_path).parent_path());
  const int num_cores = simulator->get_config().num_cores;
  std::vector<int32_t> partition_cores;
  for (int c = 0; c < num_cores; c++)
    if (simulator->get_partition_id(c) == partition_id) partition_cores.push_back(c);
  if (partition_cores.empty()) partition_cores.push_back(0);
  const auto tilings = tog_tensor_tilings(simulator->get_config().tog_tensor_tile, fs::path(tog_so_path).parent_path());
  std::vector<uint64_t> bases = tog_tensor_bases(fs::path(tog_so_path).parent_path(), tilings);
  std::vector<int64_t> cyc, ovl;
  load_cycle_table(cycle_table_path, cyc, ovl);
  // Shape args: the TOG's grid bounds, one per axis, when it was
  // compiled without them baked in. Same sidecar convention as the cycle table
  // -- absent means the TOG carries its own constants.
  std::vector<int64_t> shape;
  {
    std::ifstream sh(fs::path(tog_so_path).parent_path() / "tog_shape_args.txt");
    int64_t v;
    while (sh >> v) shape.push_back(v);
  }
  return tog_to_tilegraph(tog_so_path.c_str(),
                          shape.empty() ? nullptr : shape.data(),
                          (int32_t)shape.size(),
                          bases.data(), (int)bases.size(),
                          cyc.data(), ovl.data(), (int)cyc.size(),
                          partition_cores.data(), (int32_t)partition_cores.size(),
                          attribute_path, "kernel",
                          std::vector<std::shared_ptr<const TensorTiling>>(tilings.begin(), tilings.end()),
                          unit_tile_base, simulator->unit_table(),
                          (size_t)simulator->get_config().spad_bytes_per_lane);
}

void launchKernel(Simulator* simulator, unsigned int kernel_id, std::string onnx_path, std::string attribute_path, const YAML::Node& config_yaml, cycle_type request_time=0, int partition_id=0, int device_id=0, bool blocking=true) {
  // The kernel's tog.so / tog_tile_cycles.tsv sit in the directory of the handle it is launched with.
  std::string dir = fs::path(onnx_path).parent_path().string();
  refuse_renamed_sidecars(dir);
  std::string tog_so = dir + "/tog.so";
  std::string cycle_tsv = dir + "/tog_tile_cycles.tsv";
  if (!fs::exists(tog_so))
    throw std::runtime_error("[TOGSim] no tog.so next to " + onnx_path);
  // Its unit table, when gem5 left one beside it, joins the simulator's.
  std::string units_tsv = dir + "/tog_unit_table.tsv";
  int64_t unit_tile_base = 0;
  if (fs::exists(units_tsv))
    unit_tile_base = simulator->add_kernel_unit_table(units_tsv);
  std::unique_ptr<TileGraph> tile_graph =
      build_tog_tilegraph(simulator, tog_so, cycle_tsv, attribute_path, partition_id, unit_tile_base);
  if (!tile_graph)
    throw std::runtime_error("[TOGSim] tog.so failed to load or simulate for " + tog_so);
  tile_graph->set_arrival_time(request_time ? request_time : simulator->get_core_cycle());
  tile_graph->set_kernel_id(kernel_id);
  spdlog::info("[Scheduler {}] Enqueued kernel_id: {}, tog_path: {}, operation: {}, request_time_cycles: {}",
               partition_id, kernel_id, tog_so, tile_graph->get_name(), request_time);
  simulator->enqueue_graph(partition_id, std::move(tile_graph), blocking);
}

// The fields of a command stream's line behind its command_type.
struct CommandFields {
  unsigned int kernel_id;
  int device_index;
  int stream_index;
  std::string tog_path;
  std::string attribute_path;
  int timestamp;
};

using CommandHandler = void (*)(Simulator*, const YAML::Node& config_yaml, const CommandFields&);

template <bool blocking>
void launch_command(Simulator* simulator, const YAML::Node& config_yaml, const CommandFields& f) {
  launchKernel(simulator, f.kernel_id, f.tog_path, f.attribute_path, config_yaml, f.timestamp, f.stream_index,
               f.device_index, blocking);
}

void join_command(Simulator* simulator, const YAML::Node&, const CommandFields& f) {
  simulator->enqueue_join(f.stream_index, f.kernel_id);
}

void sync_command(Simulator* simulator, const YAML::Node&, const CommandFields& f) {
  simulator->cycle();
  spdlog::info("[Device {}] Device synchronization completed", f.device_index);
}

// The commands a stream may hold: process_trace_file dispatches on this table, and --commands prints its names.
const std::vector<std::pair<std::string, CommandHandler>> kStreamCommands = {
    {"LAUNCH_KERNEL", launch_command<true>},
    {"LAUNCH_KERNEL_ASYNC", launch_command<false>},
    {"JOIN_KERNEL", join_command},
    {"DEVICE_SYNC", sync_command}};

void process_trace_file(Simulator* simulator, std::string trace_file_path, const YAML::Node& config_yaml) {
  // Open trace file (can be FIFO or regular file)
  std::ifstream trace_file;
  trace_file.open(trace_file_path);
  if (!trace_file.is_open()) {
    spdlog::error("[TOGSim] Failed to open trace file: {}", trace_file_path);
    return;
  }
  spdlog::info("[TOGSim] Reading trace file: {}", trace_file_path);

  // Read all available commands and process them
  std::string line;
  while (std::getline(trace_file, line)) {
    if (line.empty()) {
      continue;
    }

    // Skip comment lines starting with #
    if (line[0] == '#') {
      continue;
    }

    // Parse command: command_type,kernel_id,device_index,stream_index,tog_path,attribute_path,timestamp
    std::istringstream iss(line);
    std::string token;
    std::vector<std::string> tokens;

    while (std::getline(iss, token, ',')) {
      tokens.push_back(token);
    }

    if (tokens.size() != 7) {
      spdlog::error("[TOGSim] Invalid command format. Expected: command_type,kernel_id,device_index,stream_index,tog_path,attribute_path,timestamp. Got: {} ({} tokens)", line, tokens.size());
      continue;
    }

    std::string command_type = tokens[0];
    const CommandFields fields{static_cast<unsigned int>(std::stoul(tokens[1])), std::stoi(tokens[2]),
                               std::stoi(tokens[3]), tokens[4], tokens[5], std::stoi(tokens[6])};
    const auto command = std::find_if(kStreamCommands.begin(), kStreamCommands.end(),
                                      [&](const auto& entry) { return entry.first == command_type; });
    if (command == kStreamCommands.end()) {
      spdlog::error("[TOGSim] Unknown command type: {}", command_type);
      continue;
    }
    try {
      command->second(simulator, config_yaml, fields);
    } catch (const std::exception& e) {
      throw std::runtime_error(fmt::format("[TOGSim] Error processing command {} (type: {}): {}",
                                           fields.kernel_id, command_type, e.what()));
    }
  }
  trace_file.close();
  simulator->cycle();
}

static constexpr unsigned kDefaultDramThreads = 2;

// The processors this process may run on (its affinity mask, where there is one), 0 when that cannot be told.
unsigned processors() {
#ifdef __linux__
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return static_cast<unsigned>(CPU_COUNT(&set));
#endif
  return std::thread::hardware_concurrency();
}

// --dram_threads, else TOGSIM_DRAM_THREADS (for a caller that does not build the command line), else 2 or the
// one processor this process may run on. Anything but a count of 1 or more is refused.
uint32_t stated_dram_threads(CommandLineParser& cmd_parser) {
  int threads = static_cast<int>(std::clamp(processors(), 1u, kDefaultDramThreads));
  std::string from = "--dram_threads";
  if (cmd_parser.is_set("dram_threads")) {
    cmd_parser.set_if_defined("dram_threads", &threads);
  } else if (const char* env = std::getenv("TOGSIM_DRAM_THREADS")) {
    from = "TOGSIM_DRAM_THREADS";
    char* end = nullptr;
    const long value = std::strtol(env, &end, 10);
    threads = (*env && !*end && value >= 1 && value <= INT_MAX) ? static_cast<int>(value) : 0;
  }
  if (threads < 1) {
    spdlog::error("[TOGSim] {} needs a count of threads, 1 or more", from);
    exit(EXIT_FAILURE);
  }
  return static_cast<uint32_t>(threads);
}

Simulator* create_simulator(const std::string& config_path, uint32_t dram_threads) {
  YAML::Node config_yaml;
  if (!loadConfig(config_path, config_yaml)) {
    return nullptr;
  }
  SimulationConfig config = initialize_config(config_yaml, config_path);
  config.dram_threads = dram_threads;
  return new Simulator(config, std::move(config_yaml));
}

int main(int argc, char** argv) {
  auto start = std::chrono::high_resolution_clock::now();
  // parse command line argumnet
  CommandLineParser cmd_parser = CommandLineParser();
  cmd_parser.add_command_line_option<std::string>(
      "config", "Path for hardware configuration file (.yml)");
  cmd_parser.add_command_line_option<std::string>(
      "models_list", "Path for the trace file (.trace)");
  cmd_parser.add_command_line_option<std::string>(
      "log_level", "Set for log level [trace, debug, info], default = info");
  cmd_parser.add_command_line_option<std::string>(
      "tog_so", "Path to a compiled TOG (.so)");
  cmd_parser.add_command_line_option<std::string>(
      "cycle_table", "Path to a 'cycle<TAB>overlapping' per-tile_id sidecar (TSV) "
                     "for --tog_so, which requires it");
  cmd_parser.add_command_line_option<std::string>(
      "unit_table", "Path to a per-tile unit admission table (TSV: tile_id unit unit_of_work "
                    "capacity_per_cycle admitted) for --tog_so; prints each unit's utilization "
                    "in place of the vector unit line");
  cmd_parser.add_command_line_option<std::string>(
      "result", "Path for the run's results as JSON (the values the end-of-run lines print), "
                "written when the run ends");
  cmd_parser.add_command_line_option<int>(
      "dram_threads", "Threads the Ramulator2 DRAM channels are simulated on: TOGSIM_DRAM_THREADS when not "
                      "given, else 2 (1 on one processor). The cycles do not depend on it");
  cmd_parser.add_command_line_option<std::string>(
      "attribute_path", "Directory of the functional run's runtime attribute records (programs.bin, "
                        "attr_<key>_<id>.bin) for --tog_so; required when the TOG declares attributes");
  try {
    cmd_parser.parse(argc, argv);
  } catch (const CommandLineParser::ParsingError& e) {
    spdlog::error(
        "Command line argument parsing error captured. Error message: {}",
        e.what());
    std::cerr << std::endl;
    cmd_parser.print_help_message();
    exit(1);
  }
  
  // Check if help was requested
  cmd_parser.print_help_message_if_required();
  if (cmd_parser.is_set("version")) {
    std::cout << TOGSIM_VERSION_STRING << std::endl;
    return 0;
  }
  if (cmd_parser.is_set("commands")) {
    std::vector<std::string> names;
    for (const auto& [name, handler] : kStreamCommands) names.push_back(name);
    std::cout << fmt::format("{}", fmt::join(names, " ")) << std::endl;
    return 0;
  }

  // Dump full command for copy-paste re-run
  std::ostringstream cmd_oss;
  for (int i = 0; i < argc; ++i) {
    if (i > 0) cmd_oss << " ";
    cmd_oss << argv[i];
  }
  spdlog::info("[TOGSim] Command line: {}", cmd_oss.str());

  std::string result_path;
  cmd_parser.set_if_defined("result", &result_path);

  std::string level = "info";
  cmd_parser.set_if_defined("log_level", &level);
  if (level == "trace")
    spdlog::set_level(spdlog::level::trace);
  else if (level == "debug")
    spdlog::set_level(spdlog::level::debug);
  else if (level == "info")
    spdlog::set_level(spdlog::level::info);

  std::string config_path;
  std::string trace_file_path;

  /* Create simulator */
  cmd_parser.set_if_defined("config", &config_path);

  auto simulator = create_simulator(config_path, stated_dram_threads(cmd_parser));
  if (!simulator) {
    spdlog::error("[TOGSim] Failed to load config file: {}", config_path);
    exit(1);
  }

  // If a compiled TOG (.so) is given, load it, bridge its replay to a TileGraph,
  // and run the Simulator on it.
  std::string tog_so_path;
  cmd_parser.set_if_defined("tog_so", &tog_so_path);
  if (!tog_so_path.empty()) {
    // Standalone single-kernel run: enqueue to partition 0 (its work-items
    // round-robin over partition 0's cores only; see build_tog_tilegraph).
    std::string cycle_table_path;
    cmd_parser.set_if_defined("cycle_table", &cycle_table_path);
    std::string unit_table_path;
    cmd_parser.set_if_defined("unit_table", &unit_table_path);
    if (!unit_table_path.empty()) simulator->set_unit_table(UnitTable::load(unit_table_path));
    std::string attribute_path;
    cmd_parser.set_if_defined("attribute_path", &attribute_path);
    if (cycle_table_path.empty()) {
      spdlog::error("[TOGSim] --tog_so needs --cycle_table: the TOG's computes take their cycles from it");
      exit(EXIT_FAILURE);
    }
    try {
      auto tg = build_tog_tilegraph(simulator, tog_so_path, cycle_table_path, attribute_path, 0);
      if (!tg) { spdlog::error("[TOGSim] the TOG failed to load or simulate"); exit(1); }
      tg->set_arrival_time(simulator->get_core_cycle());
      tg->set_kernel_id(0);
      simulator->enqueue_graph(0, std::move(tg));
      simulator->run_simulator();
    } catch (const std::exception& e) {
      spdlog::error("{}", e.what());
      exit(1);
    }
    spdlog::info("[TOGSim] Total cycles: {}", simulator->get_core_cycle());
    spdlog::info("Simulation finished");
    simulator->print_core_stat();
    if (!result_path.empty()) result().write(result_path);
    return 0;
  }

  // Get trace file path
  cmd_parser.set_if_defined("models_list", &trace_file_path);
  std::string unit_table_path;
  cmd_parser.set_if_defined("unit_table", &unit_table_path);
  if (!unit_table_path.empty()) {
    spdlog::error("[TOGSim] --unit_table is keyed by one TOG's tile_ids; use it with --tog_so "
                  "(a launched kernel brings its own tog_unit_table.tsv)");
    exit(1);
  }
  std::string attribute_path;
  cmd_parser.set_if_defined("attribute_path", &attribute_path);
  if (!attribute_path.empty()) {
    spdlog::error("[TOGSim] --attribute_path belongs to one TOG; use it with --tog_so "
                  "(a launched kernel names its own, the attribute_path of its LAUNCH_KERNEL)");
    exit(1);
  }

  if (!trace_file_path.empty()) {
    // Process trace file (unified mode: supports both FIFO and regular file)
    try {
      process_trace_file(simulator, trace_file_path, simulator->get_hardware_config_yaml());
    } catch (const std::exception& e) {
      spdlog::error("{}", e.what());
      exit(1);
    }
    spdlog::info("Simulation finished");
    simulator->print_core_stat();
  } else {
    spdlog::error("No trace file provided. Use --models_list to specify trace file path.");
    exit(1);
  }
  delete simulator;

  /* Simulation time measurement */
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  spdlog::info("Wall-clock time for simulation: {:2f} seconds", duration.count());
  result().wall_clock(duration.count());
  if (!result_path.empty()) result().write(result_path);
  return 0;
}
