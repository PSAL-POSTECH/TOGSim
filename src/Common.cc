#include "Common.h"

#include "Dram.h"

#include <optional>

bool loadConfig(const std::string& config_path, YAML::Node& config_yaml) {
  try {
    config_yaml = YAML::LoadFile(config_path);
    spdlog::info("[LoadConfig] Loaded configuration file \"{}\"", config_path);
    return true;
  } catch (const YAML::BadFile& e) {
    spdlog::error("[LoadConfig] Failed to open \"{}\" (File not found or inaccessible)", config_path);
    return false;
  } catch (const YAML::ParserException& e) {
    spdlog::error("[LoadConfig] Failed to parse YAML file \"{}\": {}", config_path, e.what());
    return false;
  } catch (const std::exception& e) {
    spdlog::error("[LoadConfig] Unknown error loading \"{}\": {}", config_path, e.what());
    return false;
  }
}

template <typename T>
T get_config_value(ConfigReader& config, std::string key) {
  if (config[key]) {
    return config[key].as<T>();
  } else {
    throw std::runtime_error(fmt::format("Config key {} not found", key));
  }
}

// The spad of one lane in bytes, what a dispatch's .spad is measured against: vpu_spad_size_kb_per_lane x 1024, and
// a core_spad_size_kb beside it must be that times vpu_num_lanes; core_spad_size_kb alone is refused; neither, 0.
static uint64_t spad_bytes_per_lane(ConfigReader& config) {
  const bool stated = (bool)config["core_spad_size_kb"];
  if (!config["vpu_spad_size_kb_per_lane"]) {
    if (stated)
      throw std::runtime_error("core_spad_size_kb: a work-item states its spad per lane, so the spad is stated by "
                               "vpu_spad_size_kb_per_lane (and vpu_num_lanes)");
    return 0;
  }
  const uint64_t kb_per_lane = config["vpu_spad_size_kb_per_lane"].as<uint32_t>();
  if (!stated) return kb_per_lane * 1024;
  const uint64_t core_kb = config["core_spad_size_kb"].as<uint32_t>();
  const uint64_t lanes = config["vpu_num_lanes"] ? config["vpu_num_lanes"].as<uint32_t>() : 0;
  if (core_kb != kb_per_lane * lanes)
    throw std::runtime_error(fmt::format("core_spad_size_kb: {} is not vpu_spad_size_kb_per_lane x vpu_num_lanes "
                                         "= {} x {} = {}: state the spad once, by the lanes", core_kb, kb_per_lane,
                                         lanes, kb_per_lane * lanes));
  return kb_per_lane * 1024;
}

// The word of the spad the DMA engine counts a DMA in: vpu_spad_word_bytes_per_lane from each of vpu_num_lanes lanes.
static void read_spad_word(ConfigReader& config, SimulationConfig& parsed) {
  if (!config["vpu_spad_word_bytes_per_lane"]) return;
  parsed.spad_word_bytes_per_lane = config["vpu_spad_word_bytes_per_lane"].as<uint32_t>();
  parsed.spad_word_lanes = config["vpu_num_lanes"] ? config["vpu_num_lanes"].as<uint32_t>() : 0;
  if (!parsed.spad_word_bytes_per_lane || !parsed.spad_word_lanes)
    throw std::runtime_error(fmt::format("vpu_spad_word_bytes_per_lane: {} on {} lanes is no word of the spad: state "
                                         "both it and vpu_num_lanes, each at least 1",
                                         parsed.spad_word_bytes_per_lane, parsed.spad_word_lanes));
}

// Keys of a machine config that other tools read and TOGSim does not: isa (the compiler's, and the frontend's vector
// length), coprocessor, gem5 (the machine gem5 times a tile on), address_map, compiler, systolic_array_unit (the compiler's and the power model's, and the frontend's
// array unit), and vpu_num_lanes (the frontend's; TOGSim reads it to check a core_spad_size_kb and for the spad's word). Any other key
// nothing in initialize_config looks up is named in a warning.
static const std::set<std::string> kReadElsewhere = {"isa", "coprocessor", "gem5", "address_map", "compiler",
                                                     "systolic_array_unit", "vpu_num_lanes"};

SimulationConfig initialize_config(const YAML::Node& yaml,
                                     const std::string& config_file_path) {
  ConfigReader config(yaml);
  SimulationConfig parsed_config;
  parsed_config.config_file_path = config_file_path;
  YAML::Emitter emitter;
  emitter << yaml;
  spdlog::info("PyTorchSim config:\n{}", emitter.c_str());

  /* Core configs */
  parsed_config.num_cores = get_config_value<uint32_t>(config, "num_cores");
  if (config["core_type"]) {
    std::vector<std::string> core_types = config["core_type"].as<std::vector<std::string>>();

    if (core_types.size() != parsed_config.num_cores)
      throw std::runtime_error("Mismatch between num_cores and core_type list size");

    for (const auto& core_type : core_types) {
      if (core_type == "ws_mesh") {
        parsed_config.core_type.push_back(CoreType::WS_MESH);
      } else {
        throw std::runtime_error(fmt::format("Not implemented core type: {}", core_type));
      }
    }
  } else {
    /* Used WS as default */
    for (int i=0; i<parsed_config.num_cores; i++)
      parsed_config.core_type.push_back(CoreType::WS_MESH);
  }

  parsed_config.core_freq_mhz = get_config_value<uint32_t>(config, "core_freq_mhz");
  parsed_config.spad_bytes_per_lane = spad_bytes_per_lane(config);
  read_spad_word(config, parsed_config);
  parsed_config.core_print_interval = get_config_value<uint32_t>(config, "core_stats_print_period_cycles");
  if (config["dma_load_latency_cycles"])
    parsed_config.dma_load_latency = config["dma_load_latency_cycles"].as<uint32_t>();
  if (config["dma_store_latency_cycles"])
    parsed_config.dma_store_latency = config["dma_store_latency_cycles"].as<uint32_t>();

  /* DRAM config */
  std::string dram_type_str = get_config_value<std::string>(config, "dram_type");

  if (dram_type_str == "simple") {
    parsed_config.dram_type = DramType::SIMPLE;
  } else if (dram_type_str == "ramulator2") {
    parsed_config.dram_type = DramType::RAMULATOR2;
    const std::string ramulator_config_rel =
        get_config_value<std::string>(config, "ramulator_config_path");
    parsed_config.dram_config_path =
        parsed_config.resolve_against_simulation_config(ramulator_config_rel);
  } else {
    throw std::runtime_error(fmt::format("Not implemented dram type {} ", dram_type_str));
  }

  parsed_config.dram_channels = get_config_value<uint32_t>(config, "dram_channels");

  if (parsed_config.dram_type == DramType::RAMULATOR2) {
    DramRamulator2::apply_ramulator_config_to_simulation_config(
        parsed_config, parsed_config.dram_config_path,
        config["dram_freq_mhz"] ? std::optional<uint32_t>(config["dram_freq_mhz"].as<uint32_t>()) : std::nullopt);
  } else {
    SimpleDRAM::apply_yaml_to_simulation_config(config, parsed_config);
  }

  if (config["dram_channel_interleave_bytes"]) {
    const uint32_t bytes = config["dram_channel_interleave_bytes"].as<uint32_t>();
    if (bytes < parsed_config.dram_req_size || (bytes & (bytes - 1)) != 0) {
      throw std::runtime_error(fmt::format(
          "[Config] dram_channel_interleave_bytes {} is not a power of two of at least one DRAM request ({} bytes)",
          bytes, parsed_config.dram_req_size));
    }
    parsed_config.dram_channel_interleave = bytes;
  }
  if (config["dram_stats_print_period_cycles"])
    parsed_config.dram_print_interval = config["dram_stats_print_period_cycles"].as<uint32_t>();
  if (config["dram_num_partitions"]) {
    parsed_config.dram_num_partitions = config["dram_num_partitions"].as<uint32_t>();
    if (parsed_config.dram_channels % parsed_config.dram_num_partitions != 0) {
      throw std::runtime_error("[Config] DRAM channels must be divisible by dram_num_partitions");
    }
  }

  if (parsed_config.dram_num_partitions != 0) {
      parsed_config.dram_channels_per_partitions =
        parsed_config.dram_channels / parsed_config.dram_num_partitions;
  } else {
      parsed_config.dram_channels_per_partitions = parsed_config.dram_channels;
  }

   /* L2D config */
  if (config["l2d_type"]) {
    std::string l2d_type_str = config["l2d_type"].as<std::string>();
    if (l2d_type_str == "nocache")
      parsed_config.l2d_type = L2CacheType::NOCACHE;
    else if (l2d_type_str == "datacache") {
      parsed_config.l2d_type = L2CacheType::DATACACHE;
      parsed_config.l2d_config_str = get_config_value<std::string>(config, "l2d_config");
      if (config["l2d_hit_latency"])
        parsed_config.l2d_hit_latency = config["l2d_hit_latency"].as<uint32_t>();
    } else
      throw std::runtime_error(fmt::format("Not implemented l2 cache type {} ", l2d_type_str));
  } else {
    parsed_config.l2d_type = L2CacheType::NOCACHE;
  }

  /* Icnt config */
  std::string icnt_type_str = config["icnt_type"].as<std::string>();
  if (icnt_type_str == "simple") {
    parsed_config.icnt_type = IcntType::SIMPLE;
    if (config["icnt_latency_cycles"])
      parsed_config.icnt_latency = config["icnt_latency_cycles"].as<uint32_t>();
  } else if (icnt_type_str == "booksim2") {
    parsed_config.icnt_type = IcntType::BOOKSIM2;
    const std::string booksim_config_rel =
        get_config_value<std::string>(config, "booksim_config_path");
    parsed_config.icnt_config_path =
        parsed_config.resolve_against_simulation_config(booksim_config_rel);
  } else
    throw std::runtime_error(fmt::format("Not implemented icnt type {} ", icnt_type_str));

  parsed_config.icnt_freq_mhz = config["icnt_freq_mhz"].as<double>();
  if (config["icnt_stats_print_period_cycles"])
    parsed_config.icnt_stats_print_period_cycles = config["icnt_stats_print_period_cycles"].as<uint32_t>();
  if (config["icnt_injection_ports_per_core"])
    parsed_config.icnt_injection_ports_per_core = config["icnt_injection_ports_per_core"].as<uint32_t>();
  if (config["dma_load_ready_cycles"])
    parsed_config.dma_load_ready_cycles = config["dma_load_ready_cycles"].as<uint32_t>();
  if (config["dma_store_ready_cycles"])
    parsed_config.dma_store_ready_cycles = config["dma_store_ready_cycles"].as<uint32_t>();
  if (config["dma_scalar_ready_cycles"])
    parsed_config.dma_scalar_ready_cycles = config["dma_scalar_ready_cycles"].as<uint32_t>();

  if (config["tog_tensor_tile"])
    parsed_config.tog_tensor_tile = config["tog_tensor_tile"].as<std::vector<uint64_t>>();
  if (config["num_partition"])
    parsed_config.num_partition = config["num_partition"].as<uint32_t>();
  if (config["partition"]) {
    for (int i=0; i<parsed_config.num_cores; i++) {
      std::string core_partition = "core_" + std::to_string(i);
      if (config["partition"][core_partition]) {
          uint32_t partition_id = config["partition"][core_partition].as<uint32_t>();
          parsed_config.partiton_map[i] = partition_id;
          spdlog::info("[Config/Core] core_id: {}, partition_id: {}", i, partition_id);
      } else {
          spdlog::warn("[Config/Core] core_id: {}, partition: missing in config, using partition_id 0", i);
          parsed_config.partiton_map[i] = 0;
      }
    }
  } else {
    for (int i=0; i<parsed_config.num_cores; i++) {
      parsed_config.partiton_map[i] = 0;
      spdlog::info("[Config/Core] core_id: {}, partition_id: 0 (no partition section)", i);
    }
  }
  for (const auto& entry : yaml) {
    const std::string key = entry.first.as<std::string>();
    if (!config.read().count(key) && !kReadElsewhere.count(key))
      spdlog::warn("[TOGSim] config {}: key {} is not read by TOGSim", config_file_path, key);
  }
  return parsed_config;
}
