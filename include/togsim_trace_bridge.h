#pragma once
// togsim_trace_bridge.h -- turn a recorded trace into a TileGraph the existing
// Simulator/Core can run: one Tile per work-item (a TILE_BEGIN/TILE_END span),
// its instructions in call order.
#include <memory>
#include <vector>

#include "KeptTensors.h"
#include "TensorTiling.h"
#include "TileGraph.h"
#include "UnitTable.h"
#include "togsim_loader.h"

// Build a TileGraph straight from the TOG `so_path`. The graph is built
// ON DEMAND, one togsim_dispatch work-item at a time (see togsim_loader.h): peak
// memory is O(tiles in flight), not O(dispatches). Sound because nothing orders
// one work-item's instructions after another's.
//
// `attribute_path` holds the functional run's runtime attribute records (docs/tog-abi.md); a TOG that declares
// attributes is refused (throws) without them. `name` labels the graph. nullptr if the TOG fails to load or run.
// `units` is the run's unit table (nullptr: none): tile ids it has no rows for are warned about, once.
// `kept` (nullptr: none) follows the tensors kept in the scratchpad from launch to launch: the graph's lane move.
// `spad_bytes` is what one core's spad holds (0: no limit): a TOG a work-item of which needs more at once throws.
std::unique_ptr<TileGraph> tog_to_tilegraph(
    const char* so_path, const int64_t* shape_args, int32_t n_shape,
    const uint64_t* tensor_base, int32_t n_tensors,
    const int64_t* cyc, const int64_t* ovl, int32_t n_tiles,
    const int32_t* partition_cores, int32_t n_partition_cores,
    const std::string& attribute_path, const std::string& name,
    const std::vector<std::shared_ptr<const TensorTiling>>& tilings = {},
    int64_t unit_tile_base = 0,    // added to each compute's tile_id: its rows in a table several kernels share
    const UnitTable* units = nullptr,
    size_t spad_bytes = 0,
    KeptTensors* kept = nullptr);
