# Glossary

| Term | Meaning |
|---|---|
| tile-operation-graph (TOG) | A shared object (`tog.so`) whose calls are one kernel's DMAs, computes and barriers. It holds control flow only. |
| kernel | One operation to simulate: one TOG, one `entry`. |
| work-item | One `dispatch`: a body function plus its arguments, bound to one core. The unit of parallelism. The log calls it a tile. |
| body | The function of a work-item; its calls are the work-item's instructions. |
| instruction | One `load`, `store`, `compute` or `wait` of a body. |
| compute tile, `tile_id` | A kind of compute: a row of the cycle table and the key of its unit-table rows. A compute names it as `node.id + node.count * variant`. |
| data tile | The block of a tensor that one DMA moves, given by `offset`, `dims` and `strides`. |
| tensor argument | An array of the kernel that lives in DRAM. A TOG names it by `Desc.ptr`; `tog_tensor_bytes.txt` gives its size. |
| DMA | A transfer between DRAM and a core's scratchpad: a load (`MOVIN` in the log) or a store (`MOVOUT`). |
| scratchpad (spad), buffer | The memory of a core that DMAs fill and drain, `vpu_spad_size_kb_per_lane` on each lane. A dispatch states what its work-item holds of it (`.spad`, bytes per lane); a buffer is a small integer id that names what a call fills, drains, reads or writes; it orders nothing and has no size. |
| semaphore, wait, barrier | A semaphore counts bytes: every load adds its bytes to one as its data arrives. A `wait`, a barrier (`MEMORY_BAR`) in the log, holds its work-item until its semaphore counts the bytes it waits for and then consumes them; a full wait waits for every byte loaded on it, and a loaded buffer is read only after one. |
| cycle table | `tile_id` to cycles: what each compute tile costs. You supply it. |
| unit table | What each hardware unit (the systolic array, the vector unit, ...) took in during one run of each compute tile. You supply it. |
| unit, unit of work, admitted | A hardware unit named in the unit table; what it counts (rows, cycles); how many of those it took in. |
| lanes | `vpu_num_lanes`: the lanes of a core, which the frontend takes as the array dimension `SA`. |
| machine config | The YAML file given to `--config`. tpuv6e is `configs/tpuv6e.yml`. |
| partition | A set of cores with its own queue of kernels. A kernel runs on the cores of one partition. |
| session, command stream | A run of several kernels, launched by the lines of the file given to `--models_list`. |
| trace | The per-instruction log of a run, printed at `--log_level trace`. |
| `max_dispatch` | On a `TILE_SCHEDULED` line: how many work-items that core keeps in flight: the kernel's inflight, or 1 or 2 when it states none. |
