# fluid-sim-vulkan

Standalone Vulkan + SDL3 port of the Fluid-Sim demos (with optional Dear ImGui for controls/debugging).

## Build

- Dependencies: Vulkan SDK, SDL3 development libs, CMake 3.21+, C++20 compiler. Optional: Dear ImGui sources under `third_party/imgui` (docking branch recommended) with `imgui_impl_sdl3.cpp` and `imgui_impl_vulkan.cpp`.
- Configure/build:
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
  cmake --build build
  ./build/fluid_sim_vulkan
  ```

## Status

- Initial scaffolding: SDL window + Vulkan context setup with a basic render loop clearing the swapchain.
- Next steps: port compute pipelines, particle data, and billboard rendering; wire ImGui controls and demo presets to match Unity scenes.

## Refactor plan

- Split responsibilities into focused units: instance/device selection, swapchain (views/render pass/framebuffers/command buffers/sync), descriptors, buffers/spawn/reset, pipelines (graphics + compute builder helper), simulation dispatch sequencing, ImGui layer, and debug logging.
- Enforce lifetime boundaries: swapchain resources recreate on resize; simulation resources (buffers/descriptor pool/sets/pipelines) stay alive; paired `create/destroy` for each unit.
- Add shared helpers: buffer creation/initialization (or VMA), shader module loading, and a reusable compute-pipeline builder to remove duplicated boilerplate.
- Shrink `record_command_buffer` by delegating each compute/render stage to small functions in a simulation module, clarifying barriers and push constants.
- Introduce RAII-ish wrappers for Vulkan handles where practical to prevent leaks and double-destroys during iterative changes.

## Controls

- `Esc` / window close: quit.
- ImGui overlay (if enabled):
  - Pause/step/reset simulation.
  - Spawn settings: particles-per-axis, spawn size, jitter, center, and a `Respawn` button (rebuilds the particle set from those settings).
  - Simulation sliders for smoothing radius, density/pressure, viscosity, bounds, gravity, and max speed, plus fixed timestep adjustment.
