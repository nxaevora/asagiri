<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Asagiri

<p align="center">
 <img alt="Asagiri mascot: a morning mist drifter" src="assets/asagiri.svg" width="320">
 <br>
 <strong>a goofy logo that looks like Asagiri's "mascot"?</strong>
</p>

Asagiri (朝霧, morning mist in Japanese) is a Vulkan renderer for [NXAevora Engine](https://github.com/nxaevora/NXAevora), targeting specific NX software. It replaces the draw core of the existing renderer step by step, and the goal is the same picture in less time, measured in the same scenes.

The current renderer spends most of its frame on repeated work. Every draw checks and copies its buffer ranges again, even when nothing has changed, and the replay thread decodes tens of thousands of recorded operations one at a time. Asagiri cuts at the recorded command lists and rebuilds the path from them to the GPU, so this repeated work leaves the draw path. The engine keeps the guest API, the Vulkan device, shader translation, fences, present, menu and effects.

The project is in the design phase and no renderer code exists yet. The first milestone is a vertical slice that draws one full frame of the simplest scene. The architecture, the measurements and the prototype plan are in [docs/design.md](docs/design.md).

## Principles

1. **Decode once.** A state object, a program or a texture is turned into its Vulkan form when it is first seen, so a draw looks up small ids without reading registers or hashing state. The pipeline model uses dynamic state and a small-id tuple cache.
2. **Trust the fences.** Asagiri uses the guest fence contract and does not compare or hash buffer contents at each draw, while a debug mode checks for violations.
3. **No copy without a need.** Guest buffers are copied into device memory at most once for each range, with cross-frame caching and dirty tracking, and GPU results stay on the GPU until somebody reads them.
4. **Few passes.** Work that needs no render target moves outside render passes when dependencies allow.
5. **Wake a thread only when it has work, and take no shared lock for each draw.** Per-frame data belongs to a frame slot, avoiding thread wakeups and contended locks on the draw path.
6. **Nothing is skipped in silence.** An operation that Asagiri does not support is reported with its name and stops the use of Asagiri for the run. During the vertical-slice prototype this works as a coverage tracker.

## Architecture

### Current state

![Current architecture of NXAevora Engine](docs/architecture-current.svg)

#### Problems of the current design

Measured in the village scene at steady state on 2026-12-21. The replay thread needs 26.65 ms a frame.

- **The same checks run again for every draw.** Each draw re-checks its buffer ranges and copies the writable ones, even when nothing has changed. This is the largest single cost: 9.4 ms a frame, and 5.6 ms of it is vertex buffers alone.
- **The GPU cannot read guest memory.** Every range is copied into device memory before use, and every copy is tracked and compared. Reading guest memory directly was measured far too slow: 3.2 GB/s against 423 GB/s for device memory.
- **Every op is decoded one at a time.** The replay thread reads 37,759 ops and 5,426 method words a frame, one by one. About 9.9 ms a frame goes to this, outside `render_draw`.
- **Transform feedback takes 3.7 ms.** Each skinning draw also ends its render pass, 333 pass ends a frame.
- **Fewer passes alone do not help.** A prototype cut render passes from 460 to 132 and skinning pass ends from 333 to 0, and the frame time did not move. The cost sits in the repeated work above, not in the passes.

### Plan: Asagiri

![Planned architecture of Asagiri](docs/architecture-plan.svg)

| Asagiri owns | NXAevora Engine keeps |
|---|---|
| Translation of command lists to Vulkan | The guest API entry points and the recording of the lists |
| State, pipelines and descriptors | Shader translation to SPIR-V |
| Buffers, textures and render targets | Guest memory, address translation and object records |
| Command buffers and render passes | The Vulkan instance, device and queues, and the swapchain |
| The skinning pass | Fences to the guest, present, menu, screenshots, save states |
| Hook points for effects | The effects (temporal anti-aliasing, fog, ambient occlusion, lighting) |

The interface and the memory model are detailed in [docs/design.md](docs/design.md).

## Documents

- [docs/design.md](docs/design.md): the architecture and the prototype plan.
- [docs/CREDITS.md](docs/CREDITS.md): third-party code.
- [probes/host_import/README.md](probes/host_import/README.md): the host memory import probe.
- [CONTRIBUTING.md](CONTRIBUTING.md): the contribution rules.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open an issue or send a pull request.

## Legal

Asagiri is an independent project. It is not affiliated with or endorsed by any platform holder or game publisher.

This repository contains no game files, no keys and no extracted assets. You must own the software to use any renderer built for it.

## License

Asagiri is free software under the GNU General Public License, version 3 or later. See [LICENSE](LICENSE). Files that come from other projects are listed in [docs/CREDITS.md](docs/CREDITS.md).
