<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Asagiri

Asagiri (朝霧, morning mist in Japanese) is a Vulkan renderer for [NXAevora Engine](https://github.com/nxaevora/NXAevora), targeting specific NX software.

## Principles

1. **Decode once.** A state object, a program or a texture is turned into its Vulkan form when it is first seen, so a draw looks up small ids without reading registers or hashing state.
2. **Trust the fences.** Asagiri uses the guest fence contract and does not compare or hash buffer contents at each draw, while a debug mode checks for violations.
3. **No copy without a need.** Guest buffers are copied into device memory at most once for each frame and range, and GPU results stay on the GPU until somebody reads them.
4. **Few passes.** Work that needs no render target does not end a render pass.
5. **Wake a thread only when it has work, and take no shared lock for each draw.** Per-frame data belongs to a frame slot, avoiding thread wakeups and contended locks on the draw path.
6. **Nothing is skipped in silence.** An operation that Asagiri does not support is reported with its name and stops the use of Asagiri for the run.

## Architecture

The cut is at the recorded command lists, before they become GPU register writes.

| Asagiri owns | NXAevora Engine keeps |
|---|---|
| Translation of command lists to Vulkan | The guest API entry points and the recording of the lists |
| State, pipelines and descriptors | Shader translation to SPIR-V |
| Buffers, textures and render targets | Guest memory, address translation and object records |
| Command buffers and render passes | The Vulkan instance, device and queues, and the swapchain |
| The skinning pass | Fences to the guest, present, menu, screenshots, save states |
| Hook points for effects | The effects (temporal anti-aliasing, fog, ambient occlusion, lighting) |

Frame flow:

```
guest threads (record lists)
  -> Asagiri thread (resolve objects, build pass list, move skinning draws in front, record render passes)
  -> completion thread (wait once per submission, call frame_done)
```

The public interface is one C header, `include/asagiri/asagiri.h`. Engine-to-Asagiri calls cover lifecycle, frame submission, object updates, range readbacks and target acquisition. Asagiri-to-engine callbacks cover memory lookup, object lookup, shader lookup, frame completion, effect points and logging.

The memory model uses plan B, which does one upload for each frame and range into a ring in device memory with no compare at each draw. Plan A imported host memory with `VK_EXT_external_memory_host`, but it was measured too slow to read on the GPU.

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
