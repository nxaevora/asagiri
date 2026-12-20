<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Asagiri design

Status: accepted as the plan for the prototype. Nothing here is built. A number marked "measured" comes from the current renderer. Everything else is a plan.

## Goal

60 frames each second in heavy scenes, with the same picture as the current renderer. One frame then has 16.7 ms.

Measured in one heavy outdoor scene at about 27 frames each second (one PC, ms a frame):

| Part | Time |
|---|---|
| Replay thread, the limit | 34.5 |
| of that, the draws (about 1,880) | 22 |
| of that, work outside of the draws | 14.7 |
| Guest side, without its wait for the GPU | 15.4 |
| GPU, inside render passes | 5.2 |

The parts of the replay thread come from a run with more timers, so they add up to more than 34.5.
The replay thread must come down to about 14 ms. A draw that costs nothing would still leave 14.7 ms, so a faster draw function alone is not enough. The path from the recorded commands to the draw
has to change too. The GPU has room, so Asagiri may move work from the CPU to the GPU.

## Principles

1. **Decode once.** A state object, a program or a texture is turned into its Vulkan form when it is first seen. A draw looks up small ids. It does not read registers and does not hash state.
2. **Trust the fences.** The guest API has explicit fences and coherent memory. The software may not change memory that a submitted frame still reads. Asagiri uses that contract and does not compare or
   hash buffer contents at each draw. A debug mode checks the contract and reports each violation.
3. **No copy without a need.** Buffers that the guest writes are read in place by the GPU if the host allows it. Results of the GPU stay on the GPU until somebody reads them.
4. **Few passes.** Work that needs no render target does not end a render pass.
5. **Wake a thread only when it has work, and take no shared lock for each draw.** The current renderer loses about 4.6 ms a frame in calls that wake threads and 3.0 ms in contended locks (measured).
6. **Nothing is skipped in silence.** An operation that Asagiri does not support is reported with its name and stops the use of Asagiri for the run.

## The boundary

The cut is at the recorded command lists, before they become GPU register writes.

| Asagiri owns | NXAevora Engine keeps |
|---|---|
| Translation of command lists to Vulkan | The guest API entry points and the recording of the lists |
| State, pipelines and descriptors | Shader translation to SPIR-V |
| Buffers, textures and render targets | Guest memory, address translation and object records |
| Command buffers and render passes | The Vulkan instance, device and queues, and the swapchain |
| The skinning pass | Fences to the guest, present, menu, screenshots, save states |
| Hook points for effects | The effects (temporal anti-aliasing, fog, ambient occlusion, lighting) |

The current renderer stays in NXAevora Engine, stays the default, and is the reference for the picture.

## Interface

A C interface in one public header, `include/asagiri/asagiri.h`, so that the language of either side does not matter. The structures have a size and a version field. No Vulkan object changes its owner
through a call.

**Engine to Asagiri**

- `create` and `destroy`: the device, the queues, the callbacks and the settings.
- `frame_submit`: the lists of one frame in order, the output image and a frame number. It returns a reason if the frame holds an unsupported operation, before anything is recorded.
- `object_changed` and `object_removed`: a texture, pool, program, event or sync object got a new generation or went away.
- `range_need`: the guest CPU is about to read or write a range. Asagiri finishes the GPU work that wrote it and copies the bytes back.
- `target_acquire`: gives an effect, the menu or a screenshot the image, layout and size of a named target.

**Asagiri to engine (callbacks)**

- `memory_find`: guest GPU address and size to a host pointer and, if imported, a Vulkan buffer and offset.
- `object_find`: address and generation to the description of a texture, pool, event or sync object.
- `shader_get`: program and stage to SPIR-V and its binding layout.
- `frame_done`: the GPU finished a frame. The engine signals the guest from this, and nothing else signals it.
- `effect_point`: the frame reached a named point, with the targets and the command buffer.
- `log`.

**Command format.** The first version reads the lists that the engine records today. Five kinds of operation still hold raw register words there: state binds, program binds, vertex attributes, raster setters
and counters. Asagiri needs these as plain values. The engine will record the native form beside the words, so both renderers can read the same list. A list does not keep its textures and pools alive, it
names them by address and generation. Asagiri resolves them at submit and reports a stale one.

## Memory

This is the most important open decision, because the buffer work is the largest part of a draw (10.2 of 22 ms, measured). Today the GPU cannot see guest memory. Each range is copied, tracked and compared.

- **Plan A**: import guest memory into Vulkan with `VK_EXT_external_memory_host`, and let vertex, index and uniform reads go to it directly. A draw then only needs an offset.
- **Plan B**, if the import fails or is slow: one upload per frame and range, found from the list at submit, into a ring in device memory. No compare at each draw.

Plan A needs a test first: whether the driver imports memory that is mapped the way the engine maps it, how fast the GPU reads it, and how it behaves on NVIDIA, AMD and Intel. Results of the GPU
(skinned vertices, storage buffers, targets) live in device memory in both plans, with a table of ranges. A later read of such a range uses the device copy.

## Frame and threads

1. The guest threads record lists, as today.
2. The Asagiri thread takes a submitted frame, resolves the objects and builds the pass list.
3. Skinning draws move in front of the first render pass, if no earlier command of the frame writes their inputs or reads their outputs. Otherwise they stay in place.
4. The render passes are recorded. One thread at first. Splitting passes across threads comes later, and only if a measurement asks for it.
5. A completion thread waits for the GPU once for each submission and calls `frame_done`.

Per-frame data belongs to a frame slot and needs no lock. The table of GPU-written ranges is the only state that guest threads and Asagiri share, and it has its own lock.

## Prototype: skinning

Skinning is the first part because it is separate and expensive. Measured for each frame: about 1,050 outputs, 3.7 MB, 349 of 502 render passes end because of it, 4.8 ms of CPU time in its step alone and
about 1.6 ms of GPU time in its passes. In the measured scene, the guest CPU read none of these outputs.

**Scope.** Asagiri takes only the skinning draws of the current renderer. The current renderer binds the results in its later draws.

**Method.** First keep the translated vertex shader with transform feedback, and record all skinning draws of a batch in one pass without counters between them, because each output starts at offset 0. A compute
version comes second, only if the first version is still too slow.

**Order of work**

1. Count where the skinning draws sit in a frame and whether a batch is legal.
2. Test the memory import (plan A).
3. Build the batch behind a switch that is off by default.
4. Compare.

**Pass criteria**, same scene, three runs with the switch off and three with it on:

- The bytes of all skinning outputs are the same as from the current renderer, in a compare mode.
- At most 10 render passes a frame end because of skinning, down from 349.
- The replay thread is at least 4 ms a frame faster.
- No new stall, no crash, and the picture is the same in a second and a third area.

If the third point fails, the work stops there and this document says why.

## After the prototype

Scene draws follow: depth and shadow passes first, because they have few textures, then the main pass, then the effect points. Each step runs behind the switch and is compared with the current renderer.
The default changes only after Asagiri draws whole frames in all areas that were tested.

## Building

NXAevora pins one commit of this repository and builds it as a static library. Asagiri has its own tests that run without the guest software: recorded synthetic lists in, Vulkan validation and image compare out.

## Language

Asagiri is written in C++23. It builds in the toolchain of NXAevora Engine (MSYS2 CLANG64) without a new dependency, and the engine is C and C++ too. Rust was considered. Its checks help least in the two
places with the most risk here, the Vulkan calls and the memory shared with the guest. The public interface is C, so this choice does not bind the engine.

## Open questions

- Does the memory import work, and how fast is it?
- Does the software keep the fence contract everywhere? The debug mode of principle 2 answers this.
- Are the skinning draws of a frame next to each other?
- Are the same lists submitted again in later frames? If so, their translated form can be kept.
- What does the GPU do between passes? Only the time inside passes is measured.
