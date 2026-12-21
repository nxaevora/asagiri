<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Asagiri design

Status: revised after the design review of 2026-12-21 (7 blocking findings addressed). The plan is a narrow vertical slice: one full frame of the simplest scene drawn by Asagiri. The memory import probe exists, and no renderer code exists. A number marked "measured" comes from the current renderer. Everything else is a plan.

## Current state

![Current architecture of NXAevora Engine](architecture-current.svg)

### Measurements of 2026-12-21

Measured in the village scene at steady state (ms a frame):

- The replay thread site `start_end` measures 26.65 ms. Only 7.14 ms of it had timers before this measurement.
- With the draw timers on (`SNX_ARCEUS_PERF_DRAW=2`, which adds about 3 ms of overhead): `start_end` is 29.6 ms, of which `render_draw` (`step_draw`) is 19.7 ms and the op replay outside `render_draw` is about 9.9 ms.
- Inside `render_draw`: buffer binding `step_bufs` is 9.4 ms (vertex buffers `bufs_vtx` 5.6 ms, the single largest cost, about 3 us a draw over 1900 draws a frame; fragment constant banks `bufs_setfs` 1.65 ms; vertex constant banks `bufs_setvs` 1.36 ms; index buffer `bufs_idx` 0.41 ms), and transform feedback `step_xfb` is 3.74 ms.
- Thread wakeups cost about 4.6 ms a frame and contended locks about 3.0 ms a frame (village scene, measured). Asagiri removes the per-draw shared lock and wakes the Asagiri thread only when a frame is submitted.

The per-draw buffer binding path is the largest single cost, which is what the principles "Decode once" and "No copy without a need" (plan B) address.

### Problems of the current design

Measured in the village scene at steady state on 2026-12-21. The replay thread needs 26.65 ms a frame.

- **The same checks run again for every draw.** Each draw re-checks its buffer ranges and copies the writable ones, even when nothing has changed. This is the largest single cost: 9.4 ms a frame, and 5.6 ms of it is vertex buffers alone.
- **The GPU cannot read guest memory.** Every range is copied into device memory before use, and every copy is tracked and compared. Reading guest memory directly was measured far too slow: 3.2 GB/s against 423 GB/s for device memory.
- **Every op is decoded one at a time.** The replay thread reads 37,759 ops and 5,426 method words a frame, one by one. About 9.9 ms a frame goes to this, outside `render_draw`.
- **Transform feedback takes 3.7 ms.** Each skinning draw also ends its render pass, 333 pass ends a frame.
- **Fewer passes alone do not help.** A prototype cut render passes from 460 to 132 and skinning pass ends from 333 to 0, and the frame time did not move. The cost sits in the repeated work above, not in the passes.

## Plan: Asagiri

![Planned architecture of Asagiri](architecture-plan.svg)

## Goal

The goal is a renderer more efficient than the current one, with the same picture, measured in the same scenes. There is no fixed frame rate target.

Measured in one heavy outdoor scene at about 27 frames each second (one PC, ms a frame):

| Part | Time |
|---|---|
| Replay thread, the limit | 34.5 |
| of that, the draws (about 1,880) | 22 |
| of that, work outside of the draws | 14.7 |
| Guest side, without its wait for the GPU | 15.4 |
| GPU, inside render passes | 5.2 |

The parts of the replay thread come from a run with more timers, so they add up to more than 34.5.
A draw that costs nothing would still leave 14.7 ms, so a faster draw function alone is not enough. The path from the recorded commands to the draw
has to change too. The GPU has room, so Asagiri may move work from the CPU to the GPU.

## Principles

1. **Decode once.** A state object, a program or a texture is turned into its Vulkan form when it is first seen. A draw looks up small ids. It does not read registers and does not hash state. The Vulkan pipeline model uses dynamic state for the values that change often (viewport, scissor, blend constants, depth bounds) and a small-id tuple cache for the combined pipeline key (shader stages, vertex layout, render pass format, fixed-state values). `VK_EXT_shader_object` is an alternative if the tuple cache grows too large.
2. **Trust the fences.** The guest API has explicit fences and coherent memory. The software may not change memory that a submitted frame still reads. Asagiri uses that contract and does not compare or
   hash buffer contents at each draw. A debug mode checks the contract and reports each violation.
3. **No copy without a need.** Guest buffers are copied into device memory at most once for each range, with cross-frame caching: a range that did not change since the last upload is not uploaded again. Dirty tracking uses the write-watch mechanism of the memory import probe. Results of the GPU stay on the GPU until somebody reads them.
4. **Few passes.** Work that needs no render target moves outside render passes when dependencies allow. Work that must stay in place because of a dependency ends the active render pass.
5. **Wake a thread only when it has work, and take no shared lock for each draw.** The current renderer loses about 4.6 ms a frame in calls that wake threads and 3.0 ms in contended locks (measured). Asagiri removes the per-draw shared lock and wakes its thread only at submission boundaries.
6. **Nothing is skipped in silence.** An operation that Asagiri does not support is reported with its name and stops the use of Asagiri for the run. During the vertical-slice prototype this works as a coverage tracker: each unsupported op is logged, and the op list grows until a full frame of the target scene is supported.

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

**Queue ownership.** The engine owns the Vulkan queues and the swapchain. Asagiri records command buffers on its own thread and returns them to the engine through the `command_buffers_ready` callback. The engine submits them to the queue, so that
queue submission, present, menu drawing and screenshots stay on one thread and one owner. Asagiri never calls `vkQueueSubmit` or `vkQueuePresentKHR`.

**Engine to Asagiri**

- `create` and `destroy`: the device, the queues, the callbacks and the settings.
- `submission_submit`: one queue submission (one or more command lists with a sync token), the wait and signal semaphores, the entry and exit image layouts for each target, a frame number, an engine-owned completion fence (`completion_fence`) and a last-of-frame flag (`is_frame_last`). It returns
  a reason if the submission holds an unsupported operation, before anything is recorded. The engine takes a snapshot of the object records and guest memory ranges that the submission references, so
  that guest threads can continue to mutate the originals without a race. `completion_fence` is a fence that the engine creates before it calls `submission_submit` and signals at its `vkQueueSubmit` for this submission. The engine keeps it alive until `submission_done` for that sync token, and Asagiri only waits on it and never signals or destroys it. `is_frame_last` is 1 when this submission is the last queue submission of its frame, else 0. A value above 1 is rejected with `ASAGIRI_RESULT_INVALID_ARGUMENT`.
- `object_changed` and `object_removed`: a texture, pool, program, event or sync object got a new generation or went away. The engine defers the destruction of the Asagiri-side Vulkan objects until all
  in-flight submissions that reference them have completed.
- `range_need_read`: the guest CPU is about to read a range. Asagiri finishes the GPU work that wrote it and copies the bytes back.
- `range_need_write`: the guest CPU is about to write a range. Asagiri invalidates the device copy of that range so that the next draw uploads the new bytes.
- `target_acquire`: gives an effect, the menu or a screenshot the image, layout and size of a named target, with the semaphore that guards it.
- `target_release`: returns a target to Asagiri with its final layout, so that Asagiri can transition it for the next submission.

**Asagiri to engine (callbacks)**

- `memory_find`: guest GPU address and size to a host pointer. Called only during `submission_submit` (snapshot) or `range_need_read`/`range_need_write`, never from the Asagiri thread while guest
  threads can mutate the range.
- `object_find`: address and generation to the description of a texture, pool, event or sync object. Called only during `submission_submit` (snapshot).
- `shader_get`: program and stage to SPIR-V and its binding layout. The engine keeps the SPIR-V alive until `object_removed` for the program, and Asagiri defers its own destruction until in-flight
  submissions finish.
- `submission_done`: the GPU finished one queue submission. The engine signals the guest sync objects and events of that submission from this callback. Each submission signals its own syncs, so a guest
  thread that waits on a sync of submission A before it records submission B does not deadlock.
- `frame_done`: the GPU finished the last submission of a frame. The engine presents from this.
- `effect_point`: the frame reached a named point, with the targets and the command buffer.
- `command_buffers_ready`: the Asagiri thread finished recording the command buffers of one submission, with the sync token of that submission and the command buffer handles. The engine submits them to the queue with the wait and signal semaphores of the submission. Asagiri does not reuse the command buffers until `submission_done` for that sync token. The callback has a `user_data` pointer like the other callbacks.
- `log`.

**Thread-safety rules.** Guest threads call `object_changed`, `object_removed`, `range_need_read`, `range_need_write`, `target_acquire` and `target_release` from any thread. The engine thread calls `submission_submit`. The callbacks `memory_find`, `object_find` and `shader_get` run on the thread that calls `submission_submit`, and `memory_find` also runs on the thread that calls `range_need_read` or `range_need_write`. None of these callbacks runs on the Asagiri thread while guest threads can mutate the range. The only state shared between guest threads and the Asagiri thread is the table of GPU-written ranges, which has its own lock. All other per-frame data belongs to a frame slot and needs no lock.

**Command format.** The first version reads the lists that the engine records today. Five kinds of operation still hold raw register words there: state binds, program binds, vertex attributes, raster setters
and counters. Asagiri needs these as plain values. The engine will record the native form beside the words, so both renderers can read the same list. Recording the native form adds CPU work to the guest
thread (already 15.4 ms in the heavy scene); the cost is measured before this change is accepted. A list does not keep its textures and pools alive, it
names them by address and generation. Asagiri resolves them at submit and reports a stale one.

## Memory

The decision is plan B: one upload for each range, found from the list at submit, into device memory, with no compare at each draw. Buffer work is the largest part of a draw (10.2 of 22 ms in the heavy outdoor scene, measured). Today the GPU cannot see guest memory. Each range is copied, tracked and compared.

**Cross-frame caching.** A range that did not change since its last upload is not uploaded again. Dirty tracking uses the write-watch mechanism tested in the memory import probe: the engine resets the write watch after each upload, and the next submission checks which pages were written. Static buffers (vertex data, textures that never change) are uploaded once and stay in device memory across frames.

**Sub-ranges and aliasing.** A GPU write can update a sub-range of a tracked range (for example `[A+256, A+512]` inside `[A, A+2048]`). The range table splits and merges entries so that a later read of any sub-range gets the correct bytes from the device copy. Guest texture memory updates and aliasing (two guest addresses that map to the same device range) are tracked in the same table.

**CPU read and write.** `range_need_read` finishes the GPU work that wrote the range and copies the bytes back to the guest. `range_need_write` invalidates the device copy of the range, so that the next draw uploads the new bytes from the guest. The engine intercepts CPU memory access to the guest address space and calls these at the access, not at the draw.

Plan A was to import guest memory into Vulkan with `VK_EXT_external_memory_host`, and let vertex, index and uniform reads go to it directly so that a draw only needs an offset. Plan A is rejected because imported memory is too slow to read on the GPU. More than one pass of a frame reads the same range, so one upload costs less than many slow reads.

The [memory import probe](../probes/host_import/README.md) measured this on two PC graphics cards, an RTX 2060 SUPER and a GTX 1650, both at PCIe 3.0 x4. AMD and Intel are not tested.

- On the RTX 2060 SUPER, GPU linear read speed is 423 GB/s from device memory and 3.2 GB/s from imported memory.
- On the RTX 2060 SUPER, GPU 16-byte read speed with a 128-byte stride is 85 GB/s from device memory and 0.39 GB/s from imported memory.
- The import works for committed memory: one 2 GB buffer, 16 buffers of 256 MB, and one import for each committed 2 MB block. The GPU sees CPU writes made after the import.
- A range with uncommitted pages cannot be imported, and after the failed import all later allocations of the process failed.
- The import marks all pages in the write watch one time. After a reset the watch is exact.

Results of the GPU (skinned vertices, storage buffers, targets) live in device memory, with a table of ranges. A later read of such a range uses the device copy.

## Frame and threads

1. The guest threads record lists, as today.
2. The engine calls `submission_submit` for each queue submission. The call takes a snapshot of the object records and guest memory ranges that the submission references.
3. The Asagiri thread takes the snapshot, resolves the objects and builds the pass list. Work that needs no render target moves outside render passes when dependencies allow; work that must stay in place because of a dependency ends the active render pass.
4. The render passes are recorded on the Asagiri thread. One thread at first. Splitting passes across threads comes later, and only if a measurement asks for it.
5. The Asagiri thread returns the recorded command buffers to the engine. The engine submits them to the queue with the wait and signal semaphores of the submission.
6. The completion thread waits in submit order on each submission's completion fence with `vkWaitForFences`, then calls `submission_done` with the sync token, and calls `frame_done` with the frame number when `is_frame_last` is 1.

The command buffers of a submission are freed after `submission_done` for its sync token. The completion thread retires the handles into a list, and only the Asagiri thread calls `vkFreeCommandBuffers` on the command pool, so the pool stays externally synchronized. `asagiri_destroy` waits until every accepted submission has called `submission_done` before it joins the threads and frees the instance. `asagiri_create` validates every argument before it makes any Vulkan call.

Per-frame data belongs to a frame slot and needs no lock. The table of GPU-written ranges is the only state that guest threads and Asagiri share, and it has its own lock. Object records and guest memory ranges are snapshotted at `submission_submit`, so guest threads can mutate the originals without a race. The engine defers the destruction of Asagiri-side Vulkan objects until all in-flight submissions that reference them have completed.

## Prototype: narrow vertical slice

The first prototype is a full-frame vertical slice of the simplest scene, not a partial-frame handoff. Asagiri owns the entire frame: all command lists, all render passes, all buffer uploads. The engine
submits the recorded command buffers and presents. There is no mixing of Asagiri and the current renderer within one frame.

The earlier plan was a skinning-only prototype with transform-feedback batching. A batch prototype (`SNX_ARCEUS_XFB_BATCH=1`) already tested pass reduction: render passes dropped from 460 to 132 and
skinning pass ends from 333 to 0, but the frame time did not change. Pass reduction alone is not sufficient. The measured bottlenecks are buffer binding (9.4 ms in the village scene) and op decoding
(9.9 ms), so the prototype targets these from the start.

**Scope.** The simplest scene that the game renders (for example the title screen or a menu). The goal is one full frame drawn by Asagiri with the same picture as the current renderer.

**Method.** Plan B (cross-frame cached uploads with dirty tracking) and the decode-once pipeline model are built into the first version, not added later. Unsupported ops are reported by name (principle 6)
and implemented in priority order until the target scene runs.

**Order of work**

1. Build the repository skeleton: the C interface (`include/asagiri/asagiri.h`), CMake in MSYS2 CLANG64, the submission loop with semaphore passing. Done: the repository skeleton and the submission loop with semaphore passing are in place, and the interface version (`ASAGIRI_INTERFACE_VERSION`) is now 2.
2. Implement the op types of the target scene, starting with the most frequent. Principle 6 logs each unsupported op.
3. Build Plan B buffer uploads with cross-frame caching and write-watch dirty tracking.
4. Build the decode-once pipeline cache with dynamic state.
5. Compare against the current renderer in the same scene.

**Pass criteria**, same scene, three runs with Asagiri and three with the current renderer:

- The picture is the same (image compare).
- The frame time is lower than the current renderer's in the same scene (the goal is efficiency, not a fixed frame rate; decision of the user, 2026-12-21).
- No new stall, no crash.
- Buffer binding time is lower than the current renderer's 9.4 ms (village scene reference).
- Op decoding time is lower than the current renderer's 9.9 ms (village scene reference).

If the frame-time criterion fails, the work stops there and this document says why.

## After the prototype

More scenes follow, from the simplest to the heaviest. Each new scene adds its unsupported ops to the implementation list. The default changes only after Asagiri draws whole frames in all areas that were
tested.

## Building

NXAevora pins one commit of this repository and builds it as a static library. Asagiri has its own tests that run without the guest software: recorded synthetic lists in, Vulkan validation and image compare out.

## Language

Asagiri is written in C++23. It builds in the toolchain of NXAevora Engine (MSYS2 CLANG64) without a new dependency, and the engine is C and C++ too. Rust was considered. Its checks help least in the two
places with the most risk here, the Vulkan calls and the memory shared with the guest. The public interface is C, so this choice does not bind the engine.

## Open questions

- Can imported memory be the copy source of the upload, and does this save the CPU copy? It is not measured.
- Does the software keep the fence contract everywhere? The debug mode of principle 2 answers this.
- Are the same lists submitted again in later frames? If so, their translated form can be kept.
- What does the GPU do between passes? Only the time inside passes is measured.
- What is the CPU cost of recording native values beside the register words? The guest thread is already at 15.4 ms in the heavy scene.
- Which scene is the simplest full-frame target for the vertical slice? The op coverage of each candidate scene needs to be counted.
