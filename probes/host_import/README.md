<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Host memory import probe

This program tests `VK_EXT_external_memory_host` on Windows. It checks if a
Vulkan driver can read memory from a `VirtualAlloc` reservation in place and
how fast the GPU reads it. It is a compute-only probe. It writes no files.

## Build

Use the MSYS2 CLANG64 shell. CMake fetches Vulkan-Headers 1.4.365 and uses
`glslangValidator` to compile `read.comp` into the executable.

```sh
cmake -S probes/host_import -B build/host_import -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host_import
```

## Run

```sh
build/host_import/asagiri-host-import.exe
build/host_import/asagiri-host-import.exe --device 1
```

Without `--device`, the first discrete GPU is used. All devices are listed.

## Read the output

- The header lists the devices, the selected device and driver, the host
  pointer alignment, allocation limits, and the memory types for a host pointer.
- Each case line is `case <name>: ok`, `failed (<call>, <VkResult>)`, or
  `skipped (<reason>)`. A sum mismatch shows `failed (sum check, VK_SUCCESS)`.
- `speed` shows the median of 10 timestamped runs in GB/s for a linear `uint`
  sum and a 16-byte read with a 128-byte stride. The `cpu time` line shows one
  import and one free of 64 MiB.
- `validation` shows the count of Khronos validation warnings and errors.
- The exit code is 0 only when `small` and `late-write` are `ok`.
- The `holes` import runs last, after the other cases and the speed runs.
- `watch-reset`: import, reset the write watch, write the 6 pages on the CPU, check the reported pages. The next line shows the counts.
- `watch-submit`: import, reset the write watch, GPU reads the full range and the CPU waits for the fence, write the 6 pages, check the reported pages. The next line shows the counts.
- `committed-blocks`: `holes` layout, one import for each committed 2 MB block, GPU sum check of the first and the last block.
