<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Asagiri Renderer

Asagiri Renderer (朝霧, morning mist in Japanese) is a Vulkan renderer for [NXAevora Engine](https://github.com/nxaevora/NXAevora), targeting specific NX software.

## Status

The design of the prototype is written. Read it in [docs/design.md](docs/design.md). There is no renderer code yet, so there is nothing to build and nothing to run.

## Why a new renderer

The current renderer of NXAevora comes from ScarletNX. It is generic and is made to run many titles. Asagiri is made around the way that its target software draws, so it can leave out work that a generic renderer must do.

The goal is 60 frames each second in heavy scenes, with a correct picture. That is a goal, not a result. No measurement of Asagiri exists.

## Plan

The memory import test is done, and the design uses one upload for each frame and range. Next, we will build a prototype that does only the skinning, and compare it with the current renderer in the same scene. Work continues only if the result is good. The [design](docs/design.md) has the details and the pass criteria. NXAevora keeps using its current renderer until Asagiri can replace it.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open an issue or send a pull request.

## Legal

Asagiri Renderer is an independent project. It is not affiliated with or endorsed by any platform holder or game publisher.

This repository contains no game files, no keys and no extracted assets. You must own the software to use any renderer built for it.

## License

Asagiri Renderer is free software under the GNU General Public License, version 3 or later. See [LICENSE](LICENSE). Files that come from other projects are listed in [docs/CREDITS.md](docs/CREDITS.md).
