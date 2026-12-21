<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright 2026 the NXAevora contributors -->

# Contributing

Thank you for your interest. This file tells what a change must follow.

## Before you start

The architecture is accepted and the first prototype is being built. Open an issue before you write code. Keep one pull request for one subject.

## Asagiri rules

- The public interface is one C header and its structures carry a size and a version field, and no Vulkan object changes its owner through a call.
- Tests run without the guest software, taking recorded synthetic lists in and producing Vulkan validation and image compare out.
- A prototype change sits behind a switch that is off by default and is compared with the current renderer in the same scene.

## Game data stays out

Nothing of the game goes into git, an issue, a pull request or a comment. This includes keys, dumps (NSP, XCI, NCA), extracted files, recompiled code, saves, logs that hold game data, and shader or texture dumps.

## Licenses

Asagiri is GPL-3.0-or-later. A new file starts with this line, in the comment syntax of its language, and the copyright line of the project:

```
SPDX-License-Identifier: GPL-3.0-or-later
Copyright 2026 the NXAevora contributors
```

By contributing, you agree that your work is released under this license.

You can port code that is under GPL-3.0, GPL-2.0-or-later (for example yuzu, suyu, sudachi, Citron and Eden), LGPL, MIT, BSD, ISC, zlib or Apache 2.0. Keep its copyright lines, say where it came from, and list it in the credits.

You cannot port code that is GPL-2.0-only. Atmosphere is GPL-2.0-only. You can read it to learn how Horizon behaves, but do not port it.

## Disassembly

Disassembly is only a reference. Never put disassembled code into the renderer.

## Checks

The workflow `Repository checks` runs these commands for each pull request and each push to `main`:

- `python -m unittest discover -s tools -p "test_*.py"` runs the tests of the tools.
- `python tools/check_spdx.py` fails when a tracked file has no license header. Each header line must be one complete comment line.
- `python tools/check_game_data.py` fails when a tracked file is game data or holds a key.

Run the same commands before you send a pull request.

## Code

- Give each function one job. Extract a helper when it makes the flow clear or when the rule is reusable.
- Write ownership, lifetime, error handling and fallback behavior explicitly.
- Use a named constant for each threshold or setting that has a meaning. Document why a workaround exists.
- Prefer early checks and simple control flow. Avoid deeply nested branches and unrelated refactors.
- Comments tell the intent, the assumptions and the limits. A comment has 4 lines at most.
- Code identifiers, comments and project documents are in English.

## Commits

A commit has a short subject in the imperative. The body says why, and how you verified the change. Commit messages and documents are plain prose. They have no em dash between clauses, no semicolon between sentences and no spaced hyphen used as a dash.

Each commit message ends with a `Co-Authored-By` line for each AI tool that did work for the change, and names that work in one line of the body. No such work, no line.

## Pull requests

Keep a pull request small and about one subject. Describe what it changes, why, and what you ran to check it.

A pull request body follows `.github/pull_request_template.md`. Keep all sections and fill each field. In "AI tools", keep only the line that applies and name each tool and model.

## AI tools

AI is the primary means of development. Human maintainers determine the project's direction, verify functionality, review and approve changes, and manage the project. Name each AI tool and model that you use, in the commit message and in the pull request.
