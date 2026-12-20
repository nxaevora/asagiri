// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "gpu_context.h"

struct WatchCounts {
    size_t reported = 0;
    size_t expected = 0;
    bool reportedKnown = false;
};

CaseResult runCaseSmall(GpuContext& context);
CaseResult runCaseLarge(GpuContext& context);
CaseResult runCasePieces(GpuContext& context);
CaseResult runCaseCommittedBlocks(GpuContext& context);
CaseResult runCaseHoles(GpuContext& context);
CaseResult runCaseLateWrite(GpuContext& context);
CaseResult runCaseWatch(GpuContext& context, WatchCounts& counts);
CaseResult runCaseWatchReset(GpuContext& context, WatchCounts& counts);
CaseResult runCaseWatchSubmit(GpuContext& context, WatchCounts& counts);
