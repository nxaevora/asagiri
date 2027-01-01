// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace asagiri_op {

inline constexpr uint32_t kEntryHeaderBytes = 16;
inline constexpr uint32_t kEntryAlignBytes = 8;
inline constexpr uint32_t kNativeVersion = 1;
inline constexpr uint32_t kNativeHeaderBytes = 8;
inline constexpr uint32_t kMaxRenderTargets = 8;
inline constexpr uint32_t kMaxVertexStreams = 16;
inline constexpr uint32_t kMaxVertexAttribs = 16;
inline constexpr uint32_t kMaxProgramWords = 178;
inline constexpr uint32_t kMaxProgramStages = 6;
inline constexpr uint32_t kMaxXfbStreams = 4;
inline constexpr uint32_t kProgramStageRecordBytes = 112;
inline constexpr uint32_t kBindStateMaxWords = 5;
inline constexpr uint32_t kRasterWordCount = 3;
inline constexpr uint32_t kMaxBindSlots = 128;
inline constexpr uint32_t kMaxImageBinds = 16;
inline constexpr uint32_t kMaxUpdateUniformWords = 186;

inline constexpr uint32_t kNvnOpSetTexturePool = 1;
inline constexpr uint32_t kNvnOpSetSamplerPool = 2;
inline constexpr uint32_t kNvnOpSetRenderTargets = 3;
inline constexpr uint32_t kNvnOpSetViewport = 4;
inline constexpr uint32_t kNvnOpSetScissor = 5;
inline constexpr uint32_t kNvnOpClearColor = 6;
inline constexpr uint32_t kNvnOpBarrier = 7;
inline constexpr uint32_t kNvnOpCall = 8;
inline constexpr uint32_t kNvnOpSetStencil = 9;
inline constexpr uint32_t kNvnOpSetBlendColor = 10;
inline constexpr uint32_t kNvnOpSetAlphaRef = 11;
inline constexpr uint32_t kNvnOpBindTexture = 12;
inline constexpr uint32_t kNvnOpBindBuffer = 13;
inline constexpr uint32_t kNvnOpBindState = 14;
inline constexpr uint32_t kNvnOpDraw = 15;
inline constexpr uint32_t kNvnOpDispatch = 16;
inline constexpr uint32_t kNvnOpBindProgram = 17;
inline constexpr uint32_t kNvnOpSetRaster = 18;
inline constexpr uint32_t kNvnOpBindVertexAttrib = 19;
inline constexpr uint32_t kNvnOpBindVertexStream = 20;
inline constexpr uint32_t kNvnOpSetDepthRange = 21;
inline constexpr uint32_t kNvnOpClearDepthStencil = 22;
inline constexpr uint32_t kNvnOpClearTexture = 23;
inline constexpr uint32_t kNvnOpCopyTexture = 24;
inline constexpr uint32_t kNvnOpReportCounter = 25;
inline constexpr uint32_t kNvnOpBindImage = 26;
inline constexpr uint32_t kNvnOpResetCounter = 27;
inline constexpr uint32_t kNvnOpTransformFeedback = 28;
inline constexpr uint32_t kNvnOpSignalEvent = 29;
inline constexpr uint32_t kNvnOpWaitEvent = 30;
inline constexpr uint32_t kNvnOpReportValue = 31;
inline constexpr uint32_t kNvnOpFenceSync = 32;
inline constexpr uint32_t kNvnOpWaitSync = 33;
inline constexpr uint32_t kNvnOpCopyBuffer = 34;
inline constexpr uint32_t kNvnOpClearBuffer = 35;
inline constexpr uint32_t kNvnOpUpdateUniform = 36;
inline constexpr uint32_t kNvnOpCopyBufferTexture = 37;
inline constexpr uint32_t kNvnOpDownsample = 38;

enum class DecodeResultCode : uint32_t {
    Ok = 0,
    InvalidArgument = 1,
    TruncatedHeader = 2,
    TruncatedPayload = 3,
    InvalidEntrySize = 4,
    UnsupportedOp = 5,
    InvalidLegacyPayload = 6,
    InvalidNativeVersion = 7,
    InvalidNativeBlock = 8,
    OutOfMemory = 9
};

struct TextureView {
    uint32_t flags = 0;
    uint32_t base_level = 0;
    uint32_t level_count = 0;
    uint32_t base_layer = 0;
    uint32_t layer_count = 0;
    uint32_t format = 0;
    uint32_t swizzle[4] = {};
    uint32_t depth_stencil_mode = 0;
    uint32_t target = 0;
};

struct Target {
    uint64_t texture = 0;
    uint32_t generation = 0;
    uint32_t has_view = 0;
    TextureView view;
};

struct RenderTargets {
    uint32_t count = 0;
    Target color[kMaxRenderTargets];
    Target depth;
};

struct Pool {
    uint64_t pool = 0;
    uint32_t generation = 0;
    uint32_t native_epoch = 0;
    bool operator==(const Pool&) const = default;
};

using SetPool = Pool;

struct Dispatch {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
    uint32_t reserved = 0;
};

struct ClearTexture {
    Target target;
    uint32_t kind = 0;
    uint32_t mask = 0;
    uint32_t region[6] = {};
    uint32_t color[4] = {};
};

struct CopyTexture {
    Target dst;
    Target src;
    uint32_t flags = 0;
    uint32_t reserved = 0;
    uint32_t dst_region[6] = {};
    uint32_t src_region[6] = {};
};

struct ReportCounter {
    uint32_t type = 0;
    uint32_t reserved = 0;
    uint64_t address = 0;
    uint32_t query_kind = 0;
    uint32_t report_count = 0;
    uint32_t stride = 0;
    bool has_native = false;
};

struct BindImage {
    uint32_t stage = 0;
    uint32_t first = 0;
    uint32_t count = 0;
    uint32_t plural = 0;
    uint64_t handle[kMaxImageBinds] = {};
};

inline bool valid_image_binding(const BindImage& value) {
    return value.stage < kMaxProgramStages && value.first < kMaxBindSlots && value.count > 0 &&
           value.count <= kMaxImageBinds && value.count <= kMaxBindSlots - value.first;
}

struct ResetCounter {
    uint32_t type = 0;
    uint32_t reserved = 0;
    uint32_t reset_word_table_index = 0;
    bool has_native = false;
};

struct TransformFeedback {
    uint32_t kind = 0;
    uint32_t reserved = 0;
    uint64_t address = 0;
};

struct SignalEvent {
    uint64_t event = 0;
    uint32_t generation = 0;
    uint32_t mode = 0;
    uint32_t value = 0;
    uint32_t location = 0;
};

struct WaitEvent {
    uint64_t event = 0;
    uint32_t generation = 0;
    uint32_t mode = 0;
    uint32_t value = 0;
    uint32_t reserved = 0;
};

struct ReportValue {
    uint32_t value = 0;
    uint32_t reserved = 0;
    uint64_t address = 0;
};

struct FenceSync {
    uint64_t sync = 0;
    uint32_t generation = 0;
    uint32_t condition = 0;
    uint32_t flags = 0;
};

struct WaitSync {
    uint64_t sync = 0;
    uint32_t generation = 0;
    uint32_t reserved = 0;
};

struct CopyBuffer {
    uint64_t src = 0;
    uint64_t dst = 0;
    uint64_t size = 0;
};

struct ClearBuffer {
    uint64_t dst = 0;
    uint64_t size = 0;
    uint32_t value = 0;
    uint32_t reserved = 0;
};

struct UpdateUniform {
    uint64_t address = 0;
    uint32_t size256 = 0;
    uint32_t offset = 0;
    uint32_t words = 0;
    uint32_t reserved = 0;
    uint32_t data[kMaxUpdateUniformWords] = {};
};

struct CopyBufferTexture {
    uint64_t buffer = 0;
    Target target;
    uint32_t region[6] = {};
    uint32_t flags = 0;
    uint32_t row_stride = 0;
    uint32_t image_stride = 0;
    uint32_t to_texture = 0;
    uint32_t reserved = 0;
};

struct Downsample {
    Target src;
    Target dst;
    uint32_t tiled = 0;
    uint32_t reserved = 0;
};

struct Draw {
    uint32_t kind = 0;
    uint32_t mode = 0;
    uint32_t type = 0;
    uint32_t count = 0;
    uint32_t first = 0;
    uint32_t base_vertex = 0;
    uint32_t base_instance = 0;
    uint32_t instances = 0;
    uint64_t address = 0;
};

struct BindTexture {
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint64_t handle = 0;
    uint32_t plural = 0;
    uint64_t texture = 0;
    uint32_t generation = 0;
    uint32_t resolved = 0;
    bool has_native = false;
};

struct BindBuffer {
    uint32_t kind = 0;
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint32_t plural = 0;
    uint64_t addr = 0;
    uint64_t size = 0;
    uint64_t buffer = 0;
    uint32_t generation = 0;
    uint32_t resolved = 0;
    bool has_native = false;
};

struct BindVertexStream {
    uint32_t count = 0;
    uint32_t stride[kMaxVertexStreams] = {};
    uint32_t divisor[kMaxVertexStreams] = {};
};

struct Viewport {
    uint32_t index = 0;
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
};

struct Scissor {
    uint32_t index = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;
};

struct Stencil {
    uint32_t which = 0;
    uint32_t face = 0;
    uint32_t value = 0;
    uint32_t reserved = 0;
};

struct BlendColor {
    uint32_t color[4] = {};
};

struct AlphaRef {
    uint32_t bits = 0;
    uint32_t reserved = 0;
};

struct Barrier {
    uint32_t bits = 0;
    uint32_t reserved = 0;
};

struct DepthRange {
    uint32_t index = 0;
    uint32_t depth_mode = 0;
    uint32_t near_bits = 0;
    uint32_t far_bits = 0;
};

struct ClearColor {
    uint32_t index = 0;
    uint32_t mask = 0;
    uint32_t color[4] = {};
};

struct ClearDepthStencil {
    uint32_t depth_bits = 0;
    uint32_t depth_enable = 0;
    uint32_t stencil = 0;
    uint32_t stencil_mask = 0;
};

struct BindStateValues {
    uint32_t kind = 0;
    uint32_t logic_op = 0;
    uint32_t alpha_test = 0;
    uint32_t blend_enable[8] = {};
    uint32_t depth_test_enable = 0;
    uint32_t depth_write_enable = 0;
    uint32_t depth_func = 0;
    uint32_t stencil_test_enable = 0;
    uint32_t front_func = 0;
    uint32_t front_fail = 0;
    uint32_t front_zfail = 0;
    uint32_t front_zpass = 0;
    uint32_t back_func = 0;
    uint32_t back_fail = 0;
    uint32_t back_zfail = 0;
    uint32_t back_zpass = 0;
    uint32_t target = 0;
    uint32_t advanced_mode = 0;
    uint32_t advanced_overlap = 0;
    uint32_t advanced_premultiplied_src = 0;
    uint32_t advanced_normalized_dst = 0;
    uint32_t rgb_equation = 0;
    uint32_t alpha_equation = 0;
    uint32_t blend_func[4] = {};
    uint32_t cull_face = 0;
    uint32_t front_face = 0;
    uint32_t polygon_mode = 0;
    uint32_t polygon_offset_enables = 0;
    uint32_t enable = 0;
    uint32_t alpha_to_coverage_enable = 0;
    uint32_t dither = 0;
    uint32_t sample_locations_enable = 0;
    uint32_t grid_enable = 0;
    uint32_t samples = 0;
    uint32_t coverage_modulation_mode = 0;
    uint32_t raster_samples = 0;
    uint32_t coverage_to_color_enable = 0;
    uint32_t coverage_to_color_output = 0;
    uint32_t sample_locations[4] = {};
    uint32_t channel_mask[8][4] = {};
    uint32_t patches = 0;
    float inner_levels[2] = {};
    float outer_levels[4] = {};
    uint32_t restart_enable = 0;
    uint32_t restart_index = 0;
    uint32_t form = 0;
    uint32_t condition = 0;
    uint64_t sync = 0;
};

inline constexpr uint32_t kStateRenderEnable = 10;
// All fields between adjacent offsets are contiguous 32-bit scalars or arrays.
// Index in native state-kind order, ending before the gap preceding sync.
inline constexpr uint16_t field_offsets[] = {
    offsetof(BindStateValues, logic_op), offsetof(BindStateValues, depth_test_enable),
    offsetof(BindStateValues, target), offsetof(BindStateValues, cull_face),
    offsetof(BindStateValues, enable), offsetof(BindStateValues, channel_mask),
    offsetof(BindStateValues, patches), offsetof(BindStateValues, inner_levels),
    offsetof(BindStateValues, outer_levels), offsetof(BindStateValues, restart_enable),
    offsetof(BindStateValues, form), offsetof(BindStateValues, condition) + sizeof(BindStateValues::condition)
};
static_assert(std::size(field_offsets) == kStateRenderEnable + 2);

constexpr uint16_t field_size(uint32_t kind) { return field_offsets[kind + 1] - field_offsets[kind]; }

// Active decoded fields within BindStateValues. Render-enable's sync follows
// the payload separately so its alignment padding never participates in equality.
struct BindStateFields {
    uint32_t kind;
    uint16_t offset, size;
    const uint8_t* data;
    uint64_t sync;

    void store(BindStateValues& dst) const noexcept {
        dst.kind = kind;
        std::memcpy(reinterpret_cast<uint8_t*>(&dst) + offset, data, size);
        if (kind == kStateRenderEnable) { dst.sync = sync; }
    }
};

struct BindState {
    uint32_t kind = 0;
    uint32_t words = 0;
    uint32_t w[kBindStateMaxWords] = {};
    BindStateValues values;
};

struct XfbStream {
    uint32_t buffer_index = 0;
    uint32_t stride = 0;
    uint32_t layout_id = 0;
};

struct ProgramStage {
    uint32_t stage = 0;
    uint32_t kind = 0;
    uint32_t code_offset = 0;
    uint32_t cb_offset = 0;
    uint32_t header_value = 0;
    uint32_t header_control = 0;
    uint32_t fragment_d8 = 0;
    uint32_t fragment_489 = 0;
    uint32_t fragment_65b = 0;
    uint32_t fragment_1d5 = 0;
    uint32_t fragment_3d0 = 0;
    uint32_t fragment_3d1 = 0;
    uint32_t fragment_084 = 0;
    uint32_t fragment_3c7 = 0;
    uint32_t xfb_count = 0;
    XfbStream xfb[kMaxXfbStreams];
    uint32_t compute_code_offset = 0;
    uint32_t compute_cb_offset = 0;
    uint32_t compute_h6fc = 0;
    uint32_t compute_h710 = 0;
    uint32_t compute_h70c = 0;
    uint32_t compute_block_x = 0;
    uint32_t compute_block_y = 0;
    uint32_t compute_block_z = 0;
    uint32_t compute_shared_bytes = 0;
    uint32_t compute_local_pos = 0;
    uint32_t compute_local_neg = 0;
    uint32_t compute_local_crs = 0;
    uint32_t compute_barriers = 0;
    uint32_t compute_h6f8 = 0;
    uint32_t compute_h778_low = 0;
    uint32_t compute_h778_high = 0;
    uint32_t compute_flags = 0;
};

struct ProgramBinding {
    uint64_t program = 0, set_ns = 0;
    uint32_t stage_mask = 0, program_mask = 0, generation = 0;
    bool operator==(const ProgramBinding&) const = default;
};

struct BindProgram {
    uint64_t program = 0;
    uint64_t set_ns = 0;
    uint32_t stage_mask = 0;
    uint32_t program_mask = 0;
    uint32_t word_count = 0;
    uint32_t words[kMaxProgramWords] = {};
    uint32_t generation = 0;
    uint32_t stage_count = 0;
    ProgramStage stages[kMaxProgramStages];
};

struct VertexAttribValue {
    uint32_t enabled = 0;
    uint32_t format_index = 0;
    uint32_t relative_offset = 0;
    uint32_t stream_index = 0;
};

struct BindVertexAttrib {
    uint32_t count = 0;
    uint32_t w[kMaxVertexAttribs] = {};
    VertexAttribValue attribs[kMaxVertexAttribs];
};

struct RasterValues {
    uint32_t which = 0;
    uint32_t depth_bounds_enabled = 0;
    float min_depth = 0.0f;
    float max_depth = 0.0f;
    uint32_t discard = 0;
    float polygon_offset_factor = 0.0f;
    float polygon_offset_units = 0.0f;
    float polygon_offset_clamp = 0.0f;
    uint32_t depth_clamp_near = 0;
    float line_width = 0.0f;
    float point_size = 0.0f;
};

struct SetRaster {
    uint32_t which = 0;
    uint32_t w[kRasterWordCount] = {};
    RasterValues values;
};

inline constexpr uint32_t kNvnOpEffectPoint = 0x100u;
inline constexpr uint32_t kNvnOpBindTargetName = 0x101u;
inline constexpr uint32_t kMaxSyntheticNameBytes = 128u;

struct EffectPoint {
    uint32_t name_bytes = 0;
    char point_name[kMaxSyntheticNameBytes]{};
    std::string_view view() const noexcept { return {point_name, name_bytes}; }
};

struct BindTargetName {
    uint64_t texture = 0;
    uint32_t generation = 0;
    uint32_t name_bytes = 0;
    char name[kMaxSyntheticNameBytes]{};
    std::string_view view() const noexcept { return {name, name_bytes}; }
};

using DecodedValue =
    std::variant<Draw, BindTexture, BindBuffer, BindVertexStream, Viewport, Scissor, RenderTargets, Stencil, BlendColor,
                 AlphaRef, DepthRange, ClearColor, ClearDepthStencil, Barrier, BindState, BindProgram, BindVertexAttrib,
                 SetRaster, Pool, Dispatch, ClearTexture, CopyTexture, ReportCounter, BindImage, ResetCounter,
                 TransformFeedback, SignalEvent, WaitEvent, ReportValue, FenceSync, WaitSync, CopyBuffer, ClearBuffer,
                 UpdateUniform, CopyBufferTexture, Downsample, EffectPoint, BindTargetName>;

struct DecodedOp {
    uint32_t code = 0;
    DecodedValue value;
    size_t offset = 0; // Byte offset of the entry header in its command list.
};

inline constexpr uint32_t kNoWorkIndex = UINT32_MAX;
struct DecodedStream;

// Internal submission opcode. Native object tails have already been validated.
inline constexpr uint16_t kBindBufferRun = UINT16_MAX;
inline constexpr uint16_t kBindTextureRun = UINT16_MAX - 1;
struct CompactBufferBind {
    uint64_t addr, size;
    uint8_t kind, stage, slot, pad;
};
static_assert(sizeof(CompactBufferBind) == 24);

struct CompactTextureBind {
    uint64_t offset;
    BindTexture bind;
};
static_assert(std::is_trivially_copyable_v<CompactTextureBind>);

// Small values are inline. Larger values use word offsets so growing the arena
// never invalidates a previously decoded list.
struct alignas(8) CompactOp {
    uint64_t offset = 0;
    uint32_t work_index = kNoWorkIndex;
    uint16_t code = 0;
    uint16_t flags = 0;
    struct BindBufferRun { uint32_t first, count; };
    struct BindTextureRun { uint32_t first, count; };
    struct Ref { uint32_t word, bytes; };
    static constexpr uint16_t kBindingOnly = 2;
    struct ProgramInfo { ProgramBinding binding; uint32_t feedback_stride; };
    union {
        Ref arena;
        BindBufferRun bind_run;
        BindTextureRun texture_run;
        ProgramInfo program_info;
        std::byte data[48];
    };
    CompactOp() noexcept : data{} {}
    // Stream decoder only. Begin the byte array lifetime without clearing its
    // unused tail. Consumers read exactly the active payload or the arena ref.
    CompactOp(uint16_t opcode, uint64_t position) noexcept : offset(position), code(opcode) {
        data[0] = std::byte{};
    }
    template<class T>
    T copy_inline() const noexcept {
        static_assert(sizeof(T) <= sizeof(data) && std::is_trivially_copyable_v<T>);
        T value;
        std::memcpy(&value, data, sizeof(T));
        return value;
    }
    // Only for entries validated by decode_command_stream_append.
    ProgramBinding program(const DecodedStream& stream, uint32_t* feedback_stride = nullptr) const noexcept {
        if (flags != kBindingOnly) { return arena_program(stream, feedback_stride); }
        if (feedback_stride && (program_info.binding.stage_mask & 1)) {
            *feedback_stride = program_info.feedback_stride;
        }
        return program_info.binding;
    }
    ProgramBinding arena_program(const DecodedStream&, uint32_t*) const noexcept;
    bool needs_expansion() const noexcept {
        return flags && code != kNvnOpBindBuffer && !(code == kNvnOpBindProgram && flags == kBindingOnly);
    }
    BindStateFields bind_state(const DecodedStream&) const noexcept;
    SetRaster raster() const noexcept;
    void expand(const DecodedStream& stream, DecodedOp& out) const noexcept;
};
static_assert(sizeof(CompactOp) == 64 && alignof(CompactOp) == 8);
static_assert(std::is_trivially_copyable_v<CompactOp>);

struct DecodedListRange {
    uint32_t op_begin = 0;
    // op_count covers the compact private stream; logical_count retains wire ops.
    uint32_t op_count = 0;
    uint32_t logical_count = 0;
};

struct DecodedStream {
    std::vector<CompactOp> ops;
    std::vector<CompactBufferBind> binds;
    std::vector<CompactTextureBind> texture_runs;
    std::vector<uint64_t> arena;
    std::vector<DecodedListRange> lists;
    DecodeResultCode status = DecodeResultCode::Ok;

    void reserve_bytes(size_t bytes, uint64_t* reallocs = nullptr, bool texture_runs_enabled = false);
    void clear() noexcept {
        ops.clear();
        binds.clear();
        texture_runs.clear();
        arena.clear();
        lists.clear();
        status = DecodeResultCode::Ok;
    }
};

inline BindStateFields CompactOp::bind_state(const DecodedStream& stream) const noexcept {
    const auto* src = reinterpret_cast<const uint8_t*>(stream.arena.data() + arena.word);
    uint32_t kind;
    std::memcpy(&kind, src + offsetof(BindState, kind), sizeof(kind));
    if (kind > kStateRenderEnable) { return {kind, 0, 0, nullptr, 0}; }
    const auto* data = src + offsetof(BindState, values);
    uint64_t sync = 0;
    if (kind == kStateRenderEnable) { std::memcpy(&sync, data + field_size(kind), sizeof(sync)); }
    return {kind, field_offsets[kind], field_size(kind), data, sync};
}

// Full retains program words and native stage records for expand(). Submission
// only needs the validated binding and stream-zero transform feedback stride.
enum class ProgramDecode { Full, Submission };

// Appends one list atomically. On failure prior lists stay valid and status describes the error.
bool decode_command_stream_append(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                                  uint64_t* reallocs = nullptr, ProgramDecode programs = ProgramDecode::Full,
                                  bool texture_runs_enabled = false);

// Uncounted submissions only. Shares validation and rollback with ordinary append.
bool append_small(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                  uint64_t* reallocs, bool texture_runs_enabled);

struct DecodeResult {
    DecodeResultCode code = DecodeResultCode::Ok;
    std::vector<DecodedOp> ops;
    std::string error;
};

// Returns the NVN op name for a known code, or NULL for an unknown code.
const char* op_code_name(uint32_t code);

// Decodes one command list byte arena. On failure, ops stays empty. OutOfMemory can omit the diagnostic.
DecodeResult decode_command_list(const uint8_t* data, size_t length);

} // namespace asagiri_op
