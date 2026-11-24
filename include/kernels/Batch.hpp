#pragma once

#include <core/Config.hpp>
#include <core/PackFormat.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace osubilstm::kernels
{
    enum class Precision
    {
        Float32,
        Float16
    };

    inline constexpr uint32_t WINDOW_NOISE = 1;
    inline constexpr uint32_t WINDOW_FLIP_X = 2;
    inline constexpr uint32_t WINDOW_FLIP_Y = 4;
    inline constexpr uint32_t WINDOW_JITTER = 8;
    inline constexpr uint32_t WINDOW_DRAFT = 16;
    inline constexpr uint32_t WINDOW_CONTEXT = 32;
    inline constexpr uint32_t WINDOW_EMPTY = 64;
    inline constexpr uint32_t WINDOW_STAR_HIDDEN = 128;
    inline constexpr uint32_t WINDOW_TIMING_HIDDEN = 256;
    inline constexpr uint32_t WINDOW_FIX = 512;
    inline constexpr uint32_t WINDOW_TRAIN_KNOWN = 1024;
    inline constexpr uint32_t WINDOW_KNOBS_HIDDEN = 2048;

    inline constexpr uint8_t FRAME_BEAT = 1;
    inline constexpr uint8_t FRAME_DOWNBEAT = 2;
    inline constexpr uint8_t FRAME_KIAI = 4;
    inline constexpr uint8_t FRAME_TIMED = 8;
    inline constexpr uint8_t FRAME_VALID = 16;
    inline constexpr uint32_t TAGS_KNOWN = 1;
    inline constexpr uint32_t TAGS_HIDDEN = 2;
    inline constexpr uint32_t DESCRIPTORS_AVAILABLE = 4;
    inline constexpr uint32_t ALL_DESCRIPTORS = (1u << config::N_DESCRIPTORS) - 1u;
    inline constexpr uint32_t LEGACY_KNOB_MASK = (1u << config::N_LEGACY_KNOBS) - 1u;
    inline constexpr uint32_t ALL_METRIC_LEVELS = (1u << config::N_METRIC_LEVELS) - 1u;
    inline constexpr uint8_t NO_PATH_SHAPE = 255;

    inline constexpr uint8_t TARGET_NOTE = 1;
    inline constexpr uint8_t TARGET_POSITION_MASK = 2;
    inline constexpr uint8_t TARGET_ANGLE_MASK = 4;
    inline constexpr uint8_t TARGET_SHAPE_MASK = 8;
    inline constexpr uint8_t TARGET_HITSOUND_MASK = 16;
    inline constexpr uint8_t TARGET_PRIMARY_SLIDER = 32;
    inline constexpr uint8_t TARGET_ANGLE_VALID = 64;
    inline constexpr uint8_t TARGET_SHAPE_VALID = 128;
    inline constexpr uint8_t SOUND_NEW_COMBO = 8;
    inline constexpr uint8_t SOUND_HAS_HITSOUND = 16;

    struct DatasetView
    {
        const int8_t* Mfcc = nullptr;
        const pack::NoteEvent* Events = nullptr;
        const pack::SliderGeometry* Geometry = nullptr;
        const pack::TimingRecord* Timing = nullptr;
        const pack::DiffRecord* Diffs = nullptr;
        const pack::SetRecord* Sets = nullptr;
        const pack::MusicFrame* Music = nullptr;
        const pack::NoteSound* Sounds = nullptr;
        const pack::DiffInfo* Infos = nullptr;
        const uint8_t* PathShapes = nullptr;
        const uint8_t* MirroredShapes = nullptr;
        int StreamedWindow = 0;
    };

    struct WindowRef
    {
        uint32_t Diff;
        uint32_t Start;
    };

    struct WindowState
    {
        uint32_t Diff;
        uint32_t Start;
        uint64_t SetFirstFrame;
        int Actual;
        int SongFrames;
        uint32_t Flags;
        uint32_t FirstEvent;
        uint32_t EventCount;
        float PhaseShift;
        float TempoScale;
        float KeepGeometry;
        uint32_t SpanStart;
        uint32_t SpanEnd;
        uint32_t HiddenLevels;
        float Descriptors[config::N_DESCRIPTORS];
        float Tags[config::N_TAGS];
        uint32_t HiddenDescriptors;
        uint32_t TagState;
        uint64_t Seed;
    };

    struct AugmentSettings
    {
        int Enabled = 0;
        int ForceDraft = 0;
        int ForceContext = 1;
        int ForceTimingHidden = 0;
        int TrainKnownNotes = 0;
        int ForceKnobsHidden = 0;
        uint32_t ForceHiddenDescriptors = 0;
        int ForceTagsHidden = 0;
        float NoiseProbability = static_cast<float>(config::NOISE_PROB);
        float NoiseSigma = config::NOISE_SIGMA;
        float MirrorProbability = static_cast<float>(config::MIRROR_PROB);
        float JitterProbability = static_cast<float>(config::TIMING_JITTER_PROB);
        float JitterFrames = static_cast<float>(config::PHASE_JITTER_FRAMES);
        float TempoJitter = static_cast<float>(config::BPM_JITTER);
        float DraftProbability = static_cast<float>(config::PLACEMENT_MODE_PROB);
        float StarHiddenProbability = static_cast<float>(config::STAR_HIDDEN_PROB);
        float TimingHiddenProbability = static_cast<float>(config::TIMING_HIDDEN_PROB);
        float FixProbability = static_cast<float>(config::FIX_MODE_PROB);
        float MetricMaskProbability = static_cast<float>(config::METRIC_MASK_PROB);
        float KnobHiddenProbability = static_cast<float>(config::KNOB_HIDDEN_PROB);
        float DescriptorSubsetProbability = static_cast<float>(config::DESCRIPTOR_SUBSET_PROB);
        float TagHiddenProbability = static_cast<float>(config::TAG_HIDDEN_PROB);
        uint64_t Seed = 0;
    };

    struct BatchLayout
    {
        int Batch = config::BATCH_SIZE;
        int Window = config::WINDOW_SIZE;
        int InputRows = config::RHYTHM_INPUT_SIZE;
        int InputStride = config::AlignUp(config::RHYTHM_INPUT_SIZE, config::INPUT_ALIGNMENT);
    };

    struct StepSource
    {
        const WindowRef* Windows = nullptr;
        const int* Step = nullptr;
        const int* WindowCount = nullptr;
    };

    struct FrameTarget
    {
        uint8_t Flags;
        uint8_t TypeMask;
        uint8_t DistBin;
        uint8_t AngleBin;
        uint8_t SliderDirectionBin;
        uint8_t SliderLengthBin;
        uint8_t ShapeClass;
        uint8_t Sound;
        uint8_t NormalSet;
        uint8_t AdditionSet;
        uint8_t FrameFlags;
        uint8_t TempoClass;
        float SliderDuration;
        float Shape[config::N_SHAPE];
        uint8_t DensityQ;
        uint8_t VolumeClass;
        uint8_t SampleIndexClass;
        uint8_t BodyAdditions;
        uint8_t EdgeAdditions;
        uint8_t RepeatClass;
        uint8_t SvClass;
        uint8_t PathShape;
    };

    static_assert(sizeof(FrameTarget) == 48);

    void InitializeShapePrototypes();
    void LaunchWindowSetup(const DatasetView& data, const StepSource& source, const BatchLayout& layout, const AugmentSettings& augment, WindowState* states, cudaStream_t stream);
    void LaunchGather(const DatasetView& data, const WindowState* states, const BatchLayout& layout, Precision precision, void* inputs, cudaStream_t stream);
    void LaunchTargets(const DatasetView& data, const WindowState* states, const BatchLayout& layout, FrameTarget* targets, cudaStream_t stream);
    void LaunchExpandTargets(const FrameTarget* targets, const BatchLayout& layout, float* dense, cudaStream_t stream);
}
