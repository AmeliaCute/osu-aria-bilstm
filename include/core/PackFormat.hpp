#pragma once

#include <core/Config.hpp>

#include <cstdint>

namespace osubilstm::pack
{
    inline constexpr uint16_t NO_GEOMETRY = 0xFFFF;
    inline constexpr int NOTE_CIRCLE = 0;
    inline constexpr int NOTE_SLIDER = 1;
    inline constexpr int NOTE_SPINNER = 2;
    inline constexpr uint8_t TYPE_CIRCLE_BIT = 1;
    inline constexpr uint8_t TYPE_SLIDER_BIT = 2;
    inline constexpr uint8_t TYPE_SPINNER_BIT = 4;
    inline constexpr uint8_t FLAG_NEW_COMBO = 1;
    inline constexpr uint8_t FLAG_HAS_HITSOUND = 16;
    inline constexpr uint8_t FLAG_DRAFT_HIDDEN = 32;
    inline constexpr int COMBO_SKIP_SHIFT = 1;
    inline constexpr int NORMAL_SET_SHIFT = 3;
    inline constexpr int ADDITION_SET_SHIFT = 5;
    inline constexpr uint8_t ADDITIONS_MASK = 7;
    inline constexpr uint8_t SAMPLE_SET_MASK = 3;
    inline constexpr uint8_t TIMING_UNINHERITED = 1;
    inline constexpr uint8_t TIMING_KIAI = 2;
    inline constexpr uint32_t SET_VALIDATION = 1;
    inline constexpr double SPAN_QUANT = 65535.0;
    inline constexpr double SPINNER_SPAN_MS = 10.0;
    inline constexpr double VELOCITY_QUANT = 1000.0;
    inline constexpr double RELATIVE_ENERGY_SCALE = 31.0;
    inline constexpr int MUSIC_BLOCK_FRAMES = 43;

    struct NoteEvent
    {
        uint32_t Frame;
        int16_t X;
        int16_t Y;
        uint8_t TypeMask;
        uint8_t Flags;
        uint8_t Sound;
        uint8_t PrevBack;
        uint16_t GeometrySlot;
        uint16_t RefBack;
    };

    struct SliderGeometry
    {
        int16_t Ctrl[8];
        uint16_t SpanQ;
        uint16_t VelocityQ;
        uint8_t Slides;
        uint8_t Curve;
        uint8_t TailAdditions;
        uint8_t TailSets;
    };

    struct TimingRecord
    {
        double OffsetMs;
        double BeatLength;
        uint8_t Meter;
        uint8_t Flags;
        uint8_t SampleSet;
        uint8_t Volume;
        int32_t StateIndex;
    };

    struct NoteSound
    {
        uint8_t Volume;
        uint8_t SampleIndex;
        uint8_t BodyAdditions;
        uint8_t EdgeAdditions;
    };

    struct MusicFrame
    {
        int8_t RelativeEnergy;
        uint8_t Onset;
        uint8_t LowOnset;
        uint8_t HighOnset;
        uint8_t Brightness;
        uint8_t Novelty;
        uint8_t RepeatLag;
        uint8_t RepeatConfidence;
    };

    struct DiffInfo
    {
        uint8_t Descriptors[config::DESCRIPTOR_SLOTS];
        uint8_t Tags[config::N_TAGS];
        uint8_t TagsKnown;
        uint8_t Reserved[7];
    };

    struct SliderPath
    {
        int16_t Points[2 * config::PATH_POINTS];
        float Length;
        uint8_t Count;
        uint8_t Curve;
        uint8_t Shape;
        uint8_t Slides;
    };

    struct ShapePrototype
    {
        float Points[2 * config::PATH_POINTS];
        float Signature[2 * config::PATH_POINTS];
        uint32_t Count;
        uint32_t Curve;
        uint32_t Members;
        float Spread;
    };

    struct SetRecord
    {
        uint64_t MfccFirstFrame;
        uint32_t FrameCount;
        uint32_t FirstDiff;
        uint32_t DiffCount;
        uint32_t Name;
        uint32_t Flags;
        uint32_t Reserved;
    };

    struct DiffRecord
    {
        uint32_t Set;
        uint32_t FirstEvent;
        uint32_t EventCount;
        uint32_t FirstGeometry;
        uint32_t GeometryCount;
        uint32_t FirstTiming;
        uint32_t TimingCount;
        uint32_t Creator;
        uint32_t Version;
        uint32_t FrameCount;
        double CircleSize;
        double ApproachRate;
        double OverallDifficulty;
        double HpDrainRate;
        double SliderMultiplier;
        double SliderTickRate;
        float Density;
        float Bpm;
        float Style[4];
        uint32_t GeneralSampleSet;
        uint32_t BeatmapId;
        float StarRating;
        uint32_t Reserved;
    };

    static_assert(sizeof(NoteEvent) == 16);
    static_assert(sizeof(SliderGeometry) == 24);
    static_assert(sizeof(TimingRecord) == 24);
    static_assert(sizeof(NoteSound) == 4);
    static_assert(sizeof(MusicFrame) == 8);
    static_assert(sizeof(SetRecord) == 32);
    static_assert(sizeof(DiffInfo) == 64);
    static_assert(sizeof(SliderPath) == 72);
    static_assert(sizeof(ShapePrototype) == 272);
    static_assert(sizeof(DiffRecord) == 128);

    constexpr int PrimaryType(uint8_t typeMask)
    {
        if(typeMask & TYPE_CIRCLE_BIT) return NOTE_CIRCLE;
        if(typeMask & TYPE_SLIDER_BIT) return NOTE_SLIDER;
        if(typeMask & TYPE_SPINNER_BIT) return NOTE_SPINNER;

        return NOTE_CIRCLE;
    }

    constexpr int Additions(uint8_t sound)
    {
        return sound & ADDITIONS_MASK;
    }

    constexpr int NormalSet(uint8_t sound)
    {
        return (sound >> NORMAL_SET_SHIFT) & SAMPLE_SET_MASK;
    }

    constexpr int AdditionSet(uint8_t sound)
    {
        return (sound >> ADDITION_SET_SHIFT) & SAMPLE_SET_MASK;
    }
}
