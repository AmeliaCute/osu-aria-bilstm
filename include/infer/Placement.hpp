#pragma once

#include <core/PackFormat.hpp>
#include <osu/Beatmap.hpp>

#include <infer/Tempo.hpp>
#include <random>
#include <span>
#include <vector>

namespace osubilstm::infer
{
    struct PlacementSettings
    {
        double Temperature = 0.9;
        double SliderMultiplier = 1.4;
        int MaxDivisor = 8;
        bool Extended = false;
        std::span<const pack::ShapePrototype> Prototypes;
    };

    struct PlacementContext
    {
        bool HasPrevious = false;
        double ExitX = config::OSU_X_MAX / 2.0;
        double ExitY = config::OSU_Y_MAX / 2.0;
        double ReferenceAngle = 0.0;
    };

    struct NoteSlot
    {
        double TimeMs = 0.0;
        double NextTimeMs = 0.0;
        double TemperatureScale = 1.0;
    };

    struct PlacedNote
    {
        osu::HitObject Object;
        double ExitX = 0.0;
        double ExitY = 0.0;
        double LogProbability = 0.0;
        double Velocity = 1.0;
    };

    PlacedNote PlaceNote(const float* row, const PlacementContext& context, const NoteSlot& slot, const std::vector<TempoSection>& sections, const PlacementSettings& settings, std::mt19937& random);
    PlacementContext Advance(const PlacementContext& context, const PlacedNote& note);
    double ScoreNote(const float* row, const PlacementContext& context, const PlacedNote& note);
}
