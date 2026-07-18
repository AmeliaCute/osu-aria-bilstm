#pragma once

#include <core/Config.hpp>
#include <core/Hash.hpp>
#include <osu/Beatmap.hpp>
#include <pack/NoteEncoder.hpp>
#include <pack/PackWriter.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>
#include <filesystem>
#include <format>
#include <string>

namespace osubilstm::tests
{
    inline constexpr int SYNTHETIC_FRAMES = 4000;
    inline constexpr double SYNTHETIC_BEAT_MS = 500.0;
    inline constexpr double SYNTHETIC_KIAI_MS = 10000.0;
    inline constexpr float SYNTHETIC_STARS = 4.2f;
    inline constexpr uint8_t SYNTHETIC_REPEAT_CONFIDENCE = 60;

    inline bool NearBeat(double timeMs, double periodMs)
    {
        const double phase = std::fmod(timeMs / periodMs, 1.0);
        return std::min(phase, 1.0 - phase) * periodMs < config::FRAME_DT_MS / 2.0;
    }

    inline std::string SyntheticMap()
    {
        std::string text = "osu file format v14\n\n[General]\nAudioFilename: audio.mp3\nMode: 0\n\n[Difficulty]\nSliderMultiplier:1.4\n\n[TimingPoints]\n0,500,4,1,0,70,1,0\n10000,-100,4,2,0,70,0,1\n\n[HitObjects]\n";

        for(int beat = 0; beat * SYNTHETIC_BEAT_MS < SYNTHETIC_FRAMES * config::FRAME_DT_MS; ++beat) text += std::format("256,192,{},1,{},0:0:0:{}:\n", static_cast<int>(beat * SYNTHETIC_BEAT_MS), beat % 2 == 0 ? 8 : 0, beat % 3 == 0 ? 80 : 0);

        return text;
    }

    inline pack::MusicFrame SyntheticMusic(int frame)
    {
        const double timeMs = frame * config::FRAME_DT_MS;
        const bool beat = NearBeat(timeMs, SYNTHETIC_BEAT_MS);
        const bool kiai = timeMs >= SYNTHETIC_KIAI_MS;
        const uint8_t onset = beat ? 255 : 0;
        return {static_cast<int8_t>(kiai ? 60 : -30), onset, onset, 20, 30, 40, 50, SYNTHETIC_REPEAT_CONFIDENCE};
    }

    inline pack::EncodedSet SyntheticSet(const std::string& name)
    {
        pack::EncodedSet set;
        set.Name = name;
        set.FrameCount = SYNTHETIC_FRAMES;
        set.Mfcc.assign(static_cast<size_t>(SYNTHETIC_FRAMES) * config::N_MFCC, 0);
        set.Music.resize(SYNTHETIC_FRAMES);

        for(int t = 0; t < SYNTHETIC_FRAMES; ++t) set.Music[t] = SyntheticMusic(t);

        pack::EncodedDiff diff = pack::EncodeDiff(osu::ParseBeatmap(SyntheticMap()), SYNTHETIC_FRAMES);
        diff.Record.StarRating = SYNTHETIC_STARS;
        set.Diffs.push_back(std::move(diff));
        return set;
    }

    inline std::filesystem::path WriteSyntheticPack(const std::string& name, int trainSets = 1, int validationSets = 0)
    {
        const std::filesystem::path directory = std::filesystem::path(ScratchDirectory()) / name;
        pack::PackWriter writer(directory, pack::MfccStatistics{});
        int train = 0;
        int validation = 0;

        for(int id = 1; train < trainSets || validation < validationSets; ++id)
        {
            const std::string setName = std::to_string(id);
            const bool isValidation = IsValidationSet(setName.data(), setName.size());

            if(isValidation ? validation >= validationSets : train >= trainSets) continue;

            writer.Append(SyntheticSet(setName));
            ++(isValidation ? validation : train);
        }

        writer.Finish({}, 0);
        return directory;
    }
}
