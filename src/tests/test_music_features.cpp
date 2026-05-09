#include <core/Config.hpp>
#include <pack/MusicFeatures.hpp>
#include <tests/TestSupport.hpp>

#include <cmath>
#include <format>
#include <iostream>
#include <random>

namespace
{
    using namespace osubilstm;
    constexpr int BLOCK = pack::MUSIC_BLOCK_FRAMES;
    constexpr int SECTION_BLOCKS = 16;
    constexpr int FRAMES = 3 * SECTION_BLOCKS * BLOCK;
    constexpr int PULSE = 21;

    struct Song
    {
        std::vector<kernels::SpectralFrame> Spectral;
        std::vector<float> Mfcc;
    };

    Song makeSong()
    {
        std::mt19937 random(4);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<std::vector<float>> themes(2, std::vector<float>(config::N_MFCC));

        for(auto& theme : themes)
        {
            for(float& value : theme) value = 3.0f * normal(random);
        }

        Song song;
        song.Spectral.resize(FRAMES);
        song.Mfcc.resize(static_cast<size_t>(FRAMES) * config::N_MFCC);

        for(int t = 0; t < FRAMES; ++t)
        {
            const int section = t / (SECTION_BLOCKS * BLOCK);
            const bool loud = section == 1;
            const bool pulse = t % PULSE == 0;
            song.Spectral[t] = {loud ? 2.0f : -2.0f, pulse ? 1.0f : 0.01f, pulse ? 1.0f : 0.0f, 0.0f, 0.1f};
            const std::vector<float>& theme = themes[section == 1 ? 1 : 0];

            for(int k = 0; k < config::N_MFCC; ++k) song.Mfcc[static_cast<size_t>(t) * config::N_MFCC + k] = theme[k] + 0.1f * normal(random);
        }

        return song;
    }
}

int main()
{
    tests::Checker checker;
    const Song song = makeSong();
    pack::MfccStatistics statistics;
    statistics.StdDev.fill(1.0);
    const std::vector<pack::MusicFrame> music = pack::ComputeMusicFrames(song.Spectral, song.Mfcc, statistics);
    const int boundary = SECTION_BLOCKS * BLOCK;
    const int middle = boundary + boundary / 2;
    const int repeatFrame = 2 * boundary + boundary / 2;
    int noveltyPeak = 0;

    for(int t = 0; t < FRAMES; ++t)
    {
        if(music[t].Novelty > music[noveltyPeak].Novelty) noveltyPeak = t;
    }

    std::cout << std::format("onset at pulse {} between pulses {}, energy quiet {} loud {}, novelty peak at frame {} (boundaries {} and {}), repeat lag at frame {}: {} blocks (confidence {})\n", music[PULSE].Onset, music[PULSE + 5].Onset, music[boundary / 2].RelativeEnergy, music[middle].RelativeEnergy, noveltyPeak, boundary, 2 * boundary, repeatFrame, music[repeatFrame].RepeatLag, music[repeatFrame].RepeatConfidence);
    checker.Expect(music.size() == FRAMES, "one music frame per audio frame");
    checker.Expect(music[PULSE].Onset >= 250 && music[PULSE + 5].Onset < 10 && music[PULSE].LowOnset >= 250, "onsets peak on the pulses only");
    checker.Expect(music[middle].RelativeEnergy > 30 && music[boundary / 2].RelativeEnergy < -15, "the loud section reads loud relative to the song, the quiet ones quiet");
    checker.Expect(std::abs(noveltyPeak - boundary) < 2 * BLOCK || std::abs(noveltyPeak - 2 * boundary) < 2 * BLOCK, "novelty peaks at a section boundary");
    const int source = repeatFrame / BLOCK - music[repeatFrame].RepeatLag;
    checker.Expect(source >= 0 && source < SECTION_BLOCKS && music[repeatFrame].RepeatConfidence > 200, "the returning theme points back into its first occurrence");
    return checker.Finish("music features");
}
