#include <algorithm>
#include <climits>
#include <cmath>
#include <infer/Rhythm.hpp>
#include <iterator>
#include <random>

namespace osubilstm::infer
{
    namespace
    {
        constexpr double ACTIVE_PROBABILITY = 0.8;
        constexpr double ACTIVE_PERCENTILE = 0.99;
        constexpr double ACTIVE_RELATIVE = 0.8;
        constexpr double ACTIVE_RADIUS_BEATS = 2.0;
        constexpr double LOWEST_THRESHOLD = 0.02;
        constexpr double HIGHEST_THRESHOLD = 0.99;
        constexpr double THRESHOLD_STEP = 0.005;

        std::vector<int> pickPeaks(const std::vector<double>& probability, const std::vector<double>& minimumGap, double threshold)
        {
            const int count = static_cast<int>(probability.size());
            std::vector<int> peaks;
            int last = INT_MIN / 2;

            for(int t = 0; t < count; ++t)
            {
                const double p = probability[t];

                if(p < threshold || t - last < minimumGap[t]) continue;

                bool peak = true;

                for(int d = -config::PEAK_RADIUS; d <= config::PEAK_RADIUS && peak; ++d)
                {
                    const int u = t + d;

                    if(d == 0 || u < 0 || u >= count) continue;

                    peak = !(probability[u] > p || (probability[u] == p && u < t));
                }

                if(!peak) continue;

                peaks.push_back(t);
                last = t;
            }

            return peaks;
        }
    }

    RhythmResult PickNoteTimes(const FrameOutputs& outputs, const std::vector<TempoSection>& sections, const RhythmSettings& settings)
    {
        const int frames = outputs.Frames();
        std::vector<double> probability(static_cast<size_t>(frames));
        std::vector<double> minimumGap(static_cast<size_t>(frames));
        std::vector<double> beatFrames(static_cast<size_t>(frames));

        std::mt19937 random(settings.NoiseSeed);
        std::normal_distribution<double> noise(0.0, std::max(settings.LogitNoise, 1e-12));

        for(int t = 0; t < frames; ++t)
        {
            probability[t] = 1.0 / (1.0 + std::exp(-(outputs.Logit(t, config::OUT_NOTE) + (settings.LogitNoise > 0.0 ? noise(random) : 0.0))));
            beatFrames[t] = SectionAt(sections, t * config::FRAME_DT_MS).BeatMs() / config::FRAME_DT_MS;
            minimumGap[t] = std::max(1.0, settings.MinimumGapBeats * beatFrames[t] - 1.0);
        }

        std::vector<double> sorted = probability;
        const auto rank = sorted.begin() + static_cast<long>(ACTIVE_PERCENTILE * static_cast<double>(sorted.size() - 1));
        std::nth_element(sorted.begin(), rank, sorted.end());
        const double activeLevel = std::min(ACTIVE_PROBABILITY, ACTIVE_RELATIVE * *rank);
        const size_t regionCount = settings.Regions.size() + 1;
        std::vector<uint32_t> regionOf(static_cast<size_t>(frames), 0u);

        for(size_t r = 0; r < settings.Regions.size(); ++r) std::fill(regionOf.begin() + std::clamp(settings.Regions[r].FirstFrame, 0, frames), regionOf.begin() + std::clamp(settings.Regions[r].EndFrame, 0, frames), static_cast<uint32_t>(r + 1));

        std::vector<double> activeBeats(regionCount, 0.0);
        RhythmResult result;

        for(int t = 0; t < frames; ++t)
        {
            const int radius = static_cast<int>(std::lround(ACTIVE_RADIUS_BEATS * beatFrames[t]));
            const auto first = probability.begin() + std::max(0, t - radius);
            const auto last = probability.begin() + std::min(frames, t + radius + 1);
            activeBeats[regionOf[t]] += *std::max_element(first, last) >= activeLevel ? 1.0 / beatFrames[t] : 0.0;
        }

        std::vector<double> targets(regionCount, settings.Density * activeBeats[0]);

        for(size_t r = 1; r < regionCount; ++r)
        {
            const DensityRegion& region = settings.Regions[r - 1];
            targets[r] = region.TargetCount >= 0 ? region.TargetCount : region.Density * activeBeats[r];
        }

        for(double beats : activeBeats) result.ActiveBeats += beats;

        std::vector<double> bestError(regionCount, 1e18);
        std::vector<std::vector<int>> best(regionCount);
        std::vector<int> counts(regionCount);

        for(double threshold = LOWEST_THRESHOLD; threshold < HIGHEST_THRESHOLD; threshold += THRESHOLD_STEP)
        {
            const std::vector<int> peaks = pickPeaks(probability, minimumGap, threshold);
            std::ranges::fill(counts, 0);

            for(int frame : peaks) ++counts[regionOf[frame]];

            for(size_t r = 0; r < regionCount; ++r)
            {
                const double error = std::abs(counts[r] - targets[r]);

                if(error >= bestError[r]) continue;

                bestError[r] = error;
                best[r].clear();
                std::ranges::copy_if(peaks, std::back_inserter(best[r]), [&](int frame) { return regionOf[frame] == r; });

                if(r == 0) result.Threshold = threshold;
            }
        }

        std::vector<int> merged;

        for(const std::vector<int>& peaks : best) merged.insert(merged.end(), peaks.begin(), peaks.end());

        std::ranges::sort(merged);
        int previous = INT_MIN / 2;

        for(int frame : merged)
        {
            if(frame - previous < minimumGap[frame]) continue;

            previous = frame;
            const double snapped = SnapToGrid(frame * config::FRAME_DT_MS, sections, settings.MaxDivisor);

            if(!result.TimesMs.empty() && snapped - result.TimesMs.back() < 1.0) continue;

            result.TimesMs.push_back(snapped);
        }

        return result;
    }
}
