#include <algorithm>
#include <climits>
#include <cmath>
#include <infer/Rhythm.hpp>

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

        for(int t = 0; t < frames; ++t)
        {
            probability[t] = 1.0 / (1.0 + std::exp(-outputs.Logit(t, config::OUT_NOTE)));
            beatFrames[t] = SectionAt(sections, t * config::FRAME_DT_MS).BeatMs() / config::FRAME_DT_MS;
            minimumGap[t] = std::max(1.0, settings.MinimumGapBeats * beatFrames[t] - 1.0);
        }

        std::vector<double> sorted = probability;
        const auto rank = sorted.begin() + static_cast<long>(ACTIVE_PERCENTILE * static_cast<double>(sorted.size() - 1));
        std::nth_element(sorted.begin(), rank, sorted.end());
        const double activeLevel = std::min(ACTIVE_PROBABILITY, ACTIVE_RELATIVE * *rank);
        RhythmResult result;

        for(int t = 0; t < frames; ++t)
        {
            const int radius = static_cast<int>(std::lround(ACTIVE_RADIUS_BEATS * beatFrames[t]));
            const auto first = probability.begin() + std::max(0, t - radius);
            const auto last = probability.begin() + std::min(frames, t + radius + 1);
            result.ActiveBeats += *std::max_element(first, last) >= activeLevel ? 1.0 / beatFrames[t] : 0.0;
        }

        const double target = settings.Density * result.ActiveBeats;
        double bestError = 1e18;
        std::vector<int> best;

        for(double threshold = LOWEST_THRESHOLD; threshold < HIGHEST_THRESHOLD; threshold += THRESHOLD_STEP)
        {
            std::vector<int> peaks = pickPeaks(probability, minimumGap, threshold);
            const double error = std::abs(static_cast<double>(peaks.size()) - target);

            if(error >= bestError) continue;

            bestError = error;
            best = std::move(peaks);
            result.Threshold = threshold;
        }

        for(int frame : best)
        {
            const double snapped = SnapToGrid(frame * config::FRAME_DT_MS, sections, settings.MaxDivisor);

            if(!result.TimesMs.empty() && snapped - result.TimesMs.back() < 1.0) continue;

            result.TimesMs.push_back(snapped);
        }

        return result;
    }
}
