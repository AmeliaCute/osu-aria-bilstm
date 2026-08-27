#include <algorithm>
#include <cmath>
#include <infer/Tempo.hpp>

namespace osubilstm::infer
{
    namespace
    {
        constexpr int TEMPO_NEIGHBOURS = 2;
        constexpr int SMOOTH_RADIUS_FRAMES = 172;
        constexpr int BLOCK_FRAMES = 86;
        constexpr int CHANGE_BLOCKS = 8;
        constexpr int MINIMUM_SECTION_BLOCKS = 10;
        constexpr double CHANGE_RATIO = 1.025;
        constexpr double SEARCH_SPAN = 0.03;
        constexpr double COARSE_STEP = 0.001;
        constexpr double FINE_SPAN = 0.003;
        constexpr double FINE_STEP = 0.0001;
        constexpr double COARSE_PHASE_MS = 2.0;
        constexpr double FINE_PHASE_MS = 0.5;
        constexpr double ROUNDING_TOLERANCE = 0.98;
        constexpr double TRIPLE_METER_MARGIN = 1.15;
        constexpr double OCTAVE_MARGIN = 1.15;
        constexpr double TEMPO_RATIOS[] = {0.5, 2.0 / 3.0, 0.75, 4.0 / 3.0, 1.5, 2.0};
        constexpr double MERGE_RATIO = 1.003;
        constexpr double WEAK_FIT_RATIO = 0.5;
        constexpr double KIAI_THRESHOLD = 0.5;
        constexpr int KIAI_SMOOTH_FRAMES = 86;
        constexpr int MINIMUM_KIAI_BARS = 4;
        constexpr int SIMPLE_DIVISORS[] = {1, 2, 4};
        constexpr int COMPLEX_DIVISORS[] = {3, 6, 8};
        constexpr double SNAP_TOLERANCE_MS = 1.5 * config::FRAME_DT_MS;

        double sigmoid(double value)
        {
            return 1.0 / (1.0 + std::exp(-value));
        }

        double classBpm(double tempoClass)
        {
            return config::TEMPO_MIN_BPM * std::pow(config::TEMPO_MAX_BPM / config::TEMPO_MIN_BPM, tempoClass / (config::N_TEMPO_CLASSES - 1));
        }

        double localLogBpm(const float* row)
        {
            const float* logits = row + config::OUT_TEMPO;
            const int best = static_cast<int>(std::max_element(logits, logits + config::N_TEMPO_CLASSES) - logits);
            double weight = 0.0;
            double sum = 0.0;

            for(int c = std::max(0, best - TEMPO_NEIGHBOURS); c <= std::min(config::N_TEMPO_CLASSES - 1, best + TEMPO_NEIGHBOURS); ++c)
            {
                const double probability = std::exp(logits[c] - logits[best]);
                weight += probability;
                sum += probability * c;
            }

            return std::log(classBpm(sum / weight));
        }

        std::vector<double> movingMedian(const std::vector<double>& values, int radius)
        {
            std::vector<double> result(values.size());
            std::vector<double> scratch;
            const int count = static_cast<int>(values.size());

            for(int t = 0; t < count; ++t)
            {
                scratch.assign(values.begin() + std::max(0, t - radius), values.begin() + std::min(count, t + radius + 1));
                std::nth_element(scratch.begin(), scratch.begin() + static_cast<long>(scratch.size() / 2), scratch.end());
                result[t] = scratch[scratch.size() / 2];
            }

            return result;
        }

        double medianOf(std::vector<double> values)
        {
            std::nth_element(values.begin(), values.begin() + static_cast<long>(values.size() / 2), values.end());
            return values[values.size() / 2];
        }

        struct Segment
        {
            int FirstBlock;
            int LastBlock;
            double LogBpm;
        };

        std::vector<Segment> segmentBlocks(const std::vector<double>& blocks)
        {
            const double tolerance = std::log(CHANGE_RATIO);
            const int count = static_cast<int>(blocks.size());
            std::vector<Segment> segments{{0, count, medianOf({blocks.begin(), blocks.begin() + std::min(count, CHANGE_BLOCKS)})}};

            for(int b = 0; b + CHANGE_BLOCKS <= count; ++b)
            {
                Segment& current = segments.back();
                bool changed = true;

                for(int k = b; k < b + CHANGE_BLOCKS && changed; ++k) changed = std::abs(blocks[k] - current.LogBpm) > tolerance;

                if(!changed) continue;

                current.LastBlock = b;
                segments.push_back({b, count, medianOf({blocks.begin() + b, blocks.begin() + b + CHANGE_BLOCKS})});
                b += CHANGE_BLOCKS - 1;
            }

            std::vector<Segment> merged;

            for(const Segment& segment : segments)
            {
                if(!merged.empty() && segment.LastBlock - segment.FirstBlock < MINIMUM_SECTION_BLOCKS) merged.back().LastBlock = segment.LastBlock;
                else merged.push_back(segment);
            }

            for(Segment& segment : merged) segment.LogBpm = medianOf({blocks.begin() + segment.FirstBlock, blocks.begin() + segment.LastBlock});

            return merged;
        }

        class BeatCurve
        {
            public:
            BeatCurve(const FrameOutputs& outputs, int row) : values(static_cast<size_t>(outputs.Frames()))
            {
                for(int t = 0; t < outputs.Frames(); ++t) values[t] = static_cast<float>(sigmoid(outputs.Logit(t, row)));
            }

            double At(double timeMs) const
            {
                const double position = timeMs / config::FRAME_DT_MS;
                const int left = static_cast<int>(std::floor(position));

                if(left < 0 || left + 1 >= static_cast<int>(values.size())) return 0.0;

                const double blend = position - left;
                return values[left] * (1.0 - blend) + values[left + 1] * blend;
            }

            double Score(double bpm, double phaseMs, double startMs, double endMs, int stride, int residue) const
            {
                const double beatMs = 60000.0 / bpm;
                double sum = 0.0;
                int count = 0;
                const long first = static_cast<long>(std::ceil((startMs - phaseMs) / beatMs));

                for(long k = first; phaseMs + k * beatMs < endMs; ++k)
                {
                    if(((k % stride) + stride) % stride != residue) continue;

                    sum += At(phaseMs + k * beatMs);
                    ++count;
                }

                return count > 0 ? sum / count : 0.0;
            }

            private:
            std::vector<float> values;
        };

        struct GridFit
        {
            double Bpm;
            double PhaseMs;
            double Score;
        };

        GridFit fitGrid(const BeatCurve& beats, double startMs, double endMs, double lowBpm, double highBpm, double bpmStep, double phaseStep)
        {
            GridFit best{lowBpm, 0.0, -1.0};

            for(double bpm = lowBpm; bpm <= highBpm; bpm *= 1.0 + bpmStep)
            {
                for(double phase = 0.0; phase < 60000.0 / bpm; phase += phaseStep)
                {
                    const double score = beats.Score(bpm, phase, startMs, endMs, 1, 0);

                    if(score > best.Score) best = {bpm, phase, score};
                }
            }

            return best;
        }

        GridFit polish(const BeatCurve& beats, double startMs, double endMs, double bpm);

        GridFit refineSection(const BeatCurve& beats, double startMs, double endMs, double estimate)
        {
            GridFit best = fitGrid(beats, startMs, endMs, estimate * (1.0 - SEARCH_SPAN), estimate * (1.0 + SEARCH_SPAN), COARSE_STEP, COARSE_PHASE_MS);

            for(double ratio : TEMPO_RATIOS)
            {
                const double center = estimate * ratio;

                if(center < config::TEMPO_MIN_BPM || center > config::TEMPO_MAX_BPM) continue;

                const GridFit coarse = fitGrid(beats, startMs, endMs, center * (1.0 - SEARCH_SPAN), center * (1.0 + SEARCH_SPAN), COARSE_STEP, COARSE_PHASE_MS);

                if(coarse.Score > best.Score * OCTAVE_MARGIN) best = coarse;
            }

            return polish(beats, startMs, endMs, best.Bpm);
        }

        GridFit polish(const BeatCurve& beats, double startMs, double endMs, double bpm)
        {
            const GridFit best = fitGrid(beats, startMs, endMs, bpm * (1.0 - FINE_SPAN), bpm * (1.0 + FINE_SPAN), FINE_STEP, FINE_PHASE_MS);

            for(double rounded : {std::round(best.Bpm), std::round(best.Bpm * 2.0) / 2.0})
            {
                const GridFit candidate = fitGrid(beats, startMs, endMs, rounded, rounded, 1.0, FINE_PHASE_MS);

                if(candidate.Score >= ROUNDING_TOLERANCE * best.Score) return candidate;
            }

            return best;
        }

        void placeDownbeat(const BeatCurve& downbeats, TempoSection& section, double endMs)
        {
            double bestScore = -1.0;
            int bestResidue = 0;

            for(int meter : {4, 3})
            {
                for(int residue = 0; residue < meter; ++residue)
                {
                    const double score = downbeats.Score(section.Bpm, section.OffsetMs, section.StartMs, endMs, meter, residue) / (meter == 3 ? TRIPLE_METER_MARGIN : 1.0);

                    if(score <= bestScore) continue;

                    bestScore = score;
                    bestResidue = residue;
                    section.Meter = meter;
                }
            }

            const double beatMs = section.BeatMs();
            section.OffsetMs += bestResidue * beatMs;
            const double barMs = beatMs * section.Meter;

            while(section.OffsetMs - barMs >= section.StartMs) section.OffsetMs -= barMs;
            while(section.OffsetMs < section.StartMs) section.OffsetMs += barMs;
        }
    }

    namespace
    {
        bool sameTempo(const TempoSection& a, const TempoSection& b)
        {
            return std::max(a.Bpm, b.Bpm) / std::min(a.Bpm, b.Bpm) < MERGE_RATIO;
        }

        double strongestFit(const std::vector<TempoSection>& sections)
        {
            double best = 0.0;

            for(const TempoSection& section : sections) best = std::max(best, section.BeatScore);

            return best;
        }

        std::vector<TempoSection> mergeSections(const std::vector<TempoSection>& sections, const BeatCurve& beats, const BeatCurve& downbeats, double durationMs)
        {
            const double weak = WEAK_FIT_RATIO * strongestFit(sections);
            std::vector<TempoSection> kept;
            std::vector<double> ends;

            for(size_t s = 0; s < sections.size(); ++s)
            {
                const double endMs = s + 1 < sections.size() ? sections[s + 1].StartMs : durationMs;
                const bool absorb = !kept.empty() && (sameTempo(kept.back(), sections[s]) || sections[s].BeatScore < weak);

                if(absorb) ends.back() = endMs;

                if(absorb) continue;

                kept.push_back(sections[s]);
                ends.push_back(endMs);
            }

            for(size_t s = 0; s < kept.size(); ++s)
            {
                const GridFit fit = polish(beats, kept[s].StartMs, ends[s], kept[s].Bpm);
                kept[s].Bpm = fit.Bpm;
                kept[s].OffsetMs = fit.PhaseMs;
                kept[s].BeatScore = fit.Score;
                placeDownbeat(downbeats, kept[s], ends[s]);
            }

            return kept;
        }
    }

    std::vector<TempoSection> DetectTempo(const FrameOutputs& outputs)
    {
        const int frames = outputs.Frames();
        std::vector<double> local(static_cast<size_t>(frames));

        for(int t = 0; t < frames; ++t) local[t] = localLogBpm(outputs.Row(t));

        const std::vector<double> smooth = movingMedian(local, SMOOTH_RADIUS_FRAMES);
        std::vector<double> blocks;

        for(int b = 0; b * BLOCK_FRAMES < frames; ++b) blocks.push_back(medianOf({smooth.begin() + b * BLOCK_FRAMES, smooth.begin() + std::min(frames, (b + 1) * BLOCK_FRAMES)}));

        const BeatCurve beats(outputs, config::OUT_BEAT);
        const BeatCurve downbeats(outputs, config::OUT_DOWNBEAT);
        std::vector<TempoSection> sections;

        for(const Segment& segment : segmentBlocks(blocks))
        {
            const double startMs = segment.FirstBlock * BLOCK_FRAMES * config::FRAME_DT_MS;
            const double endMs = std::min(frames, segment.LastBlock * BLOCK_FRAMES) * config::FRAME_DT_MS;
            const GridFit fit = refineSection(beats, startMs, endMs, std::exp(segment.LogBpm));
            TempoSection section{sections.empty() ? 0.0 : startMs, fit.Bpm, fit.PhaseMs, 4, std::exp(segment.LogBpm), fit.Score};
            placeDownbeat(downbeats, section, endMs);
            sections.push_back(section);
        }

        return mergeSections(sections, beats, downbeats, frames * config::FRAME_DT_MS);
    }

    std::vector<TempoSection> FitTempo(const FrameOutputs& outputs, double bpm)
    {
        const double endMs = outputs.Frames() * config::FRAME_DT_MS;
        const BeatCurve beats(outputs, config::OUT_BEAT);
        const BeatCurve downbeats(outputs, config::OUT_DOWNBEAT);
        const GridFit fit = fitGrid(beats, 0.0, endMs, bpm, bpm, 1.0, FINE_PHASE_MS);
        TempoSection section{0.0, bpm, fit.PhaseMs, 4};
        placeDownbeat(downbeats, section, endMs);
        return {section};
    }

    std::vector<KiaiRange> DetectKiai(const FrameOutputs& outputs, const std::vector<TempoSection>& sections)
    {
        std::vector<double> probability(static_cast<size_t>(outputs.Frames()));

        for(int t = 0; t < outputs.Frames(); ++t) probability[t] = sigmoid(outputs.Logit(t, config::OUT_KIAI));

        const std::vector<double> smooth = movingMedian(probability, KIAI_SMOOTH_FRAMES);
        const std::vector<double> bars = BarLines(sections, outputs.Frames() * config::FRAME_DT_MS);
        std::vector<KiaiRange> ranges;
        auto nearestBar = [&](double timeMs) {
            return *std::min_element(bars.begin(), bars.end(), [timeMs](double a, double b) { return std::abs(a - timeMs) < std::abs(b - timeMs); });
        };

        for(int t = 0; t < outputs.Frames();)
        {
            if(smooth[t] < KIAI_THRESHOLD)
            {
                ++t;
                continue;
            }

            int end = t;

            while(end < outputs.Frames() && smooth[end] >= KIAI_THRESHOLD) ++end;

            const KiaiRange range{nearestBar(t * config::FRAME_DT_MS), nearestBar(end * config::FRAME_DT_MS)};
            const double barMs = SectionAt(sections, range.StartMs).BeatMs() * SectionAt(sections, range.StartMs).Meter;

            if(range.EndMs - range.StartMs >= MINIMUM_KIAI_BARS * barMs - 1.0) ranges.push_back(range);

            t = end;
        }

        return ranges;
    }

    const TempoSection& SectionAt(const std::vector<TempoSection>& sections, double timeMs)
    {
        size_t index = 0;

        while(index + 1 < sections.size() && sections[index + 1].StartMs <= timeMs) ++index;

        return sections[index];
    }

    double SnapToGrid(double timeMs, const std::vector<TempoSection>& sections, int maxDivisor)
    {
        const TempoSection& section = SectionAt(sections, timeMs);
        const double beatMs = section.BeatMs();
        double best = timeMs;
        double bestError = 1e18;
        double complexLine = timeMs;
        double complexError = 1e18;
        auto line = [&](int divisor) {
            return section.OffsetMs + std::round((timeMs - section.OffsetMs) / (beatMs / divisor)) * (beatMs / divisor);
        };
        auto within = [&](int divisor, double error) {
            return error <= std::min(SNAP_TOLERANCE_MS, 0.3 * beatMs / divisor);
        };

        for(int divisor : SIMPLE_DIVISORS)
        {
            const double candidate = line(divisor);
            const double error = std::abs(candidate - timeMs);

            if(within(divisor, error)) return candidate;
            if(error < bestError) best = candidate;

            bestError = std::min(bestError, error);
        }

        for(int divisor : COMPLEX_DIVISORS)
        {
            if(divisor > maxDivisor) continue;

            const double candidate = line(divisor);
            const double error = std::abs(candidate - timeMs);

            if(within(divisor, error) && error < complexError) complexLine = candidate;
            if(within(divisor, error)) complexError = std::min(complexError, error);
            if(error < bestError) best = candidate;

            bestError = std::min(bestError, error);
        }

        return complexError < 1e17 ? complexLine : best;
    }

    std::vector<double> BarLines(const std::vector<TempoSection>& sections, double durationMs)
    {
        std::vector<double> bars;

        for(size_t s = 0; s < sections.size(); ++s)
        {
            const double barMs = sections[s].BeatMs() * sections[s].Meter;
            const double endMs = s + 1 < sections.size() ? sections[s + 1].StartMs : durationMs;
            double first = sections[s].OffsetMs;

            while(s == 0 && first - barMs >= 0.0) first -= barMs;

            for(double bar = first; bar < endMs; bar += barMs) bars.push_back(bar);
        }

        if(bars.empty()) bars.push_back(0.0);

        return bars;
    }
}
