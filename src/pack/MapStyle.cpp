#include <core/PackFormat.hpp>
#include <pack/MapStyle.hpp>

#include <algorithm>
#include <cmath>

namespace osubilstm::pack
{
    namespace
    {
        constexpr int STREAM_MIN_NOTES = 5;

        struct StyleCounters
        {
            int Sliders = 0;
            int ShortGaps = 0;
            int Triplets = 0;
            int Run = 1;
            long StreamNotes = 0;
            std::vector<double> HalfBeatMoves;
            std::vector<double> ShortMoves;

            void CloseRun()
            {
                if(Run >= STREAM_MIN_NOTES) StreamNotes += Run;

                Run = 1;
            }
        };

        void countGap(double gapBeats, StyleCounters& counters)
        {
            if(gapBeats > 0.0 && gapBeats <= 1.0)
            {
                const double twelfths = gapBeats * 12.0;
                const long nearest = std::lround(twelfths);
                ++counters.ShortGaps;
                counters.Triplets += (nearest % 3 != 0 && std::abs(twelfths - nearest) < 0.4) ? 1 : 0;
            }

            if(gapBeats > 0.0 && gapBeats <= 0.3) ++counters.Run;
            else counters.CloseRun();
        }

        void countMove(const kernels::HostNote& previous, const kernels::HostNote& current, double gapBeats, StyleCounters& counters)
        {
            if(current.Type == NOTE_SPINNER || previous.Type == NOTE_SPINNER) return;

            const double distance = std::hypot(current.HeadX - previous.ExitX, current.HeadY - previous.ExitY);

            if(gapBeats >= 0.4 && gapBeats <= 0.6) counters.HalfBeatMoves.push_back(distance);
            if(gapBeats > 0.0 && gapBeats <= 1.0) counters.ShortMoves.push_back(distance);
        }

        double medianSpacing(StyleCounters& counters)
        {
            std::vector<double>& moves = counters.HalfBeatMoves.empty() ? counters.ShortMoves : counters.HalfBeatMoves;

            if(moves.empty()) return 0.0;

            std::nth_element(moves.begin(), moves.begin() + static_cast<long>(moves.size() / 2), moves.end());
            return moves[moves.size() / 2];
        }
    }

    MapStyle ComputeStyle(const std::vector<kernels::HostNote>& notes, double beatMs)
    {
        MapStyle style{};
        const int count = static_cast<int>(notes.size());

        if(count < 2 || beatMs <= 0.0) return style;

        StyleCounters counters;

        for(const kernels::HostNote& note : notes) counters.Sliders += note.Type == NOTE_SLIDER ? 1 : 0;

        for(int i = 1; i < count; ++i)
        {
            const double gapBeats = (notes[i].Frame - notes[i - 1].Frame) * config::FRAME_DT_MS / beatMs;
            countGap(gapBeats, counters);
            countMove(notes[i - 1], notes[i], gapBeats, counters);
        }

        counters.CloseRun();
        style[config::STYLE_SLIDERS] = static_cast<float>(counters.Sliders) / count;
        style[config::STYLE_TRIPLETS] = counters.ShortGaps ? static_cast<float>(counters.Triplets) / counters.ShortGaps : 0.0f;
        style[config::STYLE_STREAMS] = static_cast<float>(counters.StreamNotes) / count;
        style[config::STYLE_SPACING] = static_cast<float>(std::clamp(medianSpacing(counters) / config::STYLE_SPACING_PX, 0.0, 1.0));
        return style;
    }
}
