#include <data/WindowSampler.hpp>

#include <algorithm>
#include <cmath>
#include <map>

namespace osubilstm::data
{
    namespace
    {
        constexpr uint32_t SUBSET_SEED = 7;
        constexpr uint32_t EPOCH_SEED_STRIDE = 0x9E3779B9u;

        int third(float value, float low, float high)
        {
            return value < low ? 0 : (value < high ? 1 : 2);
        }

        int styleBin(const pack::DiffRecord& diff)
        {
            return third(diff.Style[config::STYLE_SLIDERS], 0.25f, 0.5f) * 9 + third(diff.Style[config::STYLE_TRIPLETS], 0.03f, 0.12f) * 3 + third(diff.Style[config::STYLE_STREAMS], 0.08f, 0.3f);
        }
    }

    WindowSampler::WindowSampler(const pack::PackReader& source, const SamplerOptions& samplerOptions) : pack(source), options(samplerOptions), random(samplerOptions.Seed)
    {
        selectDiffs();
        computePositiveWeight();
        computeStyleWeights();
    }

    void WindowSampler::selectDiffs()
    {
        for(uint32_t d = 0; d < pack.Diffs().size(); ++d)
        {
            const bool validation = (pack.Sets()[pack.Diffs()[d].Set].Flags & pack::SET_VALIDATION) != 0;

            if(options.Part == Split::Train && validation) continue;
            if(options.Part == Split::Validation && !validation) continue;

            diffs.push_back(d);
        }

        if(options.MaxDiffs <= 0 || diffs.size() <= static_cast<size_t>(options.MaxDiffs)) return;

        std::mt19937 subset(SUBSET_SEED);
        std::shuffle(diffs.begin(), diffs.end(), subset);
        diffs.resize(static_cast<size_t>(options.MaxDiffs));
        std::ranges::sort(diffs);
    }

    void WindowSampler::computePositiveWeight()
    {
        double positives = 0.0;
        double frames = 0.0;

        for(uint32_t d : diffs)
        {
            positives += pack.Diffs()[d].EventCount;
            frames += pack.Diffs()[d].FrameCount;
        }

        if(positives < 1.0) return;

        positiveWeight = std::clamp((frames - positives) / positives, 1.0, config::POS_WEIGHT_MAX);
    }

    void WindowSampler::computeStyleWeights()
    {
        styleWeights.assign(diffs.size(), 1.0);

        if(!options.BalanceStyle || diffs.empty()) return;

        std::map<int, double> framesPerBin;
        double total = 0.0;

        for(uint32_t d : diffs)
        {
            framesPerBin[styleBin(pack.Diffs()[d])] += pack.Diffs()[d].FrameCount;
            total += pack.Diffs()[d].FrameCount;
        }

        const double perBin = total / static_cast<double>(framesPerBin.size());
        double weighted = 0.0;

        for(size_t i = 0; i < diffs.size(); ++i)
        {
            const pack::DiffRecord& diff = pack.Diffs()[diffs[i]];
            styleWeights[i] = std::clamp(perBin / framesPerBin[styleBin(diff)], 0.25, 8.0);
            weighted += styleWeights[i] * diff.FrameCount;
        }

        for(double& weight : styleWeights) weight *= total / weighted;
    }

    void WindowSampler::addNoteWindows(uint32_t diff, std::vector<kernels::WindowRef>& windows) const
    {
        const pack::DiffRecord& record = pack.Diffs()[diff];
        const int frames = static_cast<int>(record.FrameCount);
        const int window = options.Window;
        int last = -2 * window;

        for(const pack::NoteEvent& event : pack.Events().subspan(record.FirstEvent, record.EventCount))
        {
            const int start = std::clamp(static_cast<int>(event.Frame) - window / 2, 0, std::max(0, frames - window));

            if(start - last < 2 * window) continue;

            windows.push_back({diff, static_cast<uint32_t>(start)});
            last = start;
        }
    }

    void WindowSampler::addRandomWindows(uint32_t diff, double weight, std::vector<kernels::WindowRef>& windows)
    {
        const int frames = static_cast<int>(pack.Diffs()[diff].FrameCount);
        const int count = std::max(1, static_cast<int>(std::lround(weight * options.Coverage * frames / std::max(1, options.Window))));
        std::uniform_int_distribution<int> start(0, std::max(0, frames - options.Window));

        for(int k = 0; k < count; ++k) windows.push_back({diff, static_cast<uint32_t>(start(random))});
    }

    std::vector<kernels::WindowRef> WindowSampler::Epoch(uint32_t epoch)
    {
        random.seed(options.Seed + EPOCH_SEED_STRIDE * (epoch + 1));
        return NextEpoch();
    }

    std::vector<kernels::WindowRef> WindowSampler::NextEpoch()
    {
        if(!options.Shuffle) random.seed(options.Seed);

        std::vector<kernels::WindowRef> windows;

        for(size_t i = 0; i < diffs.size(); ++i)
        {
            addNoteWindows(diffs[i], windows);
            addRandomWindows(diffs[i], styleWeights[i], windows);
        }

        if(options.Shuffle) std::shuffle(windows.begin(), windows.end(), random);

        return windows;
    }
}
