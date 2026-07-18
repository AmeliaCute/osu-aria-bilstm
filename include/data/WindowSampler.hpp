#pragma once

#include <kernels/Batch.hpp>
#include <pack/PackReader.hpp>

#include <cstdint>
#include <random>
#include <vector>

namespace osubilstm::data
{
    enum class Split
    {
        All,
        Train,
        Validation
    };

    struct SamplerOptions
    {
        Split Part = Split::Train;
        int Window = config::WINDOW_SIZE;
        bool Shuffle = true;
        uint32_t Seed = 42;
        bool BalanceStyle = false;
        int MaxDiffs = 0;
        double Coverage = config::WINDOW_COVERAGE;
    };

    class WindowSampler
    {
        public:
        WindowSampler(const pack::PackReader& pack, const SamplerOptions& options);

        std::vector<kernels::WindowRef> NextEpoch();
        std::vector<kernels::WindowRef> Epoch(uint32_t epoch);

        const std::vector<uint32_t>& Diffs() const { return diffs; }

        double PositiveWeight() const { return positiveWeight; }

        private:
        const pack::PackReader& pack;
        SamplerOptions options;
        std::mt19937 random;
        std::vector<uint32_t> diffs;
        std::vector<double> styleWeights;
        double positiveWeight = 1.0;

        void selectDiffs();
        void computePositiveWeight();
        void computeStyleWeights();
        void addNoteWindows(uint32_t diff, std::vector<kernels::WindowRef>& windows) const;
        void addRandomWindows(uint32_t diff, double weight, std::vector<kernels::WindowRef>& windows);
    };
}
