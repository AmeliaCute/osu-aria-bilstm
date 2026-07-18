#pragma once

#include <kernels/Metrics.hpp>
#include <train/Checkpoint.hpp>

#include <array>
#include <span>
#include <string>

namespace osubilstm::train
{
    struct ValidationResult
    {
        double Loss = 0.0;
        double OnsetF1 = 0.0;
        float OnsetThreshold = 0.0f;
        double BeatF1 = 0.0;
        double TempoAccuracy = 0.0;
        double KiaiAccuracy = 0.0;
        std::array<double, kernels::LOSS_TERMS> Terms{};
    };

    double MeanTerm(const kernels::MetricTotals& totals, int term);
    ValidationResult Summarize(std::span<const kernels::MetricTotals> passes);
    double StageScore(Stage stage, const ValidationResult& result);
    std::string FormatTerms(Stage stage, std::span<const double, kernels::LOSS_TERMS> terms);
    std::string FormatValidation(Stage stage, const ValidationResult& result);
    std::string FormatDuration(double seconds);
}
