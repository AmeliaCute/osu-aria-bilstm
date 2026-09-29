#include <train/Report.hpp>

#include <format>

namespace osubilstm::train
{
    namespace
    {
        struct TermName
        {
            int Term;
            const char* Name;
        };

        constexpr TermName RHYTHM_TERMS[] = {{kernels::LOSS_TOTAL, "loss"}};
        constexpr TermName FULL_TERMS[] = {{kernels::LOSS_TOTAL, "loss"}, {kernels::LOSS_BCE, "onset"}, {kernels::LOSS_TYPE, "type"}, {kernels::LOSS_DIST, "dist"}, {kernels::LOSS_ANGLE, "angle"}, {kernels::LOSS_SHAPE_CLASS, "shape"}, {kernels::LOSS_ADDITIONS, "hs"}, {kernels::LOSS_BEAT, "beat"}, {kernels::LOSS_TEMPO, "tempo"}, {kernels::LOSS_KIAI, "kiai"}, {kernels::LOSS_DENSITY, "density"}, {kernels::LOSS_VOLUME, "volume"}, {kernels::LOSS_KNOBS, "knobs"}};

        double ratio(double numerator, double denominator)
        {
            return denominator > 0.0 ? numerator / denominator : 0.0;
        }

        double f1(double matchedPredictions, double predicted, double matchedTargets, double targets)
        {
            const double precision = ratio(matchedPredictions, predicted);
            const double recall = ratio(matchedTargets, targets);
            return precision + recall > 0.0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
        }
    }

    double MeanTerm(const kernels::MetricTotals& totals, int term)
    {
        return ratio(totals.LossSums[term], totals.LossWindows[term]);
    }

    ValidationResult Summarize(std::span<const kernels::MetricTotals> passes)
    {
        ValidationResult result;
        kernels::MetricTotals merged{};

        for(const kernels::MetricTotals& pass : passes)
        {
            result.Loss += MeanTerm(pass, kernels::LOSS_TOTAL);

            for(int k = 0; k < kernels::LOSS_TERMS; ++k)
            {
                merged.LossSums[k] += pass.LossSums[k];
                merged.LossWindows[k] += k == kernels::LOSS_TOTAL ? 0u : pass.LossWindows[k];
            }

            for(int k = 0; k < config::N_ONSET_THRESHOLDS; ++k)
            {
                merged.OnsetPredicted[k] += pass.OnsetPredicted[k];
                merged.OnsetMatchedPredictions[k] += pass.OnsetMatchedPredictions[k];
                merged.OnsetMatchedNotes[k] += pass.OnsetMatchedNotes[k];
            }

            merged.OnsetNotes += pass.OnsetNotes;
            merged.BeatPredicted += pass.BeatPredicted;
            merged.BeatMatchedPredictions += pass.BeatMatchedPredictions;
            merged.BeatMatchedBeats += pass.BeatMatchedBeats;
            merged.Beats += pass.Beats;
            merged.TempoCorrect += pass.TempoCorrect;
            merged.TempoFrames += pass.TempoFrames;
            merged.KiaiCorrect += pass.KiaiCorrect;
            merged.KiaiFrames += pass.KiaiFrames;
        }

        for(int k = 1; k < kernels::LOSS_TERMS; ++k) result.Terms[k] = MeanTerm(merged, k);

        result.Terms[kernels::LOSS_TOTAL] = result.Loss;

        for(int k = 0; k < config::N_ONSET_THRESHOLDS; ++k)
        {
            const double score = f1(merged.OnsetMatchedPredictions[k], merged.OnsetPredicted[k], merged.OnsetMatchedNotes[k], merged.OnsetNotes);

            if(score <= result.OnsetF1) continue;

            result.OnsetF1 = score;
            result.OnsetThreshold = config::ONSET_THRESHOLDS[k];
        }

        result.BeatF1 = f1(merged.BeatMatchedPredictions, merged.BeatPredicted, merged.BeatMatchedBeats, merged.Beats);
        result.TempoAccuracy = ratio(merged.TempoCorrect, merged.TempoFrames);
        result.KiaiAccuracy = ratio(merged.KiaiCorrect, merged.KiaiFrames);
        return result;
    }

    double StageScore(Stage stage, const ValidationResult& result)
    {
        return stage == Stage::Rhythm ? result.OnsetF1 : -result.Loss;
    }

    std::string FormatTerms(Stage stage, std::span<const double, kernels::LOSS_TERMS> terms)
    {
        const std::span<const TermName> names = stage == Stage::Rhythm ? std::span<const TermName>(RHYTHM_TERMS) : std::span<const TermName>(FULL_TERMS);
        std::string text;

        for(const TermName& name : names) text += std::format("{}{} {:.4f}", text.empty() ? "" : "  ", name.Name, terms[name.Term]);

        return text;
    }

    std::string FormatValidation(Stage stage, const ValidationResult& result)
    {
        const std::string onset = std::format("onset F1 {:.4f} @ {:.2f}", result.OnsetF1, result.OnsetThreshold);

        if(stage == Stage::Rhythm) return std::format("{}  loss {:.4f}", onset, result.Loss);

        return std::format("{}  beat F1 {:.4f}  tempo {:.1f} %  kiai {:.1f} %  |  {}", onset, result.BeatF1, 100.0 * result.TempoAccuracy, 100.0 * result.KiaiAccuracy, FormatTerms(stage, result.Terms));
    }

    std::string FormatDuration(double seconds)
    {
        const auto total = static_cast<long long>(seconds);
        return total >= 3600 ? std::format("{}h{:02}m", total / 3600, total % 3600 / 60) : std::format("{}m{:02}s", total / 60, total % 60);
    }
}
