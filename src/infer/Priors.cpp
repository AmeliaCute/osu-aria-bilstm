#include <algorithm>
#include <cmath>
#include <infer/Priors.hpp>
#include <vector>

namespace osubilstm::infer
{
    namespace
    {
        constexpr size_t MINIMUM_SAMPLES = 200;
        constexpr double FIRST_RADIUS = 0.15;
        constexpr double RADIUS_GROWTH = 1.5;
        constexpr double MAXIMUM_RADIUS = 3.0;

        template <typename Field>
        double median(const std::vector<const pack::DiffRecord*>& diffs, Field field)
        {
            std::vector<double> values;
            values.reserve(diffs.size());

            for(const pack::DiffRecord* diff : diffs) values.push_back(static_cast<double>(field(*diff)));

            std::nth_element(values.begin(), values.begin() + static_cast<long>(values.size() / 2), values.end());
            return values[values.size() / 2];
        }

        std::vector<const pack::DiffRecord*> neighbours(const pack::PackReader& pack, double stars)
        {
            std::vector<const pack::DiffRecord*> selected;

            for(double radius = FIRST_RADIUS; radius <= MAXIMUM_RADIUS && selected.size() < MINIMUM_SAMPLES; radius *= RADIUS_GROWTH)
            {
                selected.clear();

                for(const pack::DiffRecord& diff : pack.Diffs())
                {
                    if(diff.StarRating <= 0.0f || diff.Density <= 0.0f) continue;
                    if(std::abs(diff.StarRating - stars) <= radius) selected.push_back(&diff);
                }
            }

            return selected;
        }
    }

    DifficultyPrior PriorForStars(const pack::PackReader& pack, double stars)
    {
        const std::vector<const pack::DiffRecord*> diffs = neighbours(pack, stars);
        DifficultyPrior prior;

        if(diffs.empty()) return prior;

        prior.Samples = static_cast<int>(diffs.size());
        prior.CircleSize = median(diffs, [](const pack::DiffRecord& d) { return d.CircleSize; });
        prior.ApproachRate = median(diffs, [](const pack::DiffRecord& d) { return d.ApproachRate; });
        prior.OverallDifficulty = median(diffs, [](const pack::DiffRecord& d) { return d.OverallDifficulty; });
        prior.HpDrainRate = median(diffs, [](const pack::DiffRecord& d) { return d.HpDrainRate; });
        prior.SliderMultiplier = median(diffs, [](const pack::DiffRecord& d) { return d.SliderMultiplier; });
        prior.SliderTickRate = median(diffs, [](const pack::DiffRecord& d) { return d.SliderTickRate; });
        prior.Density = median(diffs, [](const pack::DiffRecord& d) { return d.Density; });

        for(int k = 0; k < config::N_STYLE; ++k) prior.Style[k] = static_cast<float>(median(diffs, [k](const pack::DiffRecord& d) { return d.Style[k]; }));

        return prior;
    }
}
