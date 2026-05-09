#include <pack/MusicFeatures.hpp>

#include <algorithm>
#include <cmath>

namespace osubilstm::pack
{
    namespace
    {
        constexpr int ENERGY_SMOOTH_FRAMES = 43;
        constexpr double MINIMUM_ENERGY_SPREAD = 0.1;
        constexpr double RELATIVE_ENERGY_LIMIT = 4.0;
        constexpr double ONSET_PERCENTILE = 0.99;
        constexpr double BRIGHTNESS_GAIN = 2.0;
        constexpr int TIMBRE_FIRST = 1;
        constexpr int TIMBRE_COUNT = 31;
        constexpr int NOVELTY_HALF_WIDTH = 8;
        constexpr int REPEAT_LENGTH = 8;
        constexpr int REPEAT_MINIMUM_LAG = 8;
        constexpr int REPEAT_MAXIMUM_LAG = 255;

        using Matrix = std::vector<float>;

        uint8_t toByte(double value)
        {
            return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));
        }

        std::vector<double> prefixSums(const std::vector<double>& values)
        {
            std::vector<double> sums(values.size() + 1, 0.0);

            for(size_t i = 0; i < values.size(); ++i) sums[i + 1] = sums[i] + values[i];

            return sums;
        }

        std::vector<double> boxMean(const std::vector<double>& values, int radius)
        {
            const std::vector<double> sums = prefixSums(values);
            const int count = static_cast<int>(values.size());
            std::vector<double> means(values.size());

            for(int t = 0; t < count; ++t)
            {
                const int first = std::max(0, t - radius);
                const int last = std::min(count, t + radius + 1);
                means[t] = (sums[last] - sums[first]) / (last - first);
            }

            return means;
        }

        std::vector<int8_t> relativeEnergy(const std::vector<kernels::SpectralFrame>& spectral)
        {
            std::vector<double> energy(spectral.size());

            for(size_t t = 0; t < spectral.size(); ++t) energy[t] = spectral[t].LogEnergy;

            const std::vector<double> smooth = boxMean(energy, ENERGY_SMOOTH_FRAMES);
            double mean = 0.0;
            double squares = 0.0;

            for(double value : smooth)
            {
                mean += value;
                squares += value * value;
            }

            mean /= static_cast<double>(smooth.size());
            const double spread = std::max(std::sqrt(std::max(squares / static_cast<double>(smooth.size()) - mean * mean, 0.0)), MINIMUM_ENERGY_SPREAD);
            std::vector<int8_t> relative(smooth.size());

            for(size_t t = 0; t < smooth.size(); ++t) relative[t] = static_cast<int8_t>(std::lround(std::clamp((smooth[t] - mean) / spread, -RELATIVE_ENERGY_LIMIT, RELATIVE_ENERGY_LIMIT) * RELATIVE_ENERGY_SCALE));

            return relative;
        }

        template <typename Field>
        std::vector<uint8_t> normalizedOnsets(const std::vector<kernels::SpectralFrame>& spectral, Field field)
        {
            std::vector<float> values(spectral.size());

            for(size_t t = 0; t < spectral.size(); ++t) values[t] = spectral[t].*field;

            std::vector<float> sorted = values;
            const auto rank = sorted.begin() + static_cast<long>(static_cast<double>(sorted.size() - 1) * ONSET_PERCENTILE);
            std::nth_element(sorted.begin(), rank, sorted.end());
            const double scale = std::max(static_cast<double>(*rank), 1e-6);
            std::vector<uint8_t> onsets(values.size());

            for(size_t t = 0; t < values.size(); ++t) onsets[t] = toByte(values[t] / scale);

            return onsets;
        }

        Matrix blockSimilarity(const std::vector<float>& mfcc, const MfccStatistics& statistics, int frames, int& blocks)
        {
            blocks = (frames + MUSIC_BLOCK_FRAMES - 1) / MUSIC_BLOCK_FRAMES;
            std::vector<double> features(static_cast<size_t>(blocks) * TIMBRE_COUNT, 0.0);

            for(int t = 0; t < frames; ++t)
            {
                double* block = features.data() + static_cast<size_t>(t / MUSIC_BLOCK_FRAMES) * TIMBRE_COUNT;

                for(int k = 0; k < TIMBRE_COUNT; ++k) block[k] += (mfcc[static_cast<size_t>(t) * config::N_MFCC + TIMBRE_FIRST + k] - statistics.Mean[TIMBRE_FIRST + k]) / statistics.StdDev[TIMBRE_FIRST + k];
            }

            for(int b = 0; b < blocks; ++b)
            {
                double norm = 0.0;

                for(int k = 0; k < TIMBRE_COUNT; ++k) norm += features[static_cast<size_t>(b) * TIMBRE_COUNT + k] * features[static_cast<size_t>(b) * TIMBRE_COUNT + k];

                norm = std::max(std::sqrt(norm), 1e-9);

                for(int k = 0; k < TIMBRE_COUNT; ++k) features[static_cast<size_t>(b) * TIMBRE_COUNT + k] /= norm;
            }

            Matrix similarity(static_cast<size_t>(blocks) * blocks);

            for(int i = 0; i < blocks; ++i)
            {
                for(int j = 0; j < blocks; ++j)
                {
                    double dot = 0.0;

                    for(int k = 0; k < TIMBRE_COUNT; ++k) dot += features[static_cast<size_t>(i) * TIMBRE_COUNT + k] * features[static_cast<size_t>(j) * TIMBRE_COUNT + k];

                    similarity[static_cast<size_t>(i) * blocks + j] = static_cast<float>(dot);
                }
            }

            return similarity;
        }

        std::vector<double> noveltyCurve(const Matrix& similarity, int blocks)
        {
            const double sigma = NOVELTY_HALF_WIDTH / 2.0;
            std::vector<double> novelty(static_cast<size_t>(blocks), 0.0);
            double largest = 1e-9;

            for(int i = 0; i < blocks; ++i)
            {
                double sum = 0.0;

                for(int a = -NOVELTY_HALF_WIDTH; a < NOVELTY_HALF_WIDTH; ++a)
                {
                    for(int b = -NOVELTY_HALF_WIDTH; b < NOVELTY_HALF_WIDTH; ++b)
                    {
                        const int row = std::clamp(i + a, 0, blocks - 1);
                        const int column = std::clamp(i + b, 0, blocks - 1);
                        const double sign = (a < 0) == (b < 0) ? 1.0 : -1.0;
                        const double taper = std::exp(-(a * a + b * b) / (2.0 * sigma * sigma));
                        sum += sign * taper * similarity[static_cast<size_t>(row) * blocks + column];
                    }
                }

                novelty[i] = std::max(sum, 0.0);
                largest = std::max(largest, novelty[i]);
            }

            for(double& value : novelty) value /= largest;

            return novelty;
        }

        void bestRepeat(const Matrix& similarity, int blocks, int block, uint8_t& lag, uint8_t& confidence)
        {
            double best = 0.0;
            int bestLag = 0;

            for(int candidate = REPEAT_MINIMUM_LAG; candidate <= std::min(block, REPEAT_MAXIMUM_LAG); ++candidate)
            {
                const int length = std::min(REPEAT_LENGTH, block - candidate + 1);
                double score = 0.0;

                for(int k = 0; k < length; ++k) score += similarity[static_cast<size_t>(block - k) * blocks + (block - k - candidate)];

                score /= REPEAT_LENGTH;

                if(score <= best) continue;

                best = score;
                bestLag = candidate;
            }

            lag = static_cast<uint8_t>(bestLag);
            confidence = toByte(best);
        }
    }

    std::vector<MusicFrame> ComputeMusicFrames(const std::vector<kernels::SpectralFrame>& spectral, const std::vector<float>& mfcc, const MfccStatistics& statistics)
    {
        const int frames = static_cast<int>(spectral.size());
        std::vector<MusicFrame> music(spectral.size());

        if(frames == 0) return music;

        const std::vector<int8_t> energy = relativeEnergy(spectral);
        const std::vector<uint8_t> onset = normalizedOnsets(spectral, &kernels::SpectralFrame::Flux);
        const std::vector<uint8_t> lowOnset = normalizedOnsets(spectral, &kernels::SpectralFrame::LowFlux);
        const std::vector<uint8_t> highOnset = normalizedOnsets(spectral, &kernels::SpectralFrame::HighFlux);
        int blocks = 0;
        const Matrix similarity = blockSimilarity(mfcc, statistics, frames, blocks);
        const std::vector<double> novelty = noveltyCurve(similarity, blocks);
        std::vector<uint8_t> lags(static_cast<size_t>(blocks));
        std::vector<uint8_t> confidences(static_cast<size_t>(blocks));

        for(int b = 0; b < blocks; ++b) bestRepeat(similarity, blocks, b, lags[b], confidences[b]);

        for(int t = 0; t < frames; ++t)
        {
            const double position = (t + 0.5) / MUSIC_BLOCK_FRAMES - 0.5;
            const int left = std::clamp(static_cast<int>(std::floor(position)), 0, blocks - 1);
            const int right = std::min(left + 1, blocks - 1);
            const double blend = std::clamp(position - left, 0.0, 1.0);
            const int block = t / MUSIC_BLOCK_FRAMES;
            music[t] = {energy[t], onset[t], lowOnset[t], highOnset[t], toByte(spectral[t].Centroid * BRIGHTNESS_GAIN), toByte(novelty[left] * (1.0 - blend) + novelty[right] * blend), lags[block], confidences[block]};
        }

        return music;
    }
}
