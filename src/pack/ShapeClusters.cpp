#include <pack/ShapeClusters.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>

namespace osubilstm::pack
{
    namespace
    {
        constexpr size_t SAMPLE_LIMIT = 200000;
        constexpr int ITERATIONS = 25;
        constexpr int DIMENSIONS = 2 * osu::PATH_SAMPLES;

        float distance(const float* a, const float* b)
        {
            float sum = 0.0f;

            for(int d = 0; d < DIMENSIONS; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);

            return sum;
        }

        template <typename Work>
        void parallelFor(size_t count, Work work)
        {
            const size_t threads = std::max<size_t>(1, std::thread::hardware_concurrency());
            std::vector<std::jthread> pool;

            for(size_t t = 0; t < threads; ++t)
            {
                pool.emplace_back([&, t] {
                    for(size_t i = t; i < count; i += threads) work(i); });
            }
        }

        struct Signatures
        {
            std::vector<size_t> Owners;
            std::vector<float> Values;
            std::vector<double> Rotations;
            std::vector<double> Scales;
        };

        Signatures signaturesOf(std::span<const SliderPath> paths)
        {
            Signatures result;

            for(size_t i = 0; i < paths.size(); ++i)
            {
                if(paths[i].Count > 0 && paths[i].Length > 0.0f) result.Owners.push_back(i);
            }

            result.Values.resize(result.Owners.size() * DIMENSIONS);
            result.Rotations.resize(result.Owners.size());
            result.Scales.resize(result.Owners.size());
            parallelFor(result.Owners.size(), [&](size_t k) {
                const osu::PathSignature signature = osu::NormalizedSignature(osu::EvaluateSliderPath(PathObject(paths[result.Owners[k]])), result.Rotations[k], result.Scales[k]);
                std::ranges::copy(signature, result.Values.begin() + static_cast<long>(k * DIMENSIONS)); });
            return result;
        }

        std::vector<float> seedCentroids(const Signatures& signatures, const std::vector<size_t>& sample, int clusters, std::mt19937& random)
        {
            std::vector<float> centroids;
            std::vector<float> nearest(sample.size(), 3.4e38f);
            size_t chosen = sample[random() % sample.size()];

            for(int c = 0; c < clusters; ++c)
            {
                const float* point = signatures.Values.data() + chosen * DIMENSIONS;
                centroids.insert(centroids.end(), point, point + DIMENSIONS);

                for(size_t k = 0; k < sample.size(); ++k) nearest[k] = std::min(nearest[k], distance(signatures.Values.data() + sample[k] * DIMENSIONS, point));

                chosen = sample[std::discrete_distribution<size_t>(nearest.begin(), nearest.end())(random)];
            }

            return centroids;
        }

        std::vector<int> assign(const Signatures& signatures, const std::vector<float>& centroids, int clusters, std::span<const size_t> members)
        {
            std::vector<int> labels(members.size());
            parallelFor(members.size(), [&](size_t k) {
                const float* point = signatures.Values.data() + members[k] * DIMENSIONS;
                int best = 0;

                for(int c = 1; c < clusters; ++c) best = distance(point, centroids.data() + static_cast<size_t>(c) * DIMENSIONS) < distance(point, centroids.data() + static_cast<size_t>(best) * DIMENSIONS) ? c : best;

                labels[k] = best; });
            return labels;
        }

        void updateCentroids(const Signatures& signatures, const std::vector<size_t>& sample, const std::vector<int>& labels, std::vector<float>& centroids)
        {
            std::vector<double> sums(centroids.size(), 0.0);
            std::vector<double> counts(centroids.size() / DIMENSIONS, 0.0);

            for(size_t k = 0; k < sample.size(); ++k)
            {
                const float* point = signatures.Values.data() + sample[k] * DIMENSIONS;
                counts[labels[k]] += 1.0;

                for(int d = 0; d < DIMENSIONS; ++d) sums[static_cast<size_t>(labels[k]) * DIMENSIONS + d] += point[d];
            }

            for(size_t c = 0; c < counts.size(); ++c)
            {
                if(counts[c] == 0.0) continue;

                for(int d = 0; d < DIMENSIONS; ++d) centroids[c * DIMENSIONS + d] = static_cast<float>(sums[c * DIMENSIONS + d] / counts[c]);
            }
        }

        ShapePrototype prototypeFrom(const SliderPath& path, double rotation, double scale, const float* centroid)
        {
            ShapePrototype prototype{};
            const double cosine = std::cos(-rotation);
            const double sine = std::sin(-rotation);
            prototype.Count = path.Count;
            prototype.Curve = path.Curve;

            for(int k = 0; k < path.Count; ++k)
            {
                const double x = path.Points[2 * k] / scale;
                const double y = path.Points[2 * k + 1] / scale;
                prototype.Points[2 * k] = static_cast<float>(x * cosine - y * sine);
                prototype.Points[2 * k + 1] = static_cast<float>(x * sine + y * cosine);
            }

            std::copy_n(centroid, DIMENSIONS, prototype.Signature);
            return prototype;
        }
    }

    osu::HitObject PathObject(const SliderPath& path)
    {
        osu::HitObject object;
        object.X = 0;
        object.Y = 0;
        object.Type = osu::HitType::Slider;
        object.Curve = static_cast<char>(path.Curve);
        object.Length = path.Length;
        object.Slides = std::max<int>(1, path.Slides);

        for(int k = 0; k < path.Count; ++k) object.ControlPoints.push_back({static_cast<double>(path.Points[2 * k]), static_cast<double>(path.Points[2 * k + 1])});

        return object;
    }

    int NearestShape(const osu::PathSignature& signature, std::span<const ShapePrototype> prototypes)
    {
        int best = 0;
        float bestDistance = 3.4e38f;

        for(size_t c = 0; c < prototypes.size(); ++c)
        {
            const float value = distance(signature.data(), prototypes[c].Signature);

            if(value >= bestDistance) continue;

            bestDistance = value;
            best = static_cast<int>(c);
        }

        return best;
    }

    std::vector<ShapePrototype> ClusterShapes(std::span<SliderPath> paths, int clusters, uint32_t seed)
    {
        const Signatures signatures = signaturesOf(paths);

        if(signatures.Owners.empty()) return {};

        std::mt19937 random(seed);
        std::vector<size_t> all(signatures.Owners.size());

        for(size_t k = 0; k < all.size(); ++k) all[k] = k;

        std::vector<size_t> sample = all;
        std::ranges::shuffle(sample, random);
        sample.resize(std::min(sample.size(), SAMPLE_LIMIT));
        clusters = std::min<int>(clusters, static_cast<int>(sample.size()));
        std::vector<float> centroids = seedCentroids(signatures, sample, clusters, random);

        for(int iteration = 0; iteration < ITERATIONS; ++iteration) updateCentroids(signatures, sample, assign(signatures, centroids, clusters, sample), centroids);

        const std::vector<int> labels = assign(signatures, centroids, clusters, all);
        std::vector<ShapePrototype> prototypes(static_cast<size_t>(clusters));
        std::vector<float> medoidDistance(static_cast<size_t>(clusters), 3.4e38f);

        for(size_t k = 0; k < all.size(); ++k)
        {
            const int label = labels[k];
            const float* point = signatures.Values.data() + k * DIMENSIONS;
            const float value = distance(point, centroids.data() + static_cast<size_t>(label) * DIMENSIONS);
            SliderPath& path = paths[signatures.Owners[k]];
            path.Shape = static_cast<uint8_t>(label);
            ++prototypes[label].Members;
            prototypes[label].Spread += std::sqrt(value);

            if(value >= medoidDistance[label]) continue;

            const uint32_t members = prototypes[label].Members;
            const float spread = prototypes[label].Spread;
            medoidDistance[label] = value;
            prototypes[label] = prototypeFrom(path, signatures.Rotations[k], signatures.Scales[k], centroids.data() + static_cast<size_t>(label) * DIMENSIONS);
            prototypes[label].Members = members;
            prototypes[label].Spread = spread;
        }

        for(ShapePrototype& prototype : prototypes) prototype.Spread /= static_cast<float>(std::max<uint32_t>(prototype.Members, 1));

        return prototypes;
    }
}
