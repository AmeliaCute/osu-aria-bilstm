#include <kernels/Lstm.hpp>
#include <model/LegacyWeights.hpp>

#include <cmath>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

namespace osubilstm::model
{
    namespace
    {
        constexpr int GATES = 4;
        constexpr uint32_t HEAD_SEED_OFFSET = 999;

        LegacyDirection initialDirection(int inputSize, int hidden, uint32_t seed)
        {
            std::mt19937 random(seed);
            const float bound = 1.0f / std::sqrt(static_cast<float>(hidden));
            std::uniform_real_distribution<float> uniform(-bound, bound);
            LegacyDirection direction;
            direction.InputSize = inputSize;
            direction.Weights.resize(static_cast<size_t>(GATES) * hidden * (hidden + inputSize));
            direction.Bias.assign(static_cast<size_t>(GATES) * hidden, 0.0f);

            for(float& weight : direction.Weights) weight = uniform(random);

            std::fill(direction.Bias.begin(), direction.Bias.begin() + hidden, 1.0f);
            return direction;
        }

        std::vector<float> jsonMatrix(const nlohmann::json& json, int& rows, int& columns)
        {
            rows = json.at("rows").get<int>();
            columns = json.at("cols").get<int>();
            return json.at("data").get<std::vector<float>>();
        }

        LegacyDirection jsonDirection(const nlohmann::json& json, const std::string& prefix, int hidden)
        {
            int rows = 0;
            int columns = 0;
            LegacyDirection direction;
            direction.Weights = jsonMatrix(json.at(prefix + "W"), rows, columns);
            direction.InputSize = columns - hidden;
            int biasRows = 0;
            int biasColumns = 0;
            direction.Bias = jsonMatrix(json.at(prefix + "b"), biasRows, biasColumns);

            if(rows != GATES * hidden || static_cast<int>(direction.Bias.size()) != GATES * hidden) throw std::runtime_error("unexpected osu-lstm direction shape");

            return direction;
        }

        void importDirection(const LegacyDirection& source, const ParameterLayout& layout, int layer, int direction, std::vector<float>& target)
        {
            const int hidden = layout.Shape().Hidden;
            const size_t rows = static_cast<size_t>(GATES) * hidden;
            const size_t weights = layout.Weights(layer, direction);
            const size_t bias = layout.Bias(layer, direction);

            for(int gate = 0; gate < GATES; ++gate)
            {
                for(int unit = 0; unit < hidden; ++unit)
                {
                    const size_t sourceRow = static_cast<size_t>(gate) * hidden + unit;
                    const size_t targetRow = static_cast<size_t>(kernels::PermutedRow(unit, gate));
                    target[bias + targetRow] = source.Bias[sourceRow];

                    for(int column = 0; column < hidden + source.InputSize; ++column) target[weights + static_cast<size_t>(column) * rows + targetRow] = source.Weights[static_cast<size_t>(column) * rows + sourceRow];
                }
            }
        }

        LegacyDirection exportDirection(const std::vector<float>& source, const ParameterLayout& layout, int layer, int direction, int inputSize)
        {
            const int hidden = layout.Shape().Hidden;
            const size_t rows = static_cast<size_t>(GATES) * hidden;
            const size_t weights = layout.Weights(layer, direction);
            const size_t bias = layout.Bias(layer, direction);
            LegacyDirection result;
            result.InputSize = inputSize;
            result.Weights.resize(rows * (hidden + inputSize));
            result.Bias.resize(rows);

            for(int gate = 0; gate < GATES; ++gate)
            {
                for(int unit = 0; unit < hidden; ++unit)
                {
                    const size_t targetRow = static_cast<size_t>(gate) * hidden + unit;
                    const size_t sourceRow = static_cast<size_t>(kernels::PermutedRow(unit, gate));
                    result.Bias[targetRow] = source[bias + sourceRow];

                    for(int column = 0; column < hidden + inputSize; ++column) result.Weights[static_cast<size_t>(column) * rows + targetRow] = source[weights + static_cast<size_t>(column) * rows + sourceRow];
                }
            }

            return result;
        }
    }

    LegacyModel InitialRhythmModel(const ModelShape& shape, uint32_t seed)
    {
        LegacyModel model;
        model.Hidden = shape.Hidden;

        for(int layer = 0; layer < shape.Layers; ++layer)
        {
            const int input = layer == 0 ? shape.InputRows : 2 * shape.Hidden;
            model.Directions.push_back(initialDirection(input, shape.Hidden, seed + 10 * layer));
            model.Directions.push_back(initialDirection(input, shape.Hidden, seed + 10 * layer + 5));
        }

        std::mt19937 random(seed + HEAD_SEED_OFFSET);
        const float bound = 1.0f / std::sqrt(2.0f * shape.Hidden);
        std::uniform_real_distribution<float> uniform(-bound, bound);
        model.HeadWeights.resize(static_cast<size_t>(shape.OutputRows) * 2 * shape.Hidden);

        for(float& weight : model.HeadWeights) weight = uniform(random);

        model.HeadBias.assign(static_cast<size_t>(shape.OutputRows), 0.0f);
        return model;
    }

    LegacyModel LoadOsuLstmRhythm(const std::filesystem::path& path)
    {
        std::ifstream file(path);

        if(!file) throw std::runtime_error("cannot open " + path.string());

        const nlohmann::json json = nlohmann::json::parse(file);

        if(json.value("type", std::string()) != "rhythm") throw std::runtime_error(path.string() + " is not an osu-lstm rhythm checkpoint");

        LegacyModel model;
        model.Hidden = json.at("hidden_size").get<int>();
        const int layers = json.at("num_layers").get<int>();

        for(int layer = 0; layer < layers; ++layer)
        {
            model.Directions.push_back(jsonDirection(json, std::format("layer_{}_fwd_", layer), model.Hidden));
            model.Directions.push_back(jsonDirection(json, std::format("layer_{}_bwd_", layer), model.Hidden));
        }

        int rows = 0;
        int columns = 0;
        model.HeadWeights = jsonMatrix(json.at("head_W"), rows, columns);
        model.HeadBias = {json.at("head_b").get<float>()};

        if(json.contains("mfcc_mean")) model.MfccMean = jsonMatrix(json.at("mfcc_mean"), rows, columns);
        if(json.contains("mfcc_std")) model.MfccStdDev = jsonMatrix(json.at("mfcc_std"), rows, columns);

        return model;
    }

    std::vector<float> ImportLegacy(const LegacyModel& legacy, const ParameterLayout& layout)
    {
        const ModelShape& shape = layout.Shape();

        if(legacy.Hidden != shape.Hidden || static_cast<int>(legacy.Directions.size()) != 2 * shape.Layers) throw std::runtime_error("legacy model shape differs from the configured model");

        std::vector<float> parameters(layout.Count(), 0.0f);

        for(int layer = 0; layer < shape.Layers; ++layer)
        {
            for(int direction = 0; direction < 2; ++direction) importDirection(legacy.Directions[2 * layer + direction], layout, layer, direction, parameters);
        }

        std::copy(legacy.HeadWeights.begin(), legacy.HeadWeights.end(), parameters.begin() + static_cast<long>(layout.HeadWeights()));
        std::copy(legacy.HeadBias.begin(), legacy.HeadBias.end(), parameters.begin() + static_cast<long>(layout.HeadBias()));
        return parameters;
    }

    LegacyModel ExportLegacy(const std::vector<float>& parameters, const ParameterLayout& layout, int inputRows)
    {
        const ModelShape& shape = layout.Shape();
        LegacyModel model;
        model.Hidden = shape.Hidden;

        for(int layer = 0; layer < shape.Layers; ++layer)
        {
            for(int direction = 0; direction < 2; ++direction) model.Directions.push_back(exportDirection(parameters, layout, layer, direction, layer == 0 ? inputRows : 2 * shape.Hidden));
        }

        const auto headWeights = parameters.begin() + static_cast<long>(layout.HeadWeights());
        const auto headBias = parameters.begin() + static_cast<long>(layout.HeadBias());
        model.HeadWeights.assign(headWeights, headWeights + static_cast<long>(shape.OutputRows) * 2 * shape.Hidden);
        model.HeadBias.assign(headBias, headBias + shape.OutputRows);
        return model;
    }

    void InitializeFullHead(const ParameterLayout& layout, uint32_t seed, std::vector<float>& parameters)
    {
        const ModelShape& shape = layout.Shape();
        std::mt19937 random(seed + HEAD_SEED_OFFSET);
        std::normal_distribution<float> normal(0.0f, std::sqrt(2.0f / (2.0f * shape.Hidden)));

        for(int column = 0; column < 2 * shape.Hidden; ++column)
        {
            for(int row = 0; row < shape.OutputRows; ++row)
            {
                const bool hitsoundRow = row >= config::OUT_NC && row < config::OUT_SIZE;
                parameters[layout.HeadWeights() + static_cast<size_t>(column) * shape.OutputRows + row] = hitsoundRow ? 0.0f : normal(random);
            }
        }

        for(int row = 0; row < shape.OutputRows; ++row) parameters[layout.HeadBias() + row] = 0.0f;
    }
}
