#include <model/LegacyWeights.hpp>
#include <model/Widening.hpp>

#include <algorithm>
#include <stdexcept>

namespace osubilstm::model
{
    namespace
    {
        void copyDirection(const ParameterLayout& source, const std::vector<float>& from, const ParameterLayout& target, std::vector<float>& to, int layer, int direction)
        {
            const size_t gates = 4 * static_cast<size_t>(source.Shape().Hidden);
            const size_t recurrent = gates * source.Shape().Hidden;
            const int copiedColumns = layer == 0 ? source.Shape().InputRows : source.LayerInput(layer);
            const auto sourceWeights = from.begin() + static_cast<long>(source.Weights(layer, direction));
            const auto targetWeights = to.begin() + static_cast<long>(target.Weights(layer, direction));
            std::copy_n(sourceWeights, recurrent, targetWeights);
            std::fill_n(targetWeights + static_cast<long>(recurrent), gates * target.LayerInput(layer), 0.0f);
            std::copy_n(sourceWeights + static_cast<long>(recurrent), gates * copiedColumns, targetWeights + static_cast<long>(recurrent));
            std::copy_n(from.begin() + static_cast<long>(source.Bias(layer, direction)), gates, to.begin() + static_cast<long>(target.Bias(layer, direction)));
        }
    }

    std::vector<float> WidenParameters(const ParameterLayout& source, const std::vector<float>& parameters, const ParameterLayout& target, uint32_t seed)
    {
        const ModelShape& from = source.Shape();
        const ModelShape& to = target.Shape();

        if(from.Hidden != to.Hidden || from.Layers != to.Layers || from.InputRows > to.InputRows || from.OutputRows > to.OutputRows) throw std::invalid_argument("widening needs the same recurrent shape and no fewer rows");
        if(parameters.size() != source.Count()) throw std::invalid_argument("parameter count differs from the source layout");

        std::vector<float> widened(target.Count(), 0.0f);
        InitializeFullHead(target, seed, widened);

        for(int layer = 0; layer < from.Layers; ++layer)
        {
            for(int direction = 0; direction < 2; ++direction) copyDirection(source, parameters, target, widened, layer, direction);
        }

        for(int column = 0; column < 2 * from.Hidden; ++column)
        {
            const auto sourceColumn = parameters.begin() + static_cast<long>(source.HeadWeights() + static_cast<size_t>(column) * from.OutputRows);
            std::copy_n(sourceColumn, from.OutputRows, widened.begin() + static_cast<long>(target.HeadWeights() + static_cast<size_t>(column) * to.OutputRows));
        }

        std::copy_n(parameters.begin() + static_cast<long>(source.HeadBias()), from.OutputRows, widened.begin() + static_cast<long>(target.HeadBias()));
        return widened;
    }
}
