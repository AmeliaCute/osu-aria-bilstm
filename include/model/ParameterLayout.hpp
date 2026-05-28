#pragma once

#include <kernels/Optimizer.hpp>

#include <cstddef>
#include <vector>

namespace osubilstm::model
{
    enum class ClipMode
    {
        PerDirection,
        Global
    };

    struct ModelShape
    {
        int InputRows = config::RHYTHM_INPUT_SIZE;
        int InputStride = config::AlignUp(config::RHYTHM_INPUT_SIZE, config::INPUT_ALIGNMENT);
        int Hidden = config::HIDDEN_SIZE;
        int Layers = config::NUM_LAYERS;
        int OutputRows = 1;
    };

    inline ModelShape FullModelShape()
    {
        ModelShape shape;
        shape.InputRows = config::FULL_INPUT_SIZE;
        shape.InputStride = config::AlignUp(config::FULL_INPUT_SIZE, config::INPUT_ALIGNMENT);
        shape.OutputRows = config::OUT_FULL_SIZE;
        return shape;
    }

    class ParameterLayout
    {
        public:
        explicit ParameterLayout(const ModelShape& shape);

        const ModelShape& Shape() const { return shape; }

        int LayerInput(int layer) const;
        size_t Weights(int layer, int direction) const;
        size_t Bias(int layer, int direction) const;
        size_t DirectionStride(int layer) const;

        size_t HeadWeights() const { return headWeights; }

        size_t HeadBias() const { return headBias; }

        size_t Count() const { return count; }

        int ClipGroups(ClipMode mode) const;
        std::vector<kernels::ParameterChunk> Chunks(ClipMode mode, bool decayWeights) const;

        private:
        ModelShape shape;
        std::vector<size_t> layerOffsets;
        size_t headWeights = 0;
        size_t headBias = 0;
        size_t count = 0;
    };
}
