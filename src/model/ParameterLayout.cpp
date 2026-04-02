#include <model/ParameterLayout.hpp>

#include <algorithm>

namespace osubilstm::model
{
    namespace
    {
        constexpr size_t BLOCK_ALIGNMENT = 64;

        size_t alignBlock(size_t offset)
        {
            return (offset + BLOCK_ALIGNMENT - 1) / BLOCK_ALIGNMENT * BLOCK_ALIGNMENT;
        }

        void addChunks(std::vector<kernels::ParameterChunk>& chunks, size_t offset, size_t count, uint16_t group, bool decay)
        {
            for(size_t start = 0; start < count; start += kernels::OPTIMIZER_CHUNK)
            {
                const auto size = static_cast<uint32_t>(std::min<size_t>(kernels::OPTIMIZER_CHUNK, count - start));
                chunks.push_back({offset + start, size, group, static_cast<uint16_t>(decay ? 1 : 0)});
            }
        }
    }

    ParameterLayout::ParameterLayout(const ModelShape& modelShape) : shape(modelShape)
    {
        size_t offset = 0;

        for(int layer = 0; layer < shape.Layers; ++layer)
        {
            layerOffsets.push_back(offset);
            offset = alignBlock(offset + 2 * DirectionStride(layer));
        }

        headWeights = offset;
        headBias = alignBlock(headWeights + static_cast<size_t>(shape.OutputRows) * 2 * shape.Hidden);
        count = alignBlock(headBias + static_cast<size_t>(shape.OutputRows));
    }

    int ParameterLayout::LayerInput(int layer) const
    {
        return layer == 0 ? shape.InputStride : 2 * shape.Hidden;
    }

    size_t ParameterLayout::DirectionStride(int layer) const
    {
        const size_t gates = 4 * static_cast<size_t>(shape.Hidden);
        return gates * (shape.Hidden + LayerInput(layer)) + gates;
    }

    size_t ParameterLayout::Weights(int layer, int direction) const
    {
        return layerOffsets[layer] + static_cast<size_t>(direction) * DirectionStride(layer);
    }

    size_t ParameterLayout::Bias(int layer, int direction) const
    {
        return Weights(layer, direction) + 4 * static_cast<size_t>(shape.Hidden) * (shape.Hidden + LayerInput(layer));
    }

    int ParameterLayout::ClipGroups(ClipMode mode) const
    {
        return mode == ClipMode::Global ? 1 : 2 * shape.Layers;
    }

    std::vector<kernels::ParameterChunk> ParameterLayout::Chunks(ClipMode mode, bool decayWeights) const
    {
        std::vector<kernels::ParameterChunk> chunks;
        const size_t gates = 4 * static_cast<size_t>(shape.Hidden);

        for(int layer = 0; layer < shape.Layers; ++layer)
        {
            for(int direction = 0; direction < 2; ++direction)
            {
                const auto group = static_cast<uint16_t>(mode == ClipMode::Global ? 0 : 2 * layer + direction);
                addChunks(chunks, Weights(layer, direction), gates * (shape.Hidden + LayerInput(layer)), group, decayWeights);
                addChunks(chunks, Bias(layer, direction), gates, group, false);
            }
        }

        const uint16_t headGroup = mode == ClipMode::Global ? 0 : kernels::NO_CLIP_GROUP;
        addChunks(chunks, headWeights, static_cast<size_t>(shape.OutputRows) * 2 * shape.Hidden, headGroup, decayWeights);
        addChunks(chunks, headBias, static_cast<size_t>(shape.OutputRows), headGroup, false);
        return chunks;
    }
}
