#pragma once

#include <kernels/Batch.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace osubilstm::kernels
{
    inline constexpr int PERSISTENT_HIDDEN = 256;
    inline constexpr int PERSISTENT_UNITS_PER_BLOCK = 32;
    inline constexpr int PERSISTENT_BLOCKS_PER_DIRECTION = PERSISTENT_HIDDEN / PERSISTENT_UNITS_PER_BLOCK;
    inline constexpr int PERSISTENT_MAX_BATCH = 128;

    struct RecurrentView
    {
        int Window = 0;
        int Batch = 0;
        int HiddenSize = 0;
        int Training = 0;
        float DropoutRate = 0.0f;
        uint64_t DropoutSeed = 0;
        const int* Step = nullptr;
        const void* Recurrent[2] = {nullptr, nullptr};
        const float* Bias[2] = {nullptr, nullptr};
        void* Gates = nullptr;
        float* Cells = nullptr;
        void* Outputs = nullptr;
        void* Dropped = nullptr;
        int* Counters = nullptr;
        const float* SequenceGradient = nullptr;
        int MaskSequenceGradient = 0;
        float* RecurrentGradient = nullptr;
        float* CellGradient = nullptr;
        float* Partials = nullptr;
    };

    constexpr int PermutedRow(int unit, int gate)
    {
        return (unit / 4) * 16 + gate * 4 + unit % 4;
    }

    size_t PersistentPartialCount(int batch);
    bool PersistentSupported(int hidden, int batch);
    void LaunchCellForward(const RecurrentView& view, int step, Precision precision, cudaStream_t stream);
    void LaunchCellBackward(const RecurrentView& view, int step, Precision precision, cudaStream_t stream);
    void LaunchPersistentForward(const RecurrentView& view, cudaStream_t stream);
    void LaunchPersistentBackward(const RecurrentView& view, cudaStream_t stream);
}
