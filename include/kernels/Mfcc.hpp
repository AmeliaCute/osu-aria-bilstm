#pragma once

#include <gpu/DeviceBuffer.hpp>
#include <gpu/Stream.hpp>

#include <cufft.h>

#include <vector>

namespace osubilstm::kernels
{
    struct MfccTables
    {
        std::vector<double> Window;
        std::vector<double> Dct;
        std::vector<int> MelEdges;
    };

    MfccTables BuildMfccTables();

    class MfccEngine
    {
        public:
        explicit MfccEngine(int framesPerChunk = 4096);
        ~MfccEngine();
        MfccEngine(const MfccEngine&) = delete;
        MfccEngine& operator=(const MfccEngine&) = delete;

        std::vector<float> Compute(const std::vector<float>& samples);

        static int FrameCount(size_t sampleCount);

        private:
        int chunkFrames;
        cufftHandle plan = 0;
        gpu::Stream stream;
        gpu::DeviceBuffer<double> window;
        gpu::DeviceBuffer<double> dct;
        gpu::DeviceBuffer<int> melEdges;
        gpu::DeviceBuffer<double> frames;
        gpu::DeviceBuffer<cufftDoubleComplex> spectrum;
        gpu::DeviceBuffer<float> coefficients;
        gpu::DeviceBuffer<float> deviceSamples;

        void uploadTables();
    };
}
