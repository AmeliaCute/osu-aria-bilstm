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
        int LowBands = 0;
        int HighStart = 0;
    };

    struct SpectralFrame
    {
        float LogEnergy;
        float Flux;
        float LowFlux;
        float HighFlux;
        float Centroid;
    };

    struct AudioFeatures
    {
        std::vector<float> Mfcc;
        std::vector<SpectralFrame> Spectral;
    };

    MfccTables BuildMfccTables();

    class MfccEngine
    {
        public:
        explicit MfccEngine(int framesPerChunk = 4096);
        ~MfccEngine();
        MfccEngine(const MfccEngine&) = delete;
        MfccEngine& operator=(const MfccEngine&) = delete;

        AudioFeatures Compute(const std::vector<float>& samples);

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
        gpu::DeviceBuffer<float> logMel;
        gpu::DeviceBuffer<SpectralFrame> spectral;
        int lowBands = 0;
        int highStart = 0;
        gpu::DeviceBuffer<float> deviceSamples;

        void uploadTables();
    };
}
