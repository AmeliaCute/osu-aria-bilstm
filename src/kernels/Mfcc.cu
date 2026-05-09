#include <core/Config.hpp>
#include <gpu/Check.hpp>
#include <kernels/Mfcc.hpp>

#include <algorithm>
#include <vector>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int MEL_THREADS = config::N_MELS;

        __global__ void buildFrames(const float* samples, long long sampleCount, const double* window, double* frames, int firstFrame, int frameCount)
        {
            const int frame = blockIdx.x;

            if(frame >= frameCount) return;

            const long long start = static_cast<long long>(firstFrame + frame) * config::HOP_SIZE;
            double* target = frames + static_cast<size_t>(frame) * config::FFT_SIZE;

            for(int i = threadIdx.x; i < config::FFT_SIZE; i += blockDim.x)
            {
                const long long index = start + i;
                target[i] = index < sampleCount ? static_cast<double>(samples[index]) * window[i] : 0.0;
            }
        }

        __device__ double melEnergy(const cufftDoubleComplex* bins, int left, int center, int right)
        {
            double energy = 0.0;

            for(int k = left; k < center && k < config::FFT_BINS; ++k)
            {
                const double power = (bins[k].x * bins[k].x + bins[k].y * bins[k].y) / config::FFT_SIZE;
                energy += static_cast<double>(k - left) / (center - left) * power;
            }

            for(int k = center; k < right && k < config::FFT_BINS; ++k)
            {
                const double power = (bins[k].x * bins[k].x + bins[k].y * bins[k].y) / config::FFT_SIZE;
                energy += static_cast<double>(right - k) / (right - center) * power;
            }

            return energy;
        }

        __global__ void melCepstrum(const cufftDoubleComplex* spectrum, const int* melEdges, const double* dct, float* output, float* logMelRows, int frameCount)
        {
            __shared__ double logMel[config::N_MELS];
            const int frame = blockIdx.x;

            if(frame >= frameCount) return;

            const cufftDoubleComplex* bins = spectrum + static_cast<size_t>(frame) * config::FFT_BINS;
            const int mel = threadIdx.x;
            logMel[mel] = log(melEnergy(bins, melEdges[mel], melEdges[mel + 1], melEdges[mel + 2]) + config::MEL_EPS);
            logMelRows[static_cast<size_t>(frame + 1) * config::N_MELS + mel] = static_cast<float>(logMel[mel]);
            __syncthreads();

            if(mel >= config::N_MFCC) return;

            double sum = 0.0;

            for(int n = 0; n < config::N_MELS; ++n) sum += dct[mel * config::N_MELS + n] * logMel[n];

            output[static_cast<size_t>(frame) * config::N_MFCC + mel] = static_cast<float>(sum);
        }

        __device__ float blockSum(float value, float* scratch)
        {
            for(int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);

            if((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = value;

            __syncthreads();
            float total = 0.0f;

            for(int warp = 0; warp < MEL_THREADS / 32; ++warp) total += scratch[warp];

            __syncthreads();
            return total;
        }

        __global__ void spectralFeatures(const float* logMelRows, SpectralFrame* output, int frameCount, int firstFrame, int lowBands, int highStart)
        {
            __shared__ float scratch[MEL_THREADS / 32];
            const int frame = blockIdx.x;

            if(frame >= frameCount) return;

            const int band = threadIdx.x;
            const float current = logMelRows[static_cast<size_t>(frame + 1) * config::N_MELS + band];
            const float previous = firstFrame + frame == 0 ? current : logMelRows[static_cast<size_t>(frame) * config::N_MELS + band];
            const float rise = fmaxf(current - previous, 0.0f);
            const float power = expf(current);
            const float energy = blockSum(current, scratch);
            const float flux = blockSum(rise, scratch);
            const float low = blockSum(band < lowBands ? rise : 0.0f, scratch);
            const float high = blockSum(band >= highStart ? rise : 0.0f, scratch);
            const float weighted = blockSum(power * band, scratch);
            const float total = blockSum(power, scratch);

            if(band != 0) return;

            output[frame] = {energy / config::N_MELS, flux / config::N_MELS, low / static_cast<float>(lowBands), high / static_cast<float>(config::N_MELS - highStart), total > 0.0f ? weighted / total / config::N_MELS : 0.0f};
        }
    }

    MfccEngine::MfccEngine(int framesPerChunk) : chunkFrames(framesPerChunk), window(config::FFT_SIZE), dct(config::N_MFCC * config::N_MELS), melEdges(config::N_MELS + 2), frames(static_cast<size_t>(framesPerChunk) * config::FFT_SIZE), spectrum(static_cast<size_t>(framesPerChunk) * config::FFT_BINS), coefficients(static_cast<size_t>(framesPerChunk) * config::N_MFCC), logMel(static_cast<size_t>(framesPerChunk + 1) * config::N_MELS), spectral(static_cast<size_t>(framesPerChunk))
    {
        int size = config::FFT_SIZE;
        gpu::ThrowIfFailed(cufftPlanMany(&plan, 1, &size, nullptr, 1, config::FFT_SIZE, nullptr, 1, config::FFT_BINS, CUFFT_D2Z, framesPerChunk), "cufftPlanMany");
        gpu::ThrowIfFailed(cufftSetStream(plan, stream.Get()), "cufftSetStream");
        uploadTables();
    }

    MfccEngine::~MfccEngine()
    {
        if(plan) cufftDestroy(plan);
    }

    int MfccEngine::FrameCount(size_t sampleCount)
    {
        return static_cast<int>((sampleCount + config::HOP_SIZE - 1) / config::HOP_SIZE);
    }

    void MfccEngine::uploadTables()
    {
        const MfccTables tables = BuildMfccTables();
        gpu::ThrowIfFailed(cudaMemcpy(window.Data(), tables.Window.data(), window.Bytes(), cudaMemcpyHostToDevice), "upload window");
        gpu::ThrowIfFailed(cudaMemcpy(dct.Data(), tables.Dct.data(), dct.Bytes(), cudaMemcpyHostToDevice), "upload dct");
        gpu::ThrowIfFailed(cudaMemcpy(melEdges.Data(), tables.MelEdges.data(), melEdges.Bytes(), cudaMemcpyHostToDevice), "upload mel edges");
        lowBands = tables.LowBands;
        highStart = tables.HighStart;
    }

    AudioFeatures MfccEngine::Compute(const std::vector<float>& samples)
    {
        const int totalFrames = FrameCount(samples.size());
        AudioFeatures output;
        output.Mfcc.resize(static_cast<size_t>(totalFrames) * config::N_MFCC);
        output.Spectral.resize(static_cast<size_t>(totalFrames));

        if(totalFrames == 0) return output;

        if(deviceSamples.Size() < samples.size()) deviceSamples = gpu::DeviceBuffer<float>(samples.size());

        gpu::ThrowIfFailed(cudaMemcpyAsync(deviceSamples.Data(), samples.data(), samples.size() * sizeof(float), cudaMemcpyHostToDevice, stream.Get()), "upload samples");

        for(int first = 0; first < totalFrames; first += chunkFrames)
        {
            const int count = std::min(chunkFrames, totalFrames - first);
            buildFrames<<<count, 256, 0, stream.Get()>>>(deviceSamples.Data(), static_cast<long long>(samples.size()), window.Data(), frames.Data(), first, count);
            gpu::ThrowIfFailed(cufftExecD2Z(plan, frames.Data(), spectrum.Data()), "cufftExecD2Z");
            melCepstrum<<<count, MEL_THREADS, 0, stream.Get()>>>(spectrum.Data(), melEdges.Data(), dct.Data(), coefficients.Data(), logMel.Data(), count);
            spectralFeatures<<<count, MEL_THREADS, 0, stream.Get()>>>(logMel.Data(), spectral.Data(), count, first, lowBands, highStart);
            gpu::ThrowIfLaunchFailed("melCepstrum");
            gpu::ThrowIfFailed(cudaMemcpyAsync(output.Mfcc.data() + static_cast<size_t>(first) * config::N_MFCC, coefficients.Data(), static_cast<size_t>(count) * config::N_MFCC * sizeof(float), cudaMemcpyDeviceToHost, stream.Get()), "download mfcc");
            gpu::ThrowIfFailed(cudaMemcpyAsync(output.Spectral.data() + first, spectral.Data(), static_cast<size_t>(count) * sizeof(SpectralFrame), cudaMemcpyDeviceToHost, stream.Get()), "download spectral features");
            gpu::ThrowIfFailed(cudaMemcpyAsync(logMel.Data(), logMel.Data() + static_cast<size_t>(count) * config::N_MELS, config::N_MELS * sizeof(float), cudaMemcpyDeviceToDevice, stream.Get()), "carry last mel frame");
        }

        stream.Synchronize();
        return output;
    }
}
