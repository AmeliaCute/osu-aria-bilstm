#include <core/Hash.hpp>
#include <gpu/Check.hpp>
#include <kernels/Lstm.hpp>

#include <cuda_fp16.h>

#include <stdexcept>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr int CELL_THREADS = 256;
        constexpr int PERSISTENT_THREADS = 256;
        constexpr int GATES = 4;
        constexpr int K_TILES = PERSISTENT_HIDDEN / 16;
        constexpr int SHARED_STRIDE = PERSISTENT_HIDDEN + 8;
        constexpr int OWN_ROWS = GATES * PERSISTENT_UNITS_PER_BLOCK;
        constexpr int OWN_TILES = OWN_ROWS / 16;
        constexpr int OWN_STRIDE = OWN_ROWS + 8;
        constexpr int UNIT_TILES = 2;
        constexpr unsigned FULL_MASK = 0xFFFFFFFFu;

        __device__ __forceinline__ float sigmoid(float value)
        {
            return 1.0f / (1.0f + expf(-value));
        }

        __device__ __forceinline__ float toFloat(float value)
        {
            return value;
        }

        __device__ __forceinline__ float toFloat(__half value)
        {
            return __half2float(value);
        }

        __device__ __forceinline__ void assign(float& target, float value)
        {
            target = value;
        }

        __device__ __forceinline__ void assign(__half& target, float value)
        {
            target = __float2half_rn(value);
        }

        __device__ __forceinline__ uint64_t stepSeed(const RecurrentView& view)
        {
            return SplitMix64(view.DropoutSeed ^ static_cast<uint64_t>(view.Step ? *view.Step : 0));
        }

        __device__ __forceinline__ float dropoutScale(uint64_t seed, size_t index, float rate)
        {
            const float uniform = static_cast<float>(SplitMix64(seed ^ (static_cast<uint64_t>(index) * 0x9E3779B97F4A7C15ull)) >> 40) * (1.0f / 16777216.0f);
            return uniform < rate ? 0.0f : 1.0f / (1.0f - rate);
        }

        __device__ __forceinline__ size_t stateIndex(const RecurrentView& view, int time, int sample, int direction, int unit)
        {
            return (static_cast<size_t>(time) * view.Batch + sample) * 2 * view.HiddenSize + direction * view.HiddenSize + unit;
        }

        struct GateGradients
        {
            float Forget;
            float Input;
            float Candidate;
            float Output;
            float Cell;
        };

        __device__ __forceinline__ GateGradients gateGradients(float hiddenGradient, float cellNext, float forget, float input, float candidate, float output, float cell, float previousCell)
        {
            const float tanhCell = tanhf(cell);
            const float cellGradient = hiddenGradient * output * (1.0f - tanhCell * tanhCell) + cellNext;
            GateGradients result;
            result.Forget = cellGradient * previousCell * forget * (1.0f - forget);
            result.Input = cellGradient * candidate * input * (1.0f - input);
            result.Candidate = cellGradient * input * (1.0f - candidate * candidate);
            result.Output = hiddenGradient * tanhCell * output * (1.0f - output);
            result.Cell = cellGradient * forget;
            return result;
        }

        template <typename T>
        __global__ void cellForward(RecurrentView view, int step)
        {
            const int hidden = view.HiddenSize;
            const int index = blockIdx.x * blockDim.x + threadIdx.x;

            if(index >= 2 * hidden * view.Batch) return;

            const int direction = index / (hidden * view.Batch);
            const int sample = (index / hidden) % view.Batch;
            const int unit = index % hidden;
            const int time = direction == 0 ? step : view.Window - 1 - step;
            const int previousTime = direction == 0 ? time - 1 : time + 1;
            T* gates = static_cast<T*>(view.Gates) + (static_cast<size_t>(time) * view.Batch + sample) * 8 * hidden + direction * 4 * hidden;
            const float* bias = view.Bias[direction];
            float value[GATES];

            for(int gate = 0; gate < GATES; ++gate) value[gate] = toFloat(gates[PermutedRow(unit, gate)]) + bias[PermutedRow(unit, gate)];

            const float forget = sigmoid(value[0]);
            const float input = sigmoid(value[1]);
            const float candidate = tanhf(value[2]);
            const float output = sigmoid(value[3]);
            const float previousCell = step > 0 ? view.Cells[stateIndex(view, previousTime, sample, direction, unit)] : 0.0f;
            const float cell = forget * previousCell + input * candidate;
            const float result = output * tanhf(cell);
            const size_t state = stateIndex(view, time, sample, direction, unit);
            assign(gates[PermutedRow(unit, 0)], forget);
            assign(gates[PermutedRow(unit, 1)], input);
            assign(gates[PermutedRow(unit, 2)], candidate);
            assign(gates[PermutedRow(unit, 3)], output);
            view.Cells[state] = cell;
            assign(static_cast<T*>(view.Outputs)[state], result);

            if(view.Dropped) assign(static_cast<T*>(view.Dropped)[state], result * dropoutScale(stepSeed(view), state, view.DropoutRate));
        }

        template <typename T>
        __global__ void cellBackward(RecurrentView view, int step)
        {
            const int hidden = view.HiddenSize;
            const int index = blockIdx.x * blockDim.x + threadIdx.x;

            if(index >= 2 * hidden * view.Batch) return;

            const int direction = index / (hidden * view.Batch);
            const int sample = (index / hidden) % view.Batch;
            const int unit = index % hidden;
            const int time = direction == 0 ? view.Window - 1 - step : step;
            const int previousTime = direction == 0 ? time - 1 : time + 1;
            const size_t state = stateIndex(view, time, sample, direction, unit);
            const size_t carry = (static_cast<size_t>(direction) * view.Batch + sample) * hidden + unit;
            const float mask = view.MaskSequenceGradient ? dropoutScale(stepSeed(view), state, view.DropoutRate) : 1.0f;
            const float hiddenGradient = view.SequenceGradient[state] * mask + (step > 0 ? view.RecurrentGradient[carry] : 0.0f);
            const float cellNext = step > 0 ? view.CellGradient[carry] : 0.0f;
            const bool hasPrevious = previousTime >= 0 && previousTime < view.Window;
            const float previousCell = hasPrevious ? view.Cells[stateIndex(view, previousTime, sample, direction, unit)] : 0.0f;
            T* gates = static_cast<T*>(view.Gates) + (static_cast<size_t>(time) * view.Batch + sample) * 8 * hidden + direction * 4 * hidden;
            const GateGradients gradients = gateGradients(hiddenGradient, cellNext, toFloat(gates[PermutedRow(unit, 0)]), toFloat(gates[PermutedRow(unit, 1)]), toFloat(gates[PermutedRow(unit, 2)]), toFloat(gates[PermutedRow(unit, 3)]), view.Cells[state], previousCell);
            assign(gates[PermutedRow(unit, 0)], gradients.Forget);
            assign(gates[PermutedRow(unit, 1)], gradients.Input);
            assign(gates[PermutedRow(unit, 2)], gradients.Candidate);
            assign(gates[PermutedRow(unit, 3)], gradients.Output);
            view.CellGradient[carry] = gradients.Cell;
        }

        __device__ __forceinline__ uint32_t packHalves(__half low, __half high)
        {
            const __half2 pair = __halves2half2(low, high);
            return *reinterpret_cast<const uint32_t*>(&pair);
        }

        __device__ __forceinline__ void mma16816(float* accumulator, const uint32_t* a, uint32_t b0, uint32_t b1)
        {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(accumulator[0]), "+f"(accumulator[1]), "+f"(accumulator[2]), "+f"(accumulator[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }

        __device__ __forceinline__ void directionBarrier(int* counter, int target)
        {
            __syncthreads();

            if(threadIdx.x == 0)
            {
                __threadfence();
                atomicAdd(counter, 1);

                while(*static_cast<volatile int*>(counter) < target)
                {
                }

                __threadfence();
            }

            __syncthreads();
        }

        __device__ __forceinline__ void loadRecurrentFragments(const __half* recurrent, int rowBase, uint32_t (&fragments)[K_TILES][4])
        {
            constexpr int LD = GATES * PERSISTENT_HIDDEN;
            const int group = (threadIdx.x & 31) >> 2;
            const int quad = threadIdx.x & 3;
            const int top = rowBase + group;
            const int bottom = top + 8;

#pragma unroll
            for(int tile = 0; tile < K_TILES; ++tile)
            {
                const int column = tile * 16 + quad * 2;
                fragments[tile][0] = packHalves(recurrent[column * LD + top], recurrent[(column + 1) * LD + top]);
                fragments[tile][1] = packHalves(recurrent[column * LD + bottom], recurrent[(column + 1) * LD + bottom]);
                fragments[tile][2] = packHalves(recurrent[(column + 8) * LD + top], recurrent[(column + 9) * LD + top]);
                fragments[tile][3] = packHalves(recurrent[(column + 8) * LD + bottom], recurrent[(column + 9) * LD + bottom]);
            }
        }

        template <int TILES>
        __device__ __forceinline__ void loadPreviousHidden(const RecurrentView& view, int direction, int time, __half* previousHidden)
        {
            constexpr int CHUNKS = PERSISTENT_HIDDEN / 8;
            constexpr int ITEMS = TILES * 8 * CHUNKS;
            const __half* outputs = static_cast<const __half*>(view.Outputs);

#pragma unroll
            for(int pass = 0; pass < ITEMS / PERSISTENT_THREADS; ++pass)
            {
                const int index = static_cast<int>(threadIdx.x) + pass * PERSISTENT_THREADS;
                const int sample = index / CHUNKS;
                const int chunk = index % CHUNKS;
                const uint4* source = reinterpret_cast<const uint4*>(outputs + stateIndex(view, time, sample, direction, 0)) + chunk;
                reinterpret_cast<uint4*>(previousHidden + sample * SHARED_STRIDE)[chunk] = __ldcg(source);
            }

            __syncthreads();
        }

        struct ForwardLane
        {
            int Direction;
            int Unit;
            int RowBase;
            bool Low;
            float Bias[GATES];
        };

        struct GateInputs
        {
            __half Forget;
            __half Input;
            __half Candidate;
            __half Output;
        };

        __device__ __forceinline__ __half* forwardGates(const RecurrentView& view, const ForwardLane& lane, int time, int tile)
        {
            const int quad = threadIdx.x & 3;
            const int sample = tile * 8 + quad * 2 + (lane.Low ? 0 : 1);
            return static_cast<__half*>(view.Gates) + (static_cast<size_t>(time) * view.Batch + sample) * 8 * PERSISTENT_HIDDEN + lane.Direction * 4 * PERSISTENT_HIDDEN + lane.RowBase + (lane.Unit & 3);
        }

        __device__ __forceinline__ GateInputs loadGateInputs(const __half* gates)
        {
            return {gates[0], gates[4], gates[8], gates[12]};
        }

        __device__ __forceinline__ void forwardTile(const RecurrentView& view, const ForwardLane& lane, const uint32_t (&fragments)[K_TILES][4], const __half* previousHidden, int time, int tile, const GateInputs& inputs, uint64_t seed, float& cell)
        {
            const int group = (threadIdx.x & 31) >> 2;
            const int quad = threadIdx.x & 3;
            float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const __half* column = previousHidden + (tile * 8 + group) * SHARED_STRIDE + quad * 2;

#pragma unroll
            for(int k = 0; k < K_TILES; ++k) mma16816(accumulator, fragments[k], *reinterpret_cast<const uint32_t*>(column + k * 16), *reinterpret_cast<const uint32_t*>(column + k * 16 + 8));

            const float first = __shfl_xor_sync(FULL_MASK, lane.Low ? accumulator[1] : accumulator[0], 16);
            const float second = __shfl_xor_sync(FULL_MASK, lane.Low ? accumulator[3] : accumulator[2], 16);
            const int sample = tile * 8 + quad * 2 + (lane.Low ? 0 : 1);
            __half* gates = forwardGates(view, lane, time, tile);
            const float forget = sigmoid((lane.Low ? accumulator[0] : first) + __half2float(inputs.Forget) + lane.Bias[0]);
            const float input = sigmoid((lane.Low ? first : accumulator[1]) + __half2float(inputs.Input) + lane.Bias[1]);
            const float candidate = tanhf((lane.Low ? accumulator[2] : second) + __half2float(inputs.Candidate) + lane.Bias[2]);
            const float output = sigmoid((lane.Low ? second : accumulator[3]) + __half2float(inputs.Output) + lane.Bias[3]);
            cell = forget * cell + input * candidate;
            const float result = output * tanhf(cell);
            const size_t state = stateIndex(view, time, sample, lane.Direction, lane.Unit);
            gates[0] = __float2half_rn(forget);
            gates[4] = __float2half_rn(input);
            gates[8] = __float2half_rn(candidate);
            gates[12] = __float2half_rn(output);
            view.Cells[state] = cell;
            static_cast<__half*>(view.Outputs)[state] = __float2half_rn(result);

            if(view.Dropped) static_cast<__half*>(view.Dropped)[state] = __float2half_rn(result * dropoutScale(seed, state, view.DropoutRate));
        }

        template <int TILES>
        __global__ void __launch_bounds__(PERSISTENT_THREADS, 1) persistentForward(RecurrentView view)
        {
            extern __shared__ __half previousHidden[];
            const int warp = threadIdx.x >> 5;
            const int group = (threadIdx.x & 31) >> 2;
            const int slice = blockIdx.x % PERSISTENT_BLOCKS_PER_DIRECTION;
            ForwardLane lane;
            lane.Direction = blockIdx.x / PERSISTENT_BLOCKS_PER_DIRECTION;
            lane.Unit = slice * PERSISTENT_UNITS_PER_BLOCK + warp * 4 + (group & 3);
            lane.RowBase = (slice * 8 + warp) * 16;
            lane.Low = group < 4;

#pragma unroll
            for(int gate = 0; gate < GATES; ++gate) lane.Bias[gate] = view.Bias[lane.Direction][PermutedRow(lane.Unit, gate)];

            uint32_t fragments[K_TILES][4];
            loadRecurrentFragments(static_cast<const __half*>(view.Recurrent[lane.Direction]), lane.RowBase, fragments);
            float cells[TILES];
            GateInputs inputs[TILES];
            const uint64_t seed = stepSeed(view);
            const int first = lane.Direction == 0 ? 0 : view.Window - 1;

#pragma unroll
            for(int tile = 0; tile < TILES; ++tile)
            {
                cells[tile] = 0.0f;
                inputs[tile] = loadGateInputs(forwardGates(view, lane, first, tile));
            }

            for(int index = threadIdx.x; index < TILES * 8 * SHARED_STRIDE; index += PERSISTENT_THREADS) previousHidden[index] = __float2half(0.0f);

            __syncthreads();

            for(int step = 0; step < view.Window; ++step)
            {
                const int time = lane.Direction == 0 ? step : view.Window - 1 - step;
                const int next = lane.Direction == 0 ? time + 1 : time - 1;

#pragma unroll
                for(int tile = 0; tile < TILES; ++tile) forwardTile(view, lane, fragments, previousHidden, time, tile, inputs[tile], seed, cells[tile]);

                if(step == view.Window - 1) break;

#pragma unroll
                for(int tile = 0; tile < TILES; ++tile) inputs[tile] = loadGateInputs(forwardGates(view, lane, next, tile));

                directionBarrier(view.Counters + lane.Direction, (step + 1) * PERSISTENT_BLOCKS_PER_DIRECTION);
                loadPreviousHidden<TILES>(view, lane.Direction, time, previousHidden);
            }
        }

        __device__ __forceinline__ void loadOwnFragments(const __half* recurrent, int slice, uint32_t (&fragments)[UNIT_TILES][OWN_TILES][4])
        {
            constexpr int LD = GATES * PERSISTENT_HIDDEN;
            const int warp = threadIdx.x >> 5;
            const int group = (threadIdx.x & 31) >> 2;
            const int quad = threadIdx.x & 3;

#pragma unroll
            for(int tile = 0; tile < UNIT_TILES; ++tile)
            {
                const __half* top = recurrent + static_cast<size_t>(warp * 32 + tile * 16 + group) * LD + slice * OWN_ROWS;
                const __half* bottom = top + 8 * LD;

#pragma unroll
                for(int k = 0; k < OWN_TILES; ++k)
                {
                    const int row = k * 16 + quad * 2;
                    fragments[tile][k][0] = packHalves(top[row], top[row + 1]);
                    fragments[tile][k][1] = packHalves(bottom[row], bottom[row + 1]);
                    fragments[tile][k][2] = packHalves(top[row + 8], top[row + 9]);
                    fragments[tile][k][3] = packHalves(bottom[row + 8], bottom[row + 9]);
                }
            }
        }

        template <int TILES>
        __device__ __forceinline__ void backwardCells(const RecurrentView& view, int direction, int slice, int time, uint64_t seed, const float* recurrentGradient, float (&cellGradients)[TILES], __half* staged)
        {
            const int previousTime = direction == 0 ? time - 1 : time + 1;
            const bool hasPrevious = previousTime >= 0 && previousTime < view.Window;

#pragma unroll
            for(int slot = 0; slot < TILES; ++slot)
            {
                const int item = threadIdx.x + slot * PERSISTENT_THREADS;
                const int local = item % PERSISTENT_UNITS_PER_BLOCK;
                const int sample = item / PERSISTENT_UNITS_PER_BLOCK;
                const int unit = slice * PERSISTENT_UNITS_PER_BLOCK + local;
                const size_t state = stateIndex(view, time, sample, direction, unit);
                const float mask = view.MaskSequenceGradient ? dropoutScale(seed, state, view.DropoutRate) : 1.0f;
                const float hiddenGradient = view.SequenceGradient[state] * mask + recurrentGradient[local * TILES * 8 + sample];
                __half* gates = static_cast<__half*>(view.Gates) + (static_cast<size_t>(time) * view.Batch + sample) * 8 * PERSISTENT_HIDDEN + direction * 4 * PERSISTENT_HIDDEN;
                const float previousCell = hasPrevious ? view.Cells[stateIndex(view, previousTime, sample, direction, unit)] : 0.0f;
                const GateGradients gradients = gateGradients(hiddenGradient, cellGradients[slot], __half2float(gates[PermutedRow(unit, 0)]), __half2float(gates[PermutedRow(unit, 1)]), __half2float(gates[PermutedRow(unit, 2)]), __half2float(gates[PermutedRow(unit, 3)]), view.Cells[state], previousCell);
                const float values[GATES] = {gradients.Forget, gradients.Input, gradients.Candidate, gradients.Output};

#pragma unroll
                for(int gate = 0; gate < GATES; ++gate)
                {
                    const __half value = __float2half_rn(values[gate]);
                    gates[PermutedRow(unit, gate)] = value;
                    staged[sample * OWN_STRIDE + PermutedRow(unit, gate) - slice * OWN_ROWS] = value;
                }

                cellGradients[slot] = gradients.Cell;
            }

            __syncthreads();
        }

        __device__ __forceinline__ float* partialSlot(const RecurrentView& view, int parity, int direction, int slice)
        {
            return view.Partials + (static_cast<size_t>((parity * 2 + direction) * PERSISTENT_BLOCKS_PER_DIRECTION + slice) * PERSISTENT_HIDDEN) * view.Batch;
        }

        template <int TILES>
        __device__ __forceinline__ void ownProducts(const RecurrentView& view, int direction, int slice, int parity, const uint32_t (&fragments)[UNIT_TILES][OWN_TILES][4], const __half* staged)
        {
            constexpr int BATCH = TILES * 8;
            const int warp = threadIdx.x >> 5;
            const int group = (threadIdx.x & 31) >> 2;
            const int quad = threadIdx.x & 3;
            float* partial = partialSlot(view, parity, direction, slice);

#pragma unroll
            for(int tile = 0; tile < TILES; ++tile)
            {
                const __half* column = staged + (tile * 8 + group) * OWN_STRIDE + quad * 2;

#pragma unroll
                for(int unitTile = 0; unitTile < UNIT_TILES; ++unitTile)
                {
                    float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
                    for(int k = 0; k < OWN_TILES; ++k) mma16816(accumulator, fragments[unitTile][k], *reinterpret_cast<const uint32_t*>(column + k * 16), *reinterpret_cast<const uint32_t*>(column + k * 16 + 8));

                    float* target = partial + (warp * 32 + unitTile * 16 + group) * BATCH + tile * 8 + quad * 2;
                    __stcg(reinterpret_cast<float2*>(target), make_float2(accumulator[0], accumulator[1]));
                    __stcg(reinterpret_cast<float2*>(target + 8 * BATCH), make_float2(accumulator[2], accumulator[3]));
                }
            }
        }

        template <int TILES>
        __device__ __forceinline__ void gatherProducts(const RecurrentView& view, int direction, int slice, int parity, float* recurrentGradient)
        {
            constexpr int BATCH = TILES * 8;
            constexpr int VECTORS = PERSISTENT_UNITS_PER_BLOCK * BATCH / 4;

#pragma unroll
            for(int pass = 0; pass < (VECTORS + PERSISTENT_THREADS - 1) / PERSISTENT_THREADS; ++pass)
            {
                const int index = static_cast<int>(threadIdx.x) + pass * PERSISTENT_THREADS;

                if(index >= VECTORS) break;

                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
                for(int source = 0; source < PERSISTENT_BLOCKS_PER_DIRECTION; ++source)
                {
                    const float4 value = __ldcg(reinterpret_cast<const float4*>(partialSlot(view, parity, direction, source) + slice * PERSISTENT_UNITS_PER_BLOCK * BATCH) + index);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }

                reinterpret_cast<float4*>(recurrentGradient)[index] = sum;
            }

            __syncthreads();
        }

        template <int TILES>
        __global__ void __launch_bounds__(PERSISTENT_THREADS, 1) persistentBackward(RecurrentView view)
        {
            extern __shared__ float shared[];
            float* recurrentGradient = shared;
            __half* staged = reinterpret_cast<__half*>(shared + TILES * 8 * PERSISTENT_UNITS_PER_BLOCK);
            const int direction = blockIdx.x / PERSISTENT_BLOCKS_PER_DIRECTION;
            const int slice = blockIdx.x % PERSISTENT_BLOCKS_PER_DIRECTION;
            uint32_t fragments[UNIT_TILES][OWN_TILES][4];
            loadOwnFragments(static_cast<const __half*>(view.Recurrent[direction]), slice, fragments);
            float cellGradients[TILES];
            const uint64_t seed = stepSeed(view);

#pragma unroll
            for(int slot = 0; slot < TILES; ++slot) cellGradients[slot] = 0.0f;

            for(int index = threadIdx.x; index < PERSISTENT_UNITS_PER_BLOCK * TILES * 8; index += PERSISTENT_THREADS) recurrentGradient[index] = 0.0f;

            __syncthreads();

            for(int step = 0; step < view.Window; ++step)
            {
                const int time = direction == 0 ? view.Window - 1 - step : step;
                backwardCells<TILES>(view, direction, slice, time, seed, recurrentGradient, cellGradients, staged);

                if(step == view.Window - 1) break;

                ownProducts<TILES>(view, direction, slice, step & 1, fragments, staged);
                directionBarrier(view.Counters + direction, (step + 1) * PERSISTENT_BLOCKS_PER_DIRECTION);
                gatherProducts<TILES>(view, direction, slice, step & 1, recurrentGradient);
            }
        }

        size_t forwardSharedBytes(int batch)
        {
            return static_cast<size_t>(batch) * SHARED_STRIDE * sizeof(__half);
        }

        size_t backwardSharedBytes(int batch)
        {
            return static_cast<size_t>(PERSISTENT_UNITS_PER_BLOCK) * batch * sizeof(float) + static_cast<size_t>(batch) * OWN_STRIDE * sizeof(__half);
        }

        template <typename Kernel>
        void launchCooperative(Kernel kernel, const RecurrentView& view, size_t sharedBytes, cudaStream_t stream, const char* name)
        {
            gpu::ThrowIfFailed(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sharedBytes)), name);
            gpu::ThrowIfFailed(cudaMemsetAsync(view.Counters, 0, 2 * sizeof(int), stream), "clear barrier counters");
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(2 * PERSISTENT_BLOCKS_PER_DIRECTION);
            config.blockDim = dim3(PERSISTENT_THREADS);
            config.dynamicSmemBytes = sharedBytes;
            config.stream = stream;
            cudaLaunchAttribute attribute{};
            attribute.id = cudaLaunchAttributeCooperative;
            attribute.val.cooperative = 1;
            config.attrs = &attribute;
            config.numAttrs = 1;
            gpu::ThrowIfFailed(cudaLaunchKernelEx(&config, kernel, view), name);
        }
    }

    size_t PersistentPartialCount(int batch)
    {
        return static_cast<size_t>(2) * 2 * PERSISTENT_BLOCKS_PER_DIRECTION * PERSISTENT_HIDDEN * batch;
    }

    bool PersistentSupported(int hidden, int batch)
    {
        const int tiles = batch / 8;

        if(hidden != PERSISTENT_HIDDEN || batch % 8 != 0 || (tiles & (tiles - 1)) != 0 || batch > PERSISTENT_MAX_BATCH) return false;

        int device = 0;
        int multiprocessors = 0;
        gpu::ThrowIfFailed(cudaGetDevice(&device), "cudaGetDevice");
        gpu::ThrowIfFailed(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device), "multiprocessor count");
        return multiprocessors >= 2 * PERSISTENT_BLOCKS_PER_DIRECTION;
    }

    void LaunchCellForward(const RecurrentView& view, int step, Precision precision, cudaStream_t stream)
    {
        const int count = 2 * view.HiddenSize * view.Batch;
        const int blocks = (count + CELL_THREADS - 1) / CELL_THREADS;

        if(precision == Precision::Float16) cellForward<__half><<<blocks, CELL_THREADS, 0, stream>>>(view, step);
        else cellForward<float><<<blocks, CELL_THREADS, 0, stream>>>(view, step);

        gpu::ThrowIfLaunchFailed("cellForward");
    }

    void LaunchCellBackward(const RecurrentView& view, int step, Precision precision, cudaStream_t stream)
    {
        const int count = 2 * view.HiddenSize * view.Batch;
        const int blocks = (count + CELL_THREADS - 1) / CELL_THREADS;

        if(precision == Precision::Float16) cellBackward<__half><<<blocks, CELL_THREADS, 0, stream>>>(view, step);
        else cellBackward<float><<<blocks, CELL_THREADS, 0, stream>>>(view, step);

        gpu::ThrowIfLaunchFailed("cellBackward");
    }

    void LaunchPersistentForward(const RecurrentView& view, cudaStream_t stream)
    {
        const size_t bytes = forwardSharedBytes(view.Batch);

        switch(view.Batch / 8)
        {
            case 1: launchCooperative(persistentForward<1>, view, bytes, stream, "persistentForward"); break;
            case 2: launchCooperative(persistentForward<2>, view, bytes, stream, "persistentForward"); break;
            case 4: launchCooperative(persistentForward<4>, view, bytes, stream, "persistentForward"); break;
            case 8: launchCooperative(persistentForward<8>, view, bytes, stream, "persistentForward"); break;
            case 16: launchCooperative(persistentForward<16>, view, bytes, stream, "persistentForward"); break;
            default: throw std::invalid_argument("persistent forward needs a batch of 8, 16, 32, 64 or 128");
        }
    }

    void LaunchPersistentBackward(const RecurrentView& view, cudaStream_t stream)
    {
        const size_t bytes = backwardSharedBytes(view.Batch);

        switch(view.Batch / 8)
        {
            case 1: launchCooperative(persistentBackward<1>, view, bytes, stream, "persistentBackward"); break;
            case 2: launchCooperative(persistentBackward<2>, view, bytes, stream, "persistentBackward"); break;
            case 4: launchCooperative(persistentBackward<4>, view, bytes, stream, "persistentBackward"); break;
            case 8: launchCooperative(persistentBackward<8>, view, bytes, stream, "persistentBackward"); break;
            case 16: launchCooperative(persistentBackward<16>, view, bytes, stream, "persistentBackward"); break;
            default: throw std::invalid_argument("persistent backward needs a batch of 8, 16, 32, 64 or 128");
        }
    }
}
