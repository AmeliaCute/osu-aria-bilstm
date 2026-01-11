#pragma once

#include <cuda_runtime.h>

#include <utility>

namespace osubilstm::gpu
{
    class Stream
    {
        public:
        Stream();
        ~Stream();
        Stream(const Stream&) = delete;
        Stream& operator=(const Stream&) = delete;

        Stream(Stream&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}

        Stream& operator=(Stream&& other) noexcept;

        cudaStream_t Get() const { return handle; }

        void Synchronize() const;

        private:
        cudaStream_t handle = nullptr;
    };

    class Event
    {
        public:
        explicit Event(bool timing = false);
        ~Event();
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;

        Event(Event&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}

        Event& operator=(Event&& other) noexcept;

        cudaEvent_t Get() const { return handle; }

        void Record(cudaStream_t stream) const;
        void Synchronize() const;
        float MillisecondsSince(const Event& start) const;

        private:
        cudaEvent_t handle = nullptr;
    };

    class Graph
    {
        public:
        Graph() = default;
        ~Graph();
        Graph(const Graph&) = delete;
        Graph& operator=(const Graph&) = delete;
        Graph(Graph&& other) noexcept;
        Graph& operator=(Graph&& other) noexcept;

        template <typename Recorder>
        void Capture(cudaStream_t stream, Recorder&& recorder)
        {
            beginCapture(stream);
            std::forward<Recorder>(recorder)();
            endCapture(stream);
        }

        void Launch(cudaStream_t stream) const;

        bool Ready() const { return executable != nullptr; }

        private:
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;

        void beginCapture(cudaStream_t stream);
        void endCapture(cudaStream_t stream);
        void release() noexcept;
    };
}
