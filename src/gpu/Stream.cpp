#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>

namespace osubilstm::gpu
{
    Stream::Stream()
    {
        ThrowIfFailed(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    Stream::~Stream()
    {
        if(handle) cudaStreamDestroy(handle);
    }

    Stream& Stream::operator=(Stream&& other) noexcept
    {
        if(this == &other) return *this;

        if(handle) cudaStreamDestroy(handle);

        handle = std::exchange(other.handle, nullptr);
        return *this;
    }

    void Stream::Synchronize() const
    {
        ThrowIfFailed(cudaStreamSynchronize(handle), "cudaStreamSynchronize");
    }

    Event::Event(bool timing)
    {
        ThrowIfFailed(cudaEventCreateWithFlags(&handle, timing ? cudaEventDefault : cudaEventDisableTiming), "cudaEventCreate");
    }

    Event::~Event()
    {
        if(handle) cudaEventDestroy(handle);
    }

    Event& Event::operator=(Event&& other) noexcept
    {
        if(this == &other) return *this;

        if(handle) cudaEventDestroy(handle);

        handle = std::exchange(other.handle, nullptr);
        return *this;
    }

    void Event::Record(cudaStream_t stream) const
    {
        ThrowIfFailed(cudaEventRecord(handle, stream), "cudaEventRecord");
    }

    void Event::Synchronize() const
    {
        ThrowIfFailed(cudaEventSynchronize(handle), "cudaEventSynchronize");
    }

    float Event::MillisecondsSince(const Event& start) const
    {
        float milliseconds = 0.0f;
        ThrowIfFailed(cudaEventElapsedTime(&milliseconds, start.handle, handle), "cudaEventElapsedTime");
        return milliseconds;
    }

    Graph::~Graph()
    {
        release();
    }

    Graph::Graph(Graph&& other) noexcept : graph(std::exchange(other.graph, nullptr)), executable(std::exchange(other.executable, nullptr)) {}

    Graph& Graph::operator=(Graph&& other) noexcept
    {
        if(this == &other) return *this;

        release();
        graph = std::exchange(other.graph, nullptr);
        executable = std::exchange(other.executable, nullptr);
        return *this;
    }

    void Graph::beginCapture(cudaStream_t stream)
    {
        release();
        ThrowIfFailed(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    }

    void Graph::endCapture(cudaStream_t stream)
    {
        ThrowIfFailed(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        ThrowIfFailed(cudaGraphInstantiate(&executable, graph, 0), "cudaGraphInstantiate");
    }

    void Graph::Launch(cudaStream_t stream) const
    {
        ThrowIfFailed(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
    }

    void Graph::release() noexcept
    {
        if(executable) cudaGraphExecDestroy(executable);
        if(graph) cudaGraphDestroy(graph);

        executable = nullptr;
        graph = nullptr;
    }
}
