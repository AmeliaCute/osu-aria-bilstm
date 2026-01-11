#pragma once

#include <cstddef>
#include <utility>

namespace osubilstm::gpu
{
    void* AllocateDevice(size_t bytes);
    void FreeDevice(void* pointer) noexcept;
    void* AllocatePinned(size_t bytes, bool mapped);
    void FreePinned(void* pointer) noexcept;
    void* MappedDevicePointer(void* hostPointer);

    template <typename T>
    class DeviceBuffer
    {
        public:
        DeviceBuffer() = default;

        explicit DeviceBuffer(size_t count) : data(static_cast<T*>(AllocateDevice(count * sizeof(T)))), count(count) {}

        ~DeviceBuffer() { FreeDevice(data); }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& other) noexcept : data(std::exchange(other.data, nullptr)), count(std::exchange(other.count, 0)) {}

        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
        {
            if(this == &other) return *this;

            FreeDevice(data);
            data = std::exchange(other.data, nullptr);
            count = std::exchange(other.count, 0);
            return *this;
        }

        T* Data() const { return data; }

        size_t Size() const { return count; }

        size_t Bytes() const { return count * sizeof(T); }

        private:
        T* data = nullptr;
        size_t count = 0;
    };

    template <typename T>
    class PinnedBuffer
    {
        public:
        PinnedBuffer() = default;

        explicit PinnedBuffer(size_t count, bool mapped = false) : data(static_cast<T*>(AllocatePinned(count * sizeof(T), mapped))), count(count), mapped(mapped) {}

        ~PinnedBuffer() { FreePinned(data); }

        PinnedBuffer(const PinnedBuffer&) = delete;
        PinnedBuffer& operator=(const PinnedBuffer&) = delete;

        PinnedBuffer(PinnedBuffer&& other) noexcept : data(std::exchange(other.data, nullptr)), count(std::exchange(other.count, 0)), mapped(std::exchange(other.mapped, false)) {}

        PinnedBuffer& operator=(PinnedBuffer&& other) noexcept
        {
            if(this == &other) return *this;

            FreePinned(data);
            data = std::exchange(other.data, nullptr);
            count = std::exchange(other.count, 0);
            mapped = std::exchange(other.mapped, false);
            return *this;
        }

        T* Data() const { return data; }

        T* DeviceView() const { return static_cast<T*>(MappedDevicePointer(data)); }

        size_t Size() const { return count; }

        size_t Bytes() const { return count * sizeof(T); }

        T& operator[](size_t index) const { return data[index]; }

        private:
        T* data = nullptr;
        size_t count = 0;
        bool mapped = false;
    };
}
