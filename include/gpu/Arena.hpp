#pragma once

#include <gpu/DeviceBuffer.hpp>

#include <cstddef>
#include <stdexcept>

namespace osubilstm::gpu
{
    inline constexpr size_t ARENA_ALIGNMENT = 256;

    constexpr size_t AlignBytes(size_t bytes)
    {
        return (bytes + ARENA_ALIGNMENT - 1) / ARENA_ALIGNMENT * ARENA_ALIGNMENT;
    }

    class ArenaSizer
    {
        public:
        template <typename T>
        T* Take(size_t count)
        {
            bytes += AlignBytes(count * sizeof(T));
            return nullptr;
        }

        size_t Bytes() const { return bytes; }

        private:
        size_t bytes = 0;
    };

    class Arena
    {
        public:
        Arena() = default;

        explicit Arena(size_t capacityBytes) : storage(capacityBytes) {}

        template <typename T>
        T* Take(size_t count)
        {
            const size_t bytes = AlignBytes(count * sizeof(T));

            if(used + bytes > storage.Size()) throw std::length_error("device arena exhausted");

            T* pointer = reinterpret_cast<T*>(storage.Data() + used);
            used += bytes;
            return pointer;
        }

        size_t Used() const { return used; }

        size_t Capacity() const { return storage.Size(); }

        private:
        DeviceBuffer<unsigned char> storage;
        size_t used = 0;
    };
}
