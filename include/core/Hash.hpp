#pragma once

#include <core/Config.hpp>

#include <cstddef>
#include <cstdint>

namespace osubilstm
{
    constexpr uint64_t Fnv1a64(const char* text, size_t length)
    {
        uint64_t hash = 1469598103934665603ull;

        for(size_t i = 0; i < length; ++i) hash = (hash ^ static_cast<unsigned char>(text[i])) * 1099511628211ull;

        return hash;
    }

    constexpr bool IsValidationSet(const char* setName, size_t length)
    {
        return static_cast<double>(Fnv1a64(setName, length) % 10000) < config::VAL_FRACTION * 10000.0;
    }

    constexpr uint64_t SplitMix64(uint64_t value)
    {
        value += 0x9E3779B97F4A7C15ull;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
        return value ^ (value >> 31);
    }
}
