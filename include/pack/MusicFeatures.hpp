#pragma once

#include <core/PackFormat.hpp>
#include <kernels/Mfcc.hpp>
#include <pack/Statistics.hpp>

#include <vector>

namespace osubilstm::pack
{
    std::vector<MusicFrame> ComputeMusicFrames(const std::vector<kernels::SpectralFrame>& spectral, const std::vector<float>& mfcc, const MfccStatistics& statistics);
}
