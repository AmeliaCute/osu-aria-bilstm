#include <core/Config.hpp>
#include <kernels/Mfcc.hpp>

#include <cmath>
#include <numbers>

namespace osubilstm::kernels
{
    namespace
    {
        constexpr double LOW_BAND_HZ = 200.0;
        constexpr double HIGH_BAND_HZ = 5000.0;

        double hzToMel(double hz)
        {
            return 2595.0 * std::log10(1.0 + hz / 700.0);
        }

        double melToHz(double mel)
        {
            return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
        }
    }

    MfccTables BuildMfccTables()
    {
        MfccTables tables;
        tables.Window.resize(config::FFT_SIZE);
        tables.Dct.resize(config::N_MFCC * config::N_MELS);
        tables.MelEdges.resize(config::N_MELS + 2);

        for(int i = 0; i < config::FFT_SIZE; ++i) tables.Window[i] = 0.54 - 0.46 * std::cos(2.0 * std::numbers::pi * i / (config::FFT_SIZE - 1));

        const double firstScale = std::sqrt(1.0 / config::N_MELS);
        const double otherScale = std::sqrt(2.0 / config::N_MELS);

        for(int k = 0; k < config::N_MFCC; ++k)
        {
            for(int n = 0; n < config::N_MELS; ++n) tables.Dct[k * config::N_MELS + n] = (k == 0 ? firstScale : otherScale) * std::cos(std::numbers::pi * k * (2.0 * n + 1.0) / (2.0 * config::N_MELS));
        }

        const double melLow = hzToMel(config::MEL_F_MIN);
        const double melHigh = hzToMel(config::MEL_F_MAX);

        for(int i = 0; i < config::N_MELS + 2; ++i)
        {
            const double hz = melToHz(melLow + (melHigh - melLow) * i / (config::N_MELS + 1));
            tables.MelEdges[i] = static_cast<int>(std::floor((config::FFT_SIZE + 1) * hz / config::SAMPLE_RATE));
            const int band = i - 1;

            if(band >= 0 && band < config::N_MELS && hz < LOW_BAND_HZ) tables.LowBands = band + 1;
            if(band >= 0 && band < config::N_MELS && hz >= HIGH_BAND_HZ && tables.HighStart == 0) tables.HighStart = band;
        }

        return tables;
    }
}
