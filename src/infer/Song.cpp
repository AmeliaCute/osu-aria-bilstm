#include <audio/AudioDecoder.hpp>
#include <core/Config.hpp>
#include <kernels/Mfcc.hpp>
#include <pack/MusicFeatures.hpp>

#include <fstream>
#include <infer/Song.hpp>
#include <stdexcept>

namespace osubilstm::infer
{
    namespace
    {
        std::vector<std::byte> readFile(const std::filesystem::path& path)
        {
            std::ifstream file(path, std::ios::binary);

            if(!file) throw std::runtime_error("cannot open " + path.string());

            const auto size = static_cast<size_t>(std::filesystem::file_size(path));
            std::vector<std::byte> bytes(size);
            file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
            return bytes;
        }
    }

    double Song::DurationMs() const
    {
        return Frames * config::FRAME_DT_MS;
    }

    Song LoadSong(const std::filesystem::path& audioPath, const pack::MfccStatistics& statistics)
    {
        Song song;
        song.AudioPath = audioPath;
        song.AudioBytes = readFile(audioPath);
        audio::QuietLogs();
        const std::vector<float> samples = audio::DecodeMono(song.AudioBytes, audioPath.filename().string(), config::SAMPLE_RATE);
        song.Frames = kernels::MfccEngine::FrameCount(samples.size());

        if(song.Frames < config::WINDOW_SIZE / 4) throw std::runtime_error("audio too short: " + audioPath.string());

        kernels::MfccEngine engine;
        const kernels::AudioFeatures features = engine.Compute(samples);
        song.Mfcc.resize(features.Mfcc.size());
        pack::QuantizationTally tally;
        pack::Quantize(features.Mfcc, statistics, song.Mfcc, tally);
        song.Music = pack::ComputeMusicFrames(features.Spectral, features.Mfcc, statistics);
        return song;
    }
}
