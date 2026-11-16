#include <osu/Beatmap.hpp>
#include <pack/MapDescriptors.hpp>
#include <pack/NoteEncoder.hpp>

#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>

namespace
{
    using namespace osubilstm;

    constexpr int TAIL_FRAMES = 1024;

    std::string readText(const char* path)
    {
        std::ifstream file(path, std::ios::binary);

        if(!file) throw std::runtime_error(std::format("cannot open {}", path));

        std::ostringstream text;
        text << file.rdbuf();
        return text.str();
    }

    int frameCountOf(const osu::Beatmap& map)
    {
        int lastMs = 0;

        for(const osu::HitObject& object : map.HitObjects) lastMs = std::max({lastMs, object.TimeMs, object.EndTimeMs});

        return pack::MsToFrame(lastMs) + TAIL_FRAMES;
    }
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::cerr << "describe <map.osu>...\n";
        return 2;
    }

    try
    {
        std::cout << "map";

        for(int k = 0; k < config::N_DESCRIPTORS; ++k) std::cout << '\t' << pack::DescriptorName(k);

        std::cout << '\n';

        for(int i = 1; i < argc; ++i)
        {
            const osu::Beatmap map = osu::ParseBeatmap(readText(argv[i]));
            const pack::EncodedDiff diff = pack::EncodeDiff(map, frameCountOf(map));
            std::cout << argv[i];

            for(int k = 0; k < config::N_DESCRIPTORS; ++k) std::cout << std::format("\t{:.3f}", pack::DescriptorValue(diff.Info, k));

            std::cout << '\n';
        }
    }
    catch(const std::exception& error)
    {
        std::cerr << "describe: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
