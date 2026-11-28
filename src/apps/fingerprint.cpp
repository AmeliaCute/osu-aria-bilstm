#include <osu/Fingerprint.hpp>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace
{
    using namespace osubilstm;

    constexpr int MIN_OBJECTS = 20;
    constexpr double MIN_SCORE = 6.0;
    constexpr double INTACT_SHARE = 0.92;
    constexpr size_t LISTED_TIMES = 10;

    std::string readFile(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);

        if(!file) throw std::runtime_error(std::format("cannot open {}", path.string()));

        std::ostringstream text;
        text << file.rdbuf();
        return text.str();
    }

    osu::FingerprintReport checkFile(const std::filesystem::path& path)
    {
        const osu::Beatmap map = osu::ParseBeatmap(readFile(path));
        const std::string audio = readFile(path.parent_path() / map.AudioFilename);
        return osu::CheckFingerprint(map, osu::AudioKey(std::as_bytes(std::span(audio))));
    }

    const char* verdict(const osu::FingerprintReport& report)
    {
        if(report.Checked < MIN_OBJECTS) return "too few objects to tell";
        if(report.Score < MIN_SCORE) return "no fingerprint found";
        if(report.Marked >= report.Checked * INTACT_SHARE) return "generated, fingerprint intact";

        return "generated in part, or modified after generation";
    }

    void printReport(const char* path, const osu::FingerprintReport& report)
    {
        std::cout << std::format("{}: {} ({}/{} objects marked, score {:.1f}, key {:016x})\n", path, verdict(report), report.Marked, report.Checked, report.Score, report.Key);

        if(report.Checked < MIN_OBJECTS || report.Score < MIN_SCORE || report.UnmarkedTimesMs.empty()) return;

        std::cout << "  unmarked at ms:";

        for(size_t i = 0; i < std::min(LISTED_TIMES, report.UnmarkedTimesMs.size()); ++i) std::cout << ' ' << report.UnmarkedTimesMs[i];

        std::cout << (report.UnmarkedTimesMs.size() > LISTED_TIMES ? " ...\n" : "\n");
    }
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::cerr << "fingerprint <map.osu>...\n";
        return 2;
    }

    int status = 0;

    for(int i = 1; i < argc; ++i)
    {
        try
        {
            printReport(argv[i], checkFile(argv[i]));
        }
        catch(const std::exception& error)
        {
            std::cerr << std::format("fingerprint: {}: {}\n", argv[i], error.what());
            status = 1;
        }
    }

    return status;
}
