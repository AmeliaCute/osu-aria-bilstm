#include <pack/PackBuilder.hpp>

#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <string_view>

namespace
{
    constexpr std::string_view USAGE = "pack_build --input <dir> [--input <dir>...] --output <dir> [--workers N] [--gpu-engines N] [--stats-from stats.json] [--stats-sets N] [--limit N] [--only list.txt]\n";

    std::vector<std::string> readList(const std::filesystem::path& path)
    {
        std::ifstream file(path);
        std::vector<std::string> names;

        for(std::string line; std::getline(file, line);)
            if(!line.empty()) names.push_back(line);

        return names;
    }

    bool parseArguments(int argc, char** argv, osubilstm::pack::BuildOptions& options)
    {
        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];
            const bool hasValue = i + 1 < argc;

            if(argument == "--input" && hasValue) options.Inputs.emplace_back(argv[++i]);
            else if(argument == "--output" && hasValue) options.Output = argv[++i];
            else if(argument == "--workers" && hasValue) options.Workers = std::stoi(argv[++i]);
            else if(argument == "--gpu-engines" && hasValue) options.GpuEngines = std::stoi(argv[++i]);
            else if(argument == "--stats-from" && hasValue) options.StatisticsFrom = argv[++i];
            else if(argument == "--stats-sets" && hasValue) options.StatisticsSets = std::stoi(argv[++i]);
            else if(argument == "--limit" && hasValue) options.Limit = std::stoi(argv[++i]);
            else if(argument == "--only" && hasValue) options.OnlySets = readList(argv[++i]);
            else return false;
        }

        return !options.Inputs.empty() && !options.Output.empty();
    }

    void printReport(const osubilstm::pack::BuildReport& report)
    {
        const auto& index = report.Summary.Index;
        const auto& header = report.Summary.Pack;
        std::cout << std::format("\nsets {} packed / {} found, {} failed, {} diffs ({} dropped: other audio file)\n", report.PackedSets, report.FoundSets, report.Failures.size(), index.DiffCount, report.DroppedDiffs);
        std::cout << std::format("frames {}  events {}  geometry {}  timing {}\n", index.TotalFrames, index.EventCount, index.GeometryCount, index.TimingCount);
        std::cout << std::format("mfcc {:.3f} GB  events {:.1f} MB  geometry {:.1f} MB  timing {:.1f} MB  index {:.2f} MB  pack total {:.3f} GB\n", header.MfccBytes / 1e9, header.EventsBytes / 1e6, header.GeometryBytes / 1e6, header.TimingBytes / 1e6, report.Summary.IndexBytes / 1e6, report.Summary.PackBytes / 1e9);
        std::cout << std::format("int8 clip fraction {:.3e}  quantisation rms {:.4f} sigma  time {:.1f} s\n", index.ClipFraction, index.QuantizationRms, report.Seconds);

        for(const std::string& failure : report.Failures) std::cout << "failed: " << failure << '\n';
    }
}

int main(int argc, char** argv)
{
    osubilstm::pack::BuildOptions options;

    if(!parseArguments(argc, argv, options))
    {
        std::cerr << USAGE;
        return 1;
    }

    try
    {
        const auto progress = [](size_t done, size_t total, const std::string& stage)
        {
            std::cout << std::format("\r[{}] {}/{}", stage, done, total) << std::flush;
        };
        printReport(osubilstm::pack::BuildPack(options, progress));
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << "\npack_build failed: " << error.what() << '\n';
        return 1;
    }
}
