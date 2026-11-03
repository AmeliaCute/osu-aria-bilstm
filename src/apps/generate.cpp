#include <algorithm>
#include <exception>
#include <format>
#include <infer/Generator.hpp>
#include <iostream>
#include <string_view>
#include <vector>

namespace
{
    using namespace osubilstm;

    constexpr std::string_view USAGE = "generate --audio <song.mp3|ogg|wav> --checkpoint <full_best.ckpt> --stars X [--output <dir>] [--pack <pack dir>] [--title T] [--artist A] [--creator C] [--version V] [--bpm X] [--offset MS] [--cs X] [--ar X] [--od X] [--hp X] [--slider-multiplier X] [--density X] [--sliders 0..1] [--triplets 0..1] [--streams 0..1] [--spacing PX] [--tags 'tech,slider tech'] [--describe 'sv spread=0.6,jumps=0.4'] [--creativity 0..1] [--review-rounds N] [--candidates N] [--batch N] [--seed N] [--no-osz]\n";

    std::vector<std::string> splitList(const std::string& text)
    {
        std::vector<std::string> items;
        size_t start = 0;

        while(start <= text.size())
        {
            const size_t comma = std::min(text.find(',', start), text.size());
            std::string item = text.substr(start, comma - start);
            item.erase(0, item.find_first_not_of(' '));
            item.erase(item.find_last_not_of(' ') + 1);

            if(!item.empty()) items.push_back(item);

            start = comma + 1;
        }

        return items;
    }

    bool parseDescriptors(const std::string& text, infer::GenerateOptions& options)
    {
        for(const std::string& item : splitList(text))
        {
            const size_t equals = item.find('=');

            if(equals == std::string::npos) return false;

            std::string name = item.substr(0, equals);
            name.erase(name.find_last_not_of(' ') + 1);
            options.Descriptors[name] = std::clamp(std::stod(item.substr(equals + 1)), 0.0, 1.0);
        }

        return true;
    }

    bool parseValue(std::string_view argument, int argc, char** argv, int& i, infer::GenerateOptions& options)
    {
        if(i + 1 >= argc) return false;

        const std::string value = argv[++i];

        if(argument == "--audio") options.AudioPath = value;
        else if(argument == "--checkpoint") options.CheckpointPath = value;
        else if(argument == "--stars") options.Stars = std::stod(value);
        else if(argument == "--output") options.OutputDirectory = value;
        else if(argument == "--pack") options.PackDirectory = value;
        else if(argument == "--title") options.Title = value;
        else if(argument == "--artist") options.Artist = value;
        else if(argument == "--creator") options.Creator = value;
        else if(argument == "--version") options.Version = value;
        else if(argument == "--bpm") options.Bpm = std::stod(value);
        else if(argument == "--offset") options.OffsetMs = std::stod(value);
        else if(argument == "--cs") options.CircleSize = std::stod(value);
        else if(argument == "--ar") options.ApproachRate = std::stod(value);
        else if(argument == "--od") options.OverallDifficulty = std::stod(value);
        else if(argument == "--hp") options.HpDrainRate = std::stod(value);
        else if(argument == "--slider-multiplier") options.SliderMultiplier = std::stod(value);
        else if(argument == "--density") options.Density = std::stod(value);
        else if(argument == "--sliders") options.SliderShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--triplets") options.TripletShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--streams") options.StreamShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--spacing") options.SpacingPx = std::max(0.0, std::stod(value));
        else if(argument == "--tags") options.Tags = splitList(value);
        else if(argument == "--describe") return parseDescriptors(value, options);
        else if(argument == "--creativity") options.Creativity = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--review-rounds") options.ReviewRounds = std::max(0, std::stoi(value));
        else if(argument == "--candidates") options.Candidates = std::max(1, std::stoi(value));
        else if(argument == "--batch") options.Batch = std::stoi(value);
        else if(argument == "--seed") options.Seed = static_cast<uint32_t>(std::stoul(value));
        else return false;

        return true;
    }

    bool parseArguments(int argc, char** argv, infer::GenerateOptions& options)
    {
        options.PackDirectory = "/mnt/Fat SSD/Osu-BiLSTM/dataset/pack";
        options.OutputDirectory = "generated";

        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];

            if(argument == "--no-osz") options.WriteOsz = false;
            else if(!parseValue(argument, argc, argv, i, options)) return false;
        }

        return !options.AudioPath.empty() && !options.CheckpointPath.empty() && options.Stars > 0.0 && (options.Batch == 8 || options.Batch == 16 || options.Batch == 32 || options.Batch == 64);
    }
}

int main(int argc, char** argv)
{
    infer::GenerateOptions options;

    if(!parseArguments(argc, argv, options))
    {
        std::cerr << USAGE;
        return 2;
    }

    try
    {
        const infer::GenerateReport report = infer::Generate(options, [](const std::string& line) { std::cout << line << '\n'
                                                                                                              << std::flush; });
        std::cout << std::format("[done] {} circles, {} sliders, {} spinners ({:.2f} notes/beat), review: {} weak segments rewritten, {} repeated patterns reused ({} segments read)\n", report.Circles, report.Sliders, report.Spinners, report.Density, report.ImprovedSpans, report.ReusedPatterns, report.ReviewedSpans);
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << std::format("generate: {}\n", error.what());
        return 1;
    }
}
