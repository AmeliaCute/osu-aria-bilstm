#include <osu/Beatmap.hpp>

#include <algorithm>
#include <exception>
#include <format>
#include <fstream>
#include <infer/Generator.hpp>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{
    using namespace osubilstm;

    constexpr std::string_view USAGE = R"(generate --audio <song.mp3|ogg|wav> --checkpoint <full_best.ckpt> --stars X [options]

style of the whole map:
  --tags 'complex sv=1.0, tech=40%, jumps'   tag strength 0..1 (or %), a bare tag means 1.0
  --describe 'sv spread=0.6, jumps=0.4'      map descriptors 0..1
  --density X --sliders 0..1 --triplets 0..1 --streams 0..1 --spacing PX --creativity 0..1

segments (repeatable, the later one wins where two overlap):
  --segment '1:00-1:20; strong; tags=complex sv=1, jumps=0.5; describe=spacing=0.7; density=2.5; stars=6; creativity=0.8; kiai=on'
      times: 83500 (ms), 83500ms, 83.5s, 1:23.5, 01:23:500 (osu! editor)
      intensity: calm, soft, normal, strong, intense, peak or 0..1; scales density, spacing, jumps and the music
                 energy the model hears; intense/peak turn kiai on and calm turns it off unless kiai= is given
  --plan plan.json            the same as JSON: {"tags":{...}, "describe":{...}, "segments":[...], "regenerate":[...]}

edit an existing map (notes outside the rewritten ranges are kept and used as context):
  --from map.osu              the audio defaults to the map's AudioFilename next to it
  --regenerate '1:00-1:20,2:00-2:10'
  --continue-from 1:12.300    rewrite what follows an edited note: to the end of its segment, else --bars N (4)
  --keep-rhythm               keep the note times, only place the notes again
  without --regenerate or --continue-from, every --segment range is rewritten

other: [--output <dir>] [--pack <pack dir>] [--title T] [--artist A] [--creator C] [--version V] [--bpm X] [--offset MS]
       [--cs X] [--ar X] [--od X] [--hp X] [--slider-multiplier X] [--review-rounds N] [--placement-rounds 1-4] [--candidates N] [--batch 8|16|32|64]
       [--seed N] [--no-osz]
)";

    void mergeInto(infer::WeightMap& target, const infer::WeightMap& source)
    {
        for(const auto& [name, value] : source) target[name] = value;
    }

    void applyPlan(const infer::Plan& plan, infer::GenerateOptions& options)
    {
        mergeInto(options.Tags, plan.Tags);
        mergeInto(options.Descriptors, plan.Descriptors);
        options.Segments.insert(options.Segments.end(), plan.Segments.begin(), plan.Segments.end());
        options.Regenerate.insert(options.Regenerate.end(), plan.Regenerate.begin(), plan.Regenerate.end());
    }

    bool parseStyle(std::string_view argument, const std::string& value, infer::GenerateOptions& options)
    {
        if(argument == "--density") options.Density = std::stod(value);
        else if(argument == "--sliders") options.SliderShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--triplets") options.TripletShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--streams") options.StreamShare = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--spacing") options.SpacingPx = std::max(0.0, std::stod(value));
        else if(argument == "--creativity") options.Creativity = std::clamp(std::stod(value), 0.0, 1.0);
        else if(argument == "--tags") mergeInto(options.Tags, infer::ParseTags(value));
        else if(argument == "--describe") mergeInto(options.Descriptors, infer::ParseDescriptors(value));
        else if(argument == "--segment") options.Segments.push_back(infer::ParseSegment(value));
        else if(argument == "--plan") applyPlan(infer::LoadPlan(value), options);
        else if(argument == "--from") options.EditPath = value;
        else if(argument == "--regenerate") std::ranges::copy(infer::ParseTimeRanges(value), std::back_inserter(options.Regenerate));
        else if(argument == "--continue-from") options.ContinueFromMs = infer::ParseTimecode(value);
        else if(argument == "--bars") options.ContinueBars = std::max(1, std::stoi(value));
        else return false;

        return true;
    }

    bool parseValue(std::string_view argument, int argc, char** argv, int& i, infer::GenerateOptions& options)
    {
        if(i + 1 >= argc) return false;

        const std::string value = argv[++i];

        if(parseStyle(argument, value, options)) return true;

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
        else if(argument == "--review-rounds") options.ReviewRounds = std::max(0, std::stoi(value));
        else if(argument == "--placement-rounds") options.PlacementRounds = std::max(1, std::stoi(value));
        else if(argument == "--candidates") options.Candidates = std::max(1, std::stoi(value));
        else if(argument == "--batch") options.Batch = std::stoi(value);
        else if(argument == "--seed") options.Seed = static_cast<uint32_t>(std::stoul(value));
        else return false;

        return true;
    }

    std::filesystem::path audioNextTo(const std::filesystem::path& mapPath)
    {
        std::ifstream file(mapPath, std::ios::binary);

        if(!file) throw std::runtime_error(std::format("cannot open {}", mapPath.string()));

        std::ostringstream text;
        text << file.rdbuf();
        const osu::Beatmap map = osu::ParseBeatmap(text.str());

        if(map.AudioFilename.empty()) throw std::runtime_error(std::format("{} names no audio file, pass --audio", mapPath.string()));

        return mapPath.parent_path() / map.AudioFilename;
    }

    bool parseArguments(int argc, char** argv, infer::GenerateOptions& options)
    {
        options.PackDirectory = "/mnt/Fat SSD/Osu-BiLSTM/dataset-v3/pack";
        options.OutputDirectory = "generated";

        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];

            if(argument == "--no-osz") options.WriteOsz = false;
            else if(argument == "--keep-rhythm") options.KeepRhythm = true;
            else if(!parseValue(argument, argc, argv, i, options)) throw std::invalid_argument(std::format("unknown or incomplete option '{}'", argument));
        }

        if(!options.EditPath && (options.KeepRhythm || options.ContinueFromMs || !options.Regenerate.empty())) throw std::invalid_argument("--regenerate, --continue-from and --keep-rhythm need --from <map.osu>");
        if(options.AudioPath.empty() && options.EditPath) options.AudioPath = audioNextTo(*options.EditPath);

        return !options.AudioPath.empty() && !options.CheckpointPath.empty() && options.Stars > 0.0 && (options.Batch == 8 || options.Batch == 16 || options.Batch == 32 || options.Batch == 64);
    }
}

int main(int argc, char** argv)
{
    infer::GenerateOptions options;

    try
    {
        if(!parseArguments(argc, argv, options))
        {
            std::cerr << USAGE;
            return 2;
        }
    }
    catch(const std::exception& error)
    {
        std::cerr << std::format("generate: {}\n\n{}", error.what(), USAGE);
        return 2;
    }

    try
    {
        const infer::GenerateReport report = infer::Generate(options, [](const std::string& line) { std::cout << line << '\n'
                                                                                                              << std::flush; });
        std::cout << std::format("[done] {} circles, {} sliders, {} spinners{}, review: {} weak segments rewritten, {} repeated patterns reused ({} segments read)\n", report.Circles, report.Sliders, report.Spinners, report.Density > 0.0 ? std::format(" ({:.2f} notes/beat)", report.Density) : "", report.ImprovedSpans, report.ReusedPatterns, report.ReviewedSpans);
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << std::format("generate: {}\n", error.what());
        return 1;
    }
}
