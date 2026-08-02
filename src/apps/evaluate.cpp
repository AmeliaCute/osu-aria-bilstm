#include <train/Evaluator.hpp>

#include <exception>
#include <format>
#include <iostream>
#include <string_view>

namespace
{
    using namespace osubilstm;

    constexpr std::string_view USAGE = "evaluate --pack <pack dir> --checkpoint <file> [--split train|validation] [--windows N] [--epoch N] [--batch N] [--window N] [--augment] [--timing-hidden] [--draft] [--seed N] [--residency auto|device|host|stream]\n";

    bool parseArguments(int argc, char** argv, train::EvaluationOptions& options)
    {
        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];
            const bool hasValue = i + 1 < argc;

            if(argument == "--pack" && hasValue) options.PackDirectory = argv[++i];
            else if(argument == "--checkpoint" && hasValue) options.CheckpointPath = argv[++i];
            else if(argument == "--split" && hasValue) options.Part = std::string_view(argv[++i]) == "train" ? data::Split::Train : data::Split::Validation;
            else if(argument == "--windows" && hasValue) options.Windows = std::stoi(argv[++i]);
            else if(argument == "--epoch" && hasValue) options.Epoch = std::stoi(argv[++i]);
            else if(argument == "--batch" && hasValue) options.Batch = std::stoi(argv[++i]);
            else if(argument == "--window" && hasValue) options.Window = std::stoi(argv[++i]);
            else if(argument == "--augment") options.Augment = true;
            else if(argument == "--timing-hidden") options.TimingHidden = true;
            else if(argument == "--draft") options.Draft = true;
            else if(argument == "--seed" && hasValue) options.Seed = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if(argument == "--residency" && hasValue)
            {
                const std::string_view value = argv[++i];
                options.Placement = value == "device" ? data::Residency::Device : (value == "host" ? data::Residency::PinnedHost : (value == "stream" ? data::Residency::Streamed : data::Residency::Automatic));
            }
            else return false;
        }

        return !options.PackDirectory.empty() && !options.CheckpointPath.empty();
    }
}

int main(int argc, char** argv)
{
    train::EvaluationOptions options;

    if(!parseArguments(argc, argv, options))
    {
        std::cerr << USAGE;
        return 2;
    }

    try
    {
        const train::ValidationResult result = train::Evaluate(options);
        std::cout << std::format("{}  loss {:.4f}\n", train::FormatValidation(train::Stage::Full, result), result.Loss);
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << std::format("evaluate: {}\n", error.what());
        return 1;
    }
}
