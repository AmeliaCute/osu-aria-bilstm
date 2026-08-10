#include <train/Trainer.hpp>

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <format>
#include <iostream>
#include <string_view>

namespace
{
    using namespace osubilstm;

    constexpr std::string_view USAGE = "train --pack <pack dir> --run <run dir> [--rhythm-epochs N] [--epochs N] [--batch N] [--window N] [--lr X] [--rhythm-lr X] [--weight-decay X] [--clip X] [--warmup N] [--init <checkpoint>] [--validation-windows N] [--log-every N] [--save-minutes N] [--patience N] [--max-diffs N] [--seed N] [--no-style-balance] [--residency auto|device|host|stream]\n";

    std::atomic<bool> stopRequested{false};

    void requestStop(int)
    {
        if(stopRequested.exchange(true)) std::_Exit(130);
    }

    bool parseResidency(std::string_view text, data::Residency& residency)
    {
        if(text == "auto") residency = data::Residency::Automatic;
        else if(text == "device") residency = data::Residency::Device;
        else if(text == "host") residency = data::Residency::PinnedHost;
        else if(text == "stream") residency = data::Residency::Streamed;
        else return false;

        return true;
    }

    bool parseArguments(int argc, char** argv, train::TrainOptions& options)
    {
        for(int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];
            const bool hasValue = i + 1 < argc;

            if(argument == "--pack" && hasValue) options.PackDirectory = argv[++i];
            else if(argument == "--run" && hasValue) options.RunDirectory = argv[++i];
            else if(argument == "--rhythm-epochs" && hasValue) options.RhythmEpochs = std::stoi(argv[++i]);
            else if(argument == "--epochs" && hasValue) options.FullEpochs = std::stoi(argv[++i]);
            else if(argument == "--batch" && hasValue) options.Batch = std::stoi(argv[++i]);
            else if(argument == "--window" && hasValue) options.Window = std::stoi(argv[++i]);
            else if(argument == "--lr" && hasValue) options.FullLearningRate = std::stof(argv[++i]);
            else if(argument == "--rhythm-lr" && hasValue) options.RhythmLearningRate = std::stof(argv[++i]);
            else if(argument == "--weight-decay" && hasValue) options.WeightDecay = std::stof(argv[++i]);
            else if(argument == "--clip" && hasValue) options.ClipNorm = std::stof(argv[++i]);
            else if(argument == "--warmup" && hasValue) options.WarmupSteps = std::max(1, std::stoi(argv[++i]));
            else if(argument == "--init" && hasValue) options.InitCheckpoint = argv[++i];
            else if(argument == "--validation-windows" && hasValue) options.ValidationWindows = std::stoi(argv[++i]);
            else if(argument == "--log-every" && hasValue) options.LogEvery = std::max(1, std::stoi(argv[++i]));
            else if(argument == "--save-minutes" && hasValue) options.SaveMinutes = std::stoi(argv[++i]);
            else if(argument == "--patience" && hasValue) options.Patience = std::stoi(argv[++i]);
            else if(argument == "--max-diffs" && hasValue) options.MaxDiffs = std::stoi(argv[++i]);
            else if(argument == "--seed" && hasValue) options.Seed = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if(argument == "--no-style-balance") options.BalanceStyle = false;
            else if(argument == "--residency" && hasValue && parseResidency(argv[i + 1], options.Placement)) ++i;
            else return false;
        }

        return !options.PackDirectory.empty() && !options.RunDirectory.empty() && options.Batch % 8 == 0 && options.Batch > 0 && options.Batch <= 128;
    }
}

int main(int argc, char** argv)
{
    train::TrainOptions options;

    if(!parseArguments(argc, argv, options))
    {
        std::cerr << USAGE;
        return 2;
    }

    std::signal(SIGINT, requestStop);
    std::signal(SIGTERM, requestStop);

    try
    {
        const train::RunOutcome outcome = train::RunTraining(options, stopRequested);
        return outcome == train::RunOutcome::Finished ? 0 : 130;
    }
    catch(const std::exception& error)
    {
        std::cerr << std::format("train: {}\n", error.what());
        return 1;
    }
}
