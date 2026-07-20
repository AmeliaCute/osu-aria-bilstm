#include <tests/SyntheticPack.hpp>
#include <train/Checkpoint.hpp>
#include <train/Trainer.hpp>

#include <fstream>
#include <iostream>
#include <iterator>

namespace
{
    using namespace osubilstm;
    constexpr int TRAIN_SETS = 12;
    constexpr int VALIDATION_SETS = 2;

    train::TrainOptions smallRun(const std::filesystem::path& pack, const std::filesystem::path& run)
    {
        train::TrainOptions options;
        options.PackDirectory = pack;
        options.RunDirectory = run;
        options.RhythmEpochs = 1;
        options.FullEpochs = 2;
        options.Batch = 8;
        options.Window = 256;
        options.ValidationWindows = 16;
        options.LogEvery = 20;
        options.Placement = data::Residency::Streamed;
        return options;
    }

    size_t logLines(const std::filesystem::path& run)
    {
        std::ifstream file(run / "train.log");
        return static_cast<size_t>(std::count(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>(), '\n'));
    }
}

int main()
{
    tests::Checker checker;
    const std::filesystem::path pack = tests::WriteSyntheticPack("osubilstm_training_run_pack", TRAIN_SETS, VALIDATION_SETS);
    const std::filesystem::path straight = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_training_run_straight";
    const std::filesystem::path resumed = std::filesystem::path(tests::ScratchDirectory()) / "osubilstm_training_run_resumed";
    std::filesystem::remove_all(straight);
    std::filesystem::remove_all(resumed);
    const std::atomic<bool> running{false};
    const std::atomic<bool> stopped{true};

    checker.Expect(train::RunTraining(smallRun(pack, straight), running) == train::RunOutcome::Finished, "a two-stage run finishes");
    checker.Expect(logLines(straight) == 3, "one validation line per epoch");

    for(const char* file : {"rhythm_best.ckpt", "rhythm_last.ckpt", "full_best.ckpt", "full_last.ckpt"}) checker.Expect(std::filesystem::exists(straight / file), std::string("checkpoint ") + file);

    const train::Checkpoint finished = train::LoadCheckpoint(straight / "full_last.ckpt");
    checker.Expect(finished.State.Finished == 1 && finished.State.Epoch == 2 && finished.Shape.OutputRows == config::OUT_FULL_SIZE, "full stage checkpoint records completion");
    checker.Expect(finished.Scalars.AdamStep > finished.Scalars.Step * 9 / 10, "almost every full step applied");
    checker.Expect(train::RunTraining(smallRun(pack, straight), running) == train::RunOutcome::Finished, "a finished run is not trained again");

    checker.Expect(train::RunTraining(smallRun(pack, resumed), stopped) == train::RunOutcome::Interrupted, "a stop request interrupts the run");
    checker.Expect(std::filesystem::exists(resumed / "rhythm_last.ckpt") && !std::filesystem::exists(resumed / "full_last.ckpt"), "the interrupted stage is saved");
    checker.Expect(train::RunTraining(smallRun(pack, resumed), running) == train::RunOutcome::Finished, "the interrupted run resumes and finishes");
    const train::Checkpoint resumedEnd = train::LoadCheckpoint(resumed / "full_last.ckpt");
    checker.Expect(resumedEnd.Scalars.Step == finished.Scalars.Step, "the resumed run trains the same number of steps");
    std::cout << "full stage steps " << finished.Scalars.Step << ", resumed run " << resumedEnd.Scalars.Step << "\n";

    std::filesystem::remove_all(pack);
    std::filesystem::remove_all(straight);
    std::filesystem::remove_all(resumed);
    return checker.Finish("training run");
}
