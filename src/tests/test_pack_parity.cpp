#include <core/Config.hpp>
#include <kernels/HostMath.hpp>
#include <pack/PackBuilder.hpp>
#include <pack/PackReader.hpp>
#include <pack/SetLoader.hpp>
#include <tests/PackFixture.hpp>
#include <tests/ReferenceData.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

namespace
{
    namespace fs = std::filesystem;
    using osubilstm::config::N_COND;
    using osubilstm::config::N_MFCC;
    using osubilstm::config::STORED_INPUT_SIZE;

    using osubilstm::tests::ReferenceDiff;
    using osubilstm::tests::ReferenceMatrix;
    using osubilstm::tests::ReferenceNote;

    struct Tally
    {
        double MaxError = 0.0;
        double SumError = 0.0;
        double SumSquared = 0.0;
        size_t Count = 0;

        void Add(double error)
        {
            MaxError = std::max(MaxError, std::abs(error));
            SumError += std::abs(error);
            SumSquared += error * error;
            ++Count;
        }

        double Mean() const { return Count ? SumError / Count : 0.0; }

        double Rms() const { return Count ? std::sqrt(SumSquared / Count) : 0.0; }
    };

    void compareNotes(const osubilstm::pack::PackReader& pack, const osubilstm::pack::DiffRecord& diff, const ReferenceDiff& reference, osubilstm::tests::Checker& checker, Tally& positions, size_t& fieldMismatches)
    {
        const auto events = pack.Events();
        const auto geometry = pack.Geometry();

        for(uint32_t i = 0; i < diff.EventCount; ++i)
        {
            const osubilstm::pack::NoteEvent& event = events[diff.FirstEvent + i];
            const osubilstm::pack::SliderGeometry* slider = event.GeometrySlot == osubilstm::pack::NO_GEOMETRY ? nullptr : &geometry[diff.FirstGeometry + event.GeometrySlot];
            const osubilstm::kernels::HostNote note = osubilstm::kernels::DecodeNoteHost(event, slider);
            const ReferenceNote& expected = reference.Notes[i];
            positions.Add(note.HeadX - expected.HeadX);
            positions.Add(note.HeadY - expected.HeadY);
            positions.Add(note.ExitX - expected.ExitX);
            positions.Add(note.ExitY - expected.ExitY);
            const bool newCombo = (event.Flags & osubilstm::pack::FLAG_NEW_COMBO) != 0;
            const bool same = note.Type == expected.Type && newCombo == ((expected.HitSound & 2) != 0) && osubilstm::pack::Additions(event.Sound) == expected.Additions && osubilstm::pack::NormalSet(event.Sound) == expected.NormalSet && osubilstm::pack::AdditionSet(event.Sound) == expected.AdditionSet;
            fieldMismatches += same ? 0 : 1;
        }

        checker.Expect(std::abs(diff.Density - reference.Density) <= 1e-4 * std::max(1.0, reference.Density), "density matches osu-lstm");
        checker.Expect(std::abs(diff.Bpm - reference.Bpm) <= 1e-3 * std::max(1.0, reference.Bpm), "bpm matches osu-lstm");

        for(int k = 0; k < 4; ++k) checker.Expect(std::abs(diff.Style[k] - reference.Style[k]) <= 1e-5, std::format("style row {} matches osu-lstm", k));
    }

    void compareConditioning(const osubilstm::pack::PackReader& pack, const osubilstm::pack::DiffRecord& diff, const ReferenceMatrix& matrix, Tally& conditioning)
    {
        const auto timing = pack.Timing().subspan(diff.FirstTiming, diff.TimingCount);
        float rows[N_COND];

        for(int frame = 0; frame < matrix.Columns; ++frame)
        {
            osubilstm::kernels::ConditioningRowsHost(timing.data(), static_cast<int>(timing.size()), diff, frame, rows);

            for(int k = 0; k < N_COND; ++k) conditioning.Add(rows[k] - matrix.At(N_MFCC + k, frame));
        }
    }
}

int main()
{
    const fs::path processed = osubilstm::tests::ProcessedDirectory();
    const fs::path raw = osubilstm::tests::RawDirectory();

    if(!fs::exists(processed / "song_index.bin") || !fs::exists(raw))
    {
        std::cout << "pack parity: reference data not found, skipped\n";
        return osubilstm::tests::SKIPPED;
    }

    const size_t limit = std::stoul(osubilstm::tests::EnvironmentOr("OSUBILSTM_PARITY_SETS", "40"));
    const std::vector<std::string> names = osubilstm::tests::OverlappingSets(processed, raw, limit);
    const fs::path output = fs::path(osubilstm::tests::ScratchDirectory()) / "osubilstm_pack_parity";
    osubilstm::pack::BuildOptions options;
    options.Inputs = {raw};
    options.Output = output;
    options.StatisticsFrom = processed / "stats.json";
    options.OnlySets = names;
    const osubilstm::pack::BuildReport report = osubilstm::pack::BuildPack(options, [](size_t, size_t, const std::string&) {});

    osubilstm::tests::Checker checker;
    checker.Expect(report.Failures.empty(), "every overlapping set packs");

    const osubilstm::pack::PackReader pack(output);
    const auto statistics = pack.Statistics();
    const std::map<std::string, ReferenceDiff> reference = osubilstm::tests::LoadSongIndex(processed / "song_index.bin", {names.begin(), names.end()});
    osubilstm::pack::MfccEnginePool pool(1);
    Tally rawMfcc;
    Tally quantized;
    Tally positions;
    Tally conditioning;
    size_t referenceDiffs = 0;
    size_t matchedDiffs = 0;
    size_t fieldMismatches = 0;
    size_t frameMismatches = 0;

    for(const osubilstm::pack::SetRecord& set : pack.Sets())
    {
        const std::string name(pack.String(set.Name));
        const ReferenceMatrix first = osubilstm::tests::LoadMatrix(processed / (name + "_d0.mfcc.bin"));
        frameMismatches += first.Columns == static_cast<int>(set.FrameCount) ? 0 : 1;

        if(first.Columns != static_cast<int>(set.FrameCount)) continue;

        const osubilstm::pack::LoadedSet loaded = osubilstm::pack::LoadSet(raw / (name + ".osz"), pool);
        const auto codes = pack.SetMfcc(set);

        for(int frame = 0; frame < first.Columns; ++frame)
        {
            for(int k = 0; k < N_MFCC; ++k)
            {
                const float z = (loaded.Mfcc[static_cast<size_t>(frame) * N_MFCC + k] - static_cast<float>(statistics.Mean[k])) / static_cast<float>(statistics.StdDev[k]);
                rawMfcc.Add(z - first.At(k, frame));
                quantized.Add(osubilstm::pack::Dequantize(codes[static_cast<size_t>(frame) * N_MFCC + k]) - first.At(k, frame));
            }
        }

        for(int d = 0; fs::exists(processed / std::format("{}_d{}.mfcc.bin", name, d)); ++d)
        {
            const auto found = reference.find(std::format("{}_d{}", name, d));

            if(found == reference.end()) continue;

            ++referenceDiffs;
            const osubilstm::pack::DiffRecord* diff = osubilstm::tests::MatchDiff(pack, set, found->second);

            if(!diff) continue;

            ++matchedDiffs;
            compareNotes(pack, *diff, found->second, checker, positions, fieldMismatches);
            compareConditioning(pack, *diff, osubilstm::tests::LoadMatrix(processed / std::format("{}_d{}.mfcc.bin", name, d)), conditioning);
        }
    }

    std::cout << std::format("sets {}  frame-count mismatches {}  reference diffs {}  matched {}\n", pack.Sets().size(), frameMismatches, referenceDiffs, matchedDiffs);
    std::cout << std::format("raw MFCC z error: max {:.3e} mean {:.3e}\n", rawMfcc.MaxError, rawMfcc.Mean());
    std::cout << std::format("int8 MFCC error vs float32: max {:.3e} rms {:.3e}\n", quantized.MaxError, quantized.Rms());
    std::cout << std::format("note positions: max error {:.3e} px, field mismatches {}\n", positions.MaxError, fieldMismatches);
    std::cout << std::format("conditioning rows: max error {:.3e} over {} values\n", conditioning.MaxError, conditioning.Count);

    checker.Expect(frameMismatches == 0, "frame counts match osu-lstm");
    checker.Expect(rawMfcc.MaxError <= 1e-3, "float MFCC matches osu-lstm features");
    checker.Expect(quantized.Rms() <= 0.02, "int8 MFCC rms error below 0.02 sigma");
    checker.Expect(matchedDiffs * 100 >= referenceDiffs * 95, "at least 95% of osu-lstm diffs found with identical note frames");
    checker.Expect(fieldMismatches == 0, "note type / combo / hitsound fields match");
    checker.Expect(positions.MaxError <= 1e-3, "note positions match");
    checker.Expect(conditioning.MaxError <= 2e-6, "GPU conditioning formula matches ConditioningEncoder");
    fs::remove_all(output);
    return checker.Finish("pack parity");
}
