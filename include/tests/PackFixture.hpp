#pragma once

#include <pack/PackBuilder.hpp>
#include <pack/PackWriter.hpp>
#include <tests/TestSupport.hpp>

#include <filesystem>
#include <format>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace osubilstm::tests
{
    inline std::vector<std::string> OverlappingSets(const std::filesystem::path& processed, const std::filesystem::path& raw, size_t limit)
    {
        std::set<std::string> processedSets;

        for(const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(processed))
        {
            const std::string name = entry.path().filename().string();

            if(name.ends_with("_d0.tgt.bin")) processedSets.insert(name.substr(0, name.size() - 11));
        }

        std::vector<std::string> sets;

        for(const std::string& name : processedSets)
        {
            if(sets.size() >= limit) break;
            if(std::filesystem::exists(raw / (name + ".osz"))) sets.push_back(name);
        }

        return sets;
    }

    inline bool ReferenceDataAvailable()
    {
        return std::filesystem::exists(std::filesystem::path(ProcessedDirectory()) / "song_index.bin") && std::filesystem::exists(RawDirectory());
    }

    inline std::filesystem::path FixturePack(size_t setCount)
    {
        const std::filesystem::path directory = std::filesystem::path(ScratchDirectory()) / std::format("osubilstm_fixture_{}", setCount);

        if(std::filesystem::exists(pack::PackWriter::IndexPath(directory))) return directory;

        pack::BuildOptions options;
        options.Inputs = {RawDirectory()};
        options.Output = directory;
        options.StatisticsFrom = std::filesystem::path(ProcessedDirectory()) / "stats.json";
        options.OnlySets = OverlappingSets(ProcessedDirectory(), RawDirectory(), setCount);
        pack::BuildPack(options, [](size_t, size_t, const std::string&) {});
        return directory;
    }

    inline std::optional<std::filesystem::path> PackForTests()
    {
        if(ReferenceDataAvailable()) return FixturePack(40);

        const std::filesystem::path existing = EnvironmentOr("OSUBILSTM_PACK_DIR", "/mnt/Fat SSD/Osu-BiLSTM/dataset/pack");

        if(std::filesystem::exists(pack::PackWriter::IndexPath(existing))) return existing;

        return std::nullopt;
    }
}
