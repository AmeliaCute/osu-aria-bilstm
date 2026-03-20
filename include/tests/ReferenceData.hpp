#pragma once

#include <pack/PackReader.hpp>
#include <tests/TestSupport.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace osubilstm::tests
{
    struct ReferenceNote
    {
        int Frame = 0;
        uint8_t Type = 0;
        float HeadX = 0.0f;
        float HeadY = 0.0f;
        float ExitX = 0.0f;
        float ExitY = 0.0f;
        uint8_t HitSound = 0;
        uint8_t Additions = 0;
        uint8_t NormalSet = 0;
        uint8_t AdditionSet = 0;
    };

    struct ReferenceDiff
    {
        int Frames = 0;
        double Density = 0.0;
        double Bpm = 0.0;
        float Style[4] = {};
        std::vector<ReferenceNote> Notes;
    };

    struct ReferenceMatrix
    {
        int Rows = 0;
        int Columns = 0;
        std::vector<float> Values;

        float At(int row, int column) const { return Values[static_cast<size_t>(column) * Rows + row]; }
    };

    template <typename T>
    void ReadValue(std::ifstream& file, T& value)
    {
        file.read(reinterpret_cast<char*>(&value), sizeof(T));
    }

    inline void ReadReferenceNote(std::ifstream& file, ReferenceNote& note)
    {
        ReadValue(file, note.Frame);
        ReadValue(file, note.Type);
        ReadValue(file, note.HeadX);
        ReadValue(file, note.HeadY);
        ReadValue(file, note.ExitX);
        ReadValue(file, note.ExitY);
        ReadValue(file, note.HitSound);
        ReadValue(file, note.Additions);
        ReadValue(file, note.NormalSet);
        ReadValue(file, note.AdditionSet);
    }

    inline std::map<std::string, ReferenceDiff> LoadSongIndex(const std::filesystem::path& path, const std::set<std::string>& wantedSets)
    {
        std::ifstream file(path, std::ios::binary);
        uint32_t magic = 0;
        uint32_t version = 0;
        uint32_t count = 0;
        ReadValue(file, magic);
        ReadValue(file, version);
        ReadValue(file, count);
        std::map<std::string, ReferenceDiff> diffs;

        for(uint32_t entry = 0; entry < count && file; ++entry)
        {
            uint16_t length = 0;
            ReadValue(file, length);
            std::string id(length, '\0');
            file.read(id.data(), length);
            uint64_t size = 0;
            int64_t mtime = 0;
            uint32_t notes = 0;
            ReferenceDiff diff;
            ReadValue(file, size);
            ReadValue(file, mtime);
            ReadValue(file, diff.Frames);
            ReadValue(file, diff.Density);
            ReadValue(file, diff.Bpm);
            file.read(reinterpret_cast<char*>(diff.Style), sizeof(diff.Style));
            ReadValue(file, notes);
            diff.Notes.resize(notes);

            for(ReferenceNote& note : diff.Notes) ReadReferenceNote(file, note);

            if(wantedSets.contains(id.substr(0, id.rfind("_d")))) diffs.emplace(id, std::move(diff));
        }

        return diffs;
    }

    inline ReferenceMatrix LoadMatrix(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        uint32_t magic = 0;
        ReferenceMatrix matrix;
        ReadValue(file, magic);
        ReadValue(file, matrix.Rows);
        ReadValue(file, matrix.Columns);
        matrix.Values.resize(static_cast<size_t>(matrix.Rows) * matrix.Columns);
        file.read(reinterpret_cast<char*>(matrix.Values.data()), static_cast<std::streamsize>(matrix.Values.size() * sizeof(float)));
        return matrix;
    }

    inline const pack::DiffRecord* MatchDiff(const pack::PackReader& pack, const pack::SetRecord& set, const ReferenceDiff& reference)
    {
        const auto events = pack.Events();

        for(uint32_t d = set.FirstDiff; d < set.FirstDiff + set.DiffCount; ++d)
        {
            const pack::DiffRecord& diff = pack.Diffs()[d];

            if(diff.EventCount != reference.Notes.size()) continue;

            bool same = true;

            for(uint32_t i = 0; i < diff.EventCount && same; ++i) same = static_cast<int>(events[diff.FirstEvent + i].Frame) == reference.Notes[i].Frame;

            if(same) return &diff;
        }

        return nullptr;
    }
}
