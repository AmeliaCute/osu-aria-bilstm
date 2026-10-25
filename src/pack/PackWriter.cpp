#include <core/Hash.hpp>
#include <pack/PackWriter.hpp>
#include <pack/ShapeClusters.hpp>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace osubilstm::pack
{
    namespace
    {
        std::filesystem::path temporary(const std::filesystem::path& path)
        {
            return path.string() + ".tmp";
        }

        constexpr uint32_t SHAPE_SEED = 31;

        void throwErrno(const char* what)
        {
            throw std::system_error(errno, std::generic_category(), what);
        }

        std::filesystem::path musicPath(const std::filesystem::path& directory)
        {
            return directory / "dataset.music.tmp";
        }

        void writeDescriptor(int file, const void* data, size_t bytes)
        {
            const auto* cursor = static_cast<const char*>(data);

            while(bytes > 0)
            {
                const ssize_t written = ::write(file, cursor, bytes);

                if(written < 0 && errno == EINTR) continue;
                if(written < 0) throwErrno("write");

                cursor += written;
                bytes -= static_cast<size_t>(written);
            }
        }
    }

    std::filesystem::path PackWriter::PackPath(const std::filesystem::path& directory)
    {
        return directory / "dataset.pack";
    }

    std::filesystem::path PackWriter::IndexPath(const std::filesystem::path& directory)
    {
        return directory / "dataset.idx";
    }

    PackWriter::PackWriter(const std::filesystem::path& outputDirectory, const MfccStatistics& statistics) : directory(outputDirectory)
    {
        std::filesystem::create_directories(directory);
        packFile = ::open(temporary(PackPath(directory)).c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);

        if(packFile < 0) throwErrno("open pack");

        musicFile = ::open(musicPath(directory).c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);

        if(musicFile < 0) throwErrno("open music");

        std::ranges::copy(statistics.Mean, index.Mean);
        std::ranges::copy(statistics.StdDev, index.StdDev);
        const std::vector<char> header(SECTION_ALIGNMENT, 0);
        writeAll(header.data(), header.size());
        strings.push_back('\0');
    }

    PackWriter::~PackWriter()
    {
        if(packFile >= 0) ::close(packFile);
        if(musicFile >= 0) ::close(musicFile);
    }

    void PackWriter::appendMusic(const EncodedSet& set)
    {
        if(set.Music.size() == set.FrameCount)
        {
            writeDescriptor(musicFile, set.Music.data(), set.Music.size() * sizeof(MusicFrame));
            return;
        }

        const std::vector<MusicFrame> silence(set.FrameCount, MusicFrame{});
        writeDescriptor(musicFile, silence.data(), silence.size() * sizeof(MusicFrame));
    }

    uint64_t PackWriter::copyMusicSection()
    {
        constexpr size_t CHUNK = 16u << 20;
        const uint64_t offset = AlignSection(writtenBytes);
        const std::vector<char> padding(offset - writtenBytes, 0);
        writeAll(padding.data(), padding.size());
        std::vector<char> buffer(CHUNK);
        off_t position = 0;

        while(true)
        {
            const ssize_t count = ::pread(musicFile, buffer.data(), CHUNK, position);

            if(count < 0 && errno == EINTR) continue;
            if(count < 0) throwErrno("read music");
            if(count == 0) break;

            writeAll(buffer.data(), static_cast<size_t>(count));
            position += count;
        }

        ::close(musicFile);
        musicFile = -1;
        std::filesystem::remove(musicPath(directory));
        return offset;
    }

    void PackWriter::writeAll(const void* data, size_t bytes)
    {
        const auto* cursor = static_cast<const char*>(data);

        while(bytes > 0)
        {
            const ssize_t written = ::write(packFile, cursor, bytes);

            if(written < 0 && errno == EINTR) continue;
            if(written < 0) throwErrno("write pack");

            cursor += written;
            bytes -= static_cast<size_t>(written);
            writtenBytes += static_cast<uint64_t>(written);
        }
    }

    uint64_t PackWriter::writeSection(const void* data, size_t bytes)
    {
        const uint64_t offset = AlignSection(writtenBytes);
        const std::vector<char> padding(offset - writtenBytes, 0);
        writeAll(padding.data(), padding.size());
        writeAll(data, bytes);
        return offset;
    }

    uint32_t PackWriter::addString(const std::string& text)
    {
        const auto offset = static_cast<uint32_t>(strings.size());
        strings.insert(strings.end(), text.begin(), text.end());
        strings.push_back('\0');
        return offset;
    }

    void PackWriter::appendDiff(const EncodedDiff& diff, uint32_t setIndex)
    {
        DiffRecord record = diff.Record;
        record.Set = setIndex;
        record.FirstEvent = static_cast<uint32_t>(events.size());
        record.EventCount = static_cast<uint32_t>(diff.Events.size());
        record.FirstGeometry = static_cast<uint32_t>(geometry.size());
        record.GeometryCount = static_cast<uint32_t>(diff.Geometry.size());
        record.FirstTiming = static_cast<uint32_t>(timing.size());
        record.TimingCount = static_cast<uint32_t>(diff.Timing.size());
        record.Creator = addString(diff.Creator);
        record.Version = addString(diff.Version);
        diffs.push_back(record);
        events.insert(events.end(), diff.Events.begin(), diff.Events.end());

        if(diff.Sounds.size() == diff.Events.size()) sounds.insert(sounds.end(), diff.Sounds.begin(), diff.Sounds.end());
        else sounds.resize(events.size(), NoteSound{});

        geometry.insert(geometry.end(), diff.Geometry.begin(), diff.Geometry.end());
        infos.push_back(diff.Info);

        if(diff.Paths.size() == diff.Geometry.size()) paths.insert(paths.end(), diff.Paths.begin(), diff.Paths.end());
        else paths.resize(geometry.size(), SliderPath{});

        timing.insert(timing.end(), diff.Timing.begin(), diff.Timing.end());
    }

    void PackWriter::Append(const EncodedSet& set)
    {
        SetRecord record{};
        record.MfccFirstFrame = index.TotalFrames;
        record.FrameCount = set.FrameCount;
        record.FirstDiff = static_cast<uint32_t>(diffs.size());
        record.DiffCount = static_cast<uint32_t>(set.Diffs.size());
        record.Name = addString(set.Name);
        record.Flags = IsValidationSet(set.Name.data(), set.Name.size()) ? SET_VALIDATION : 0;
        const auto setIndex = static_cast<uint32_t>(sets.size());
        sets.push_back(record);

        for(const EncodedDiff& diff : set.Diffs) appendDiff(diff, setIndex);

        writeAll(set.Mfcc.data(), set.Mfcc.size());
        appendMusic(set);
        index.TotalFrames += set.FrameCount;
    }

    void PackWriter::writeIndex(const std::filesystem::path& path) const
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);

        if(!file) throw std::runtime_error("cannot write " + path.string());

        file.write(reinterpret_cast<const char*>(&index), sizeof(index));
        file.write(reinterpret_cast<const char*>(sets.data()), static_cast<std::streamsize>(sets.size() * sizeof(SetRecord)));
        file.write(reinterpret_cast<const char*>(diffs.data()), static_cast<std::streamsize>(diffs.size() * sizeof(DiffRecord)));
        file.write(strings.data(), static_cast<std::streamsize>(strings.size()));

        if(!file) throw std::runtime_error("short write " + path.string());
    }

    PackSummary PackWriter::Finish(const QuantizationTally& tally, uint32_t droppedDiffs)
    {
        PackSummary summary;
        PackHeader& header = summary.Pack;
        header.MfccOffset = SECTION_ALIGNMENT;
        header.MfccBytes = writtenBytes - SECTION_ALIGNMENT;
        header.TotalFrames = index.TotalFrames;
        header.EventsBytes = events.size() * sizeof(NoteEvent);
        header.EventsOffset = writeSection(events.data(), header.EventsBytes);
        header.GeometryBytes = geometry.size() * sizeof(SliderGeometry);
        header.GeometryOffset = writeSection(geometry.data(), header.GeometryBytes);
        header.TimingBytes = timing.size() * sizeof(TimingRecord);
        header.TimingOffset = writeSection(timing.data(), header.TimingBytes);
        header.SoundsBytes = sounds.size() * sizeof(NoteSound);
        header.SoundsOffset = writeSection(sounds.data(), header.SoundsBytes);
        const std::vector<ShapePrototype> prototypes = ClusterShapes(paths, config::N_PATH_SHAPES, SHAPE_SEED);
        header.InfoBytes = infos.size() * sizeof(DiffInfo);
        header.InfoOffset = writeSection(infos.data(), header.InfoBytes);
        header.PathsBytes = paths.size() * sizeof(SliderPath);
        header.PathsOffset = writeSection(paths.data(), header.PathsBytes);
        header.PrototypesBytes = prototypes.size() * sizeof(ShapePrototype);
        header.PrototypesOffset = writeSection(prototypes.data(), header.PrototypesBytes);
        header.MusicBytes = index.TotalFrames * sizeof(MusicFrame);
        header.MusicOffset = copyMusicSection();

        if(::pwrite(packFile, &header, sizeof(header), 0) != static_cast<ssize_t>(sizeof(header))) throwErrno("write pack header");
        if(::fsync(packFile) != 0) throwErrno("fsync pack");

        ::close(packFile);
        packFile = -1;

        index.SetCount = static_cast<uint32_t>(sets.size());
        index.DiffCount = static_cast<uint32_t>(diffs.size());
        index.DroppedDiffs = droppedDiffs;
        index.EventCount = events.size();
        index.GeometryCount = geometry.size();
        index.TimingCount = timing.size();
        index.StringBytes = strings.size();
        index.PackBytes = writtenBytes;
        index.ClipFraction = tally.Values ? static_cast<double>(tally.Clipped) / static_cast<double>(tally.Values) : 0.0;
        index.QuantizationRms = tally.Values ? std::sqrt(tally.SquaredError / static_cast<double>(tally.Values)) : 0.0;
        writeIndex(temporary(IndexPath(directory)));
        std::filesystem::rename(temporary(PackPath(directory)), PackPath(directory));
        std::filesystem::rename(temporary(IndexPath(directory)), IndexPath(directory));
        summary.Index = index;
        summary.PackBytes = writtenBytes;
        summary.IndexBytes = std::filesystem::file_size(IndexPath(directory));
        return summary;
    }
}
