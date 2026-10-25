#include <pack/PackReader.hpp>
#include <pack/PackWriter.hpp>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace osubilstm::pack
{
    namespace
    {
        template <typename T>
        void readArray(std::ifstream& file, std::vector<T>& target, size_t count)
        {
            target.resize(count);
            file.read(reinterpret_cast<char*>(target.data()), static_cast<std::streamsize>(count * sizeof(T)));
        }
    }

    PackReader::PackReader(const std::filesystem::path& directory)
    {
        readIndex(PackWriter::IndexPath(directory));
        mapPack(PackWriter::PackPath(directory));
    }

    PackReader::~PackReader()
    {
        if(mapped) ::munmap(const_cast<std::byte*>(mapped), mappedBytes);
    }

    void PackReader::mapPack(const std::filesystem::path& path)
    {
        const int file = ::open(path.c_str(), O_RDONLY);

        if(file < 0) throw std::system_error(errno, std::generic_category(), "open " + path.string());

        struct stat status{};
        ::fstat(file, &status);
        mappedBytes = static_cast<size_t>(status.st_size);
        void* address = ::mmap(nullptr, mappedBytes, PROT_READ, MAP_SHARED, file, 0);
        ::close(file);

        if(address == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap " + path.string());

        mapped = static_cast<const std::byte*>(address);
        std::memcpy(&header, mapped, sizeof(header));

        if(header.Magic != PACK_MAGIC || header.Version < OLDEST_FORMAT_VERSION || header.Version > FORMAT_VERSION) throw std::runtime_error("not an osubilstm pack: " + path.string());
        if(header.Version < MUSIC_FORMAT_VERSION) header.MusicBytes = header.SoundsBytes = 0;
        if(header.Version < FORMAT_VERSION) header.InfoBytes = header.PathsBytes = header.PrototypesBytes = 0;

        if(header.TimingOffset + header.TimingBytes > mappedBytes || header.MusicOffset + header.MusicBytes > mappedBytes) throw std::runtime_error("truncated pack: " + path.string());
    }

    void PackReader::readIndex(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);

        if(!file) throw std::runtime_error("cannot open " + path.string());

        file.read(reinterpret_cast<char*>(&index), sizeof(index));

        if(index.Magic != INDEX_MAGIC || index.Version < OLDEST_FORMAT_VERSION || index.Version > FORMAT_VERSION) throw std::runtime_error("not an osubilstm index: " + path.string());

        readArray(file, sets, index.SetCount);
        readArray(file, diffs, index.DiffCount);
        readArray(file, strings, index.StringBytes);

        if(!file) throw std::runtime_error("truncated index: " + path.string());
    }

    std::span<const int8_t> PackReader::Mfcc() const
    {
        return section<int8_t>(header.MfccOffset, header.MfccBytes);
    }

    std::span<const NoteEvent> PackReader::Events() const
    {
        return section<NoteEvent>(header.EventsOffset, header.EventsBytes);
    }

    std::span<const SliderGeometry> PackReader::Geometry() const
    {
        return section<SliderGeometry>(header.GeometryOffset, header.GeometryBytes);
    }

    std::span<const TimingRecord> PackReader::Timing() const
    {
        return section<TimingRecord>(header.TimingOffset, header.TimingBytes);
    }

    std::span<const DiffInfo> PackReader::Infos() const
    {
        return section<DiffInfo>(header.InfoOffset, header.InfoBytes);
    }

    std::span<const SliderPath> PackReader::Paths() const
    {
        return section<SliderPath>(header.PathsOffset, header.PathsBytes);
    }

    std::span<const ShapePrototype> PackReader::Prototypes() const
    {
        return section<ShapePrototype>(header.PrototypesOffset, header.PrototypesBytes);
    }

    std::span<const MusicFrame> PackReader::Music() const
    {
        return section<MusicFrame>(header.MusicOffset, header.MusicBytes);
    }

    std::span<const NoteSound> PackReader::Sounds() const
    {
        return section<NoteSound>(header.SoundsOffset, header.SoundsBytes);
    }

    std::span<const MusicFrame> PackReader::SetMusic(const SetRecord& set) const
    {
        if(Music().empty()) return {};

        return Music().subspan(set.MfccFirstFrame, set.FrameCount);
    }

    std::span<const int8_t> PackReader::SetMfcc(const SetRecord& set) const
    {
        return Mfcc().subspan(set.MfccFirstFrame * config::N_MFCC, static_cast<size_t>(set.FrameCount) * config::N_MFCC);
    }

    std::string_view PackReader::String(uint32_t offset) const
    {
        return {strings.data() + offset};
    }

    MfccStatistics PackReader::Statistics() const
    {
        MfccStatistics statistics;
        std::copy(std::begin(index.Mean), std::end(index.Mean), statistics.Mean.begin());
        std::copy(std::begin(index.StdDev), std::end(index.StdDev), statistics.StdDev.begin());
        return statistics;
    }
}
