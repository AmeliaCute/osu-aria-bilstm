#include <osu/OszArchive.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <zlib.h>

namespace osubilstm::osu
{
    namespace
    {
        constexpr uint32_t END_OF_DIRECTORY_SIGNATURE = 0x06054b50;
        constexpr uint32_t DIRECTORY_ENTRY_SIGNATURE = 0x02014b50;
        constexpr uint32_t LOCAL_HEADER_SIGNATURE = 0x04034b50;
        constexpr size_t END_OF_DIRECTORY_SIZE = 22;
        constexpr size_t DIRECTORY_ENTRY_SIZE = 46;
        constexpr size_t LOCAL_HEADER_SIZE = 30;
        constexpr size_t MAX_COMMENT_SIZE = 65535;
        constexpr uint16_t METHOD_STORED = 0;
        constexpr uint16_t METHOD_DEFLATED = 8;

        template <typename T>
        T readValue(const std::vector<std::byte>& bytes, size_t offset)
        {
            if(offset + sizeof(T) > bytes.size()) throw std::runtime_error("osz archive truncated");

            T value;
            std::memcpy(&value, bytes.data() + offset, sizeof(T));
            return value;
        }

        std::vector<std::byte> readFile(const std::filesystem::path& path)
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);

            if(!file) throw std::runtime_error("cannot open " + path.string());

            std::vector<std::byte> bytes(static_cast<size_t>(file.tellg()));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            return bytes;
        }

        std::vector<std::byte> inflateRaw(const std::byte* source, size_t sourceSize, size_t targetSize)
        {
            std::vector<std::byte> target(targetSize);
            z_stream stream{};
            stream.next_in = reinterpret_cast<Bytef*>(const_cast<std::byte*>(source));
            stream.avail_in = static_cast<uInt>(sourceSize);
            stream.next_out = reinterpret_cast<Bytef*>(target.data());
            stream.avail_out = static_cast<uInt>(targetSize);

            if(inflateInit2(&stream, -MAX_WBITS) != Z_OK) throw std::runtime_error("inflateInit2 failed");

            const int status = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);

            if(status != Z_STREAM_END && status != Z_OK) throw std::runtime_error("inflate failed");

            target.resize(targetSize - stream.avail_out);
            return target;
        }
    }

    std::string ToLower(std::string_view text)
    {
        std::string lower(text);
        std::ranges::transform(lower, lower.begin(), [](unsigned char c)
                               { return static_cast<char>(std::tolower(c)); });
        return lower;
    }

    OszArchive::OszArchive(const std::filesystem::path& path) : bytes(readFile(path))
    {
        parseCentralDirectory();
    }

    OszArchive::OszArchive(std::vector<std::byte> archiveBytes) : bytes(std::move(archiveBytes))
    {
        parseCentralDirectory();
    }

    size_t OszArchive::findEndOfCentralDirectory() const
    {
        if(bytes.size() < END_OF_DIRECTORY_SIZE) throw std::runtime_error("osz archive too small");

        const size_t last = bytes.size() - END_OF_DIRECTORY_SIZE;
        const size_t first = last > MAX_COMMENT_SIZE ? last - MAX_COMMENT_SIZE : 0;

        for(size_t offset = last + 1; offset-- > first;)
        {
            if(readValue<uint32_t>(bytes, offset) == END_OF_DIRECTORY_SIGNATURE) return offset;
        }

        throw std::runtime_error("osz archive has no central directory");
    }

    void OszArchive::parseCentralDirectory()
    {
        const size_t end = findEndOfCentralDirectory();
        const uint16_t count = readValue<uint16_t>(bytes, end + 10);
        size_t offset = readValue<uint32_t>(bytes, end + 16);
        entries.reserve(count);

        for(uint16_t i = 0; i < count; ++i)
        {
            if(readValue<uint32_t>(bytes, offset) != DIRECTORY_ENTRY_SIGNATURE) throw std::runtime_error("corrupt central directory");

            const uint16_t nameLength = readValue<uint16_t>(bytes, offset + 28);
            const uint16_t extraLength = readValue<uint16_t>(bytes, offset + 30);
            const uint16_t commentLength = readValue<uint16_t>(bytes, offset + 32);

            if(offset + DIRECTORY_ENTRY_SIZE + nameLength > bytes.size()) throw std::runtime_error("corrupt central directory name");

            ArchiveEntry entry;
            entry.Method = readValue<uint16_t>(bytes, offset + 10);
            entry.CompressedSize = readValue<uint32_t>(bytes, offset + 20);
            entry.UncompressedSize = readValue<uint32_t>(bytes, offset + 24);
            entry.LocalHeaderOffset = readValue<uint32_t>(bytes, offset + 42);
            entry.Name.assign(reinterpret_cast<const char*>(bytes.data() + offset + DIRECTORY_ENTRY_SIZE), nameLength);
            entry.LowerName = ToLower(entry.Name);
            entries.push_back(std::move(entry));
            offset += DIRECTORY_ENTRY_SIZE + nameLength + extraLength + commentLength;
        }
    }

    const ArchiveEntry* OszArchive::Find(std::string_view lowerName) const
    {
        const ArchiveEntry* found = nullptr;

        for(const ArchiveEntry& entry : entries)
        {
            if(entry.LowerName == lowerName) found = &entry;
        }

        return found;
    }

    std::vector<std::byte> OszArchive::Read(const ArchiveEntry& entry) const
    {
        const size_t header = entry.LocalHeaderOffset;

        if(readValue<uint32_t>(bytes, header) != LOCAL_HEADER_SIGNATURE) throw std::runtime_error("corrupt local header for " + entry.Name);

        const size_t data = header + LOCAL_HEADER_SIZE + readValue<uint16_t>(bytes, header + 26) + readValue<uint16_t>(bytes, header + 28);

        if(data + entry.CompressedSize > bytes.size()) throw std::runtime_error("truncated entry " + entry.Name);

        const std::byte* source = bytes.data() + data;

        if(entry.Method == METHOD_STORED) return {source, source + entry.CompressedSize};
        if(entry.Method == METHOD_DEFLATED) return inflateRaw(source, entry.CompressedSize, entry.UncompressedSize);

        throw std::runtime_error("unsupported zip method in " + entry.Name);
    }

    std::string OszArchive::ReadText(const ArchiveEntry& entry) const
    {
        const std::vector<std::byte> content = Read(entry);
        return {reinterpret_cast<const char*>(content.data()), content.size()};
    }
}
