#include <osu/OszWriter.hpp>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <zlib.h>

namespace osubilstm::osu
{
    namespace
    {
        constexpr uint32_t LOCAL_SIGNATURE = 0x04034B50;
        constexpr uint32_t CENTRAL_SIGNATURE = 0x02014B50;
        constexpr uint32_t END_SIGNATURE = 0x06054B50;
        constexpr uint16_t VERSION = 20;
        constexpr uint16_t UTF8_NAMES = 0x0800;
        constexpr uint16_t STORED = 0;
        constexpr uint16_t DOS_TIME = 0;
        constexpr uint16_t DOS_DATE = (1 << 5) | 1;

        class ByteSink
        {
            public:
            void U16(uint16_t value)
            {
                for(int k = 0; k < 2; ++k) bytes.push_back(static_cast<char>((value >> (8 * k)) & 0xFF));
            }

            void U32(uint32_t value)
            {
                for(int k = 0; k < 4; ++k) bytes.push_back(static_cast<char>((value >> (8 * k)) & 0xFF));
            }

            void Text(const std::string& text) { bytes.insert(bytes.end(), text.begin(), text.end()); }

            void Raw(std::span<const std::byte> data) { bytes.insert(bytes.end(), reinterpret_cast<const char*>(data.data()), reinterpret_cast<const char*>(data.data()) + data.size()); }

            size_t Size() const { return bytes.size(); }

            const std::vector<char>& Bytes() const { return bytes; }

            private:
            std::vector<char> bytes;
        };

        void header(ByteSink& sink, const OszEntry& entry, uint32_t crc)
        {
            sink.U16(VERSION);
            sink.U16(UTF8_NAMES);
            sink.U16(STORED);
            sink.U16(DOS_TIME);
            sink.U16(DOS_DATE);
            sink.U32(crc);
            sink.U32(static_cast<uint32_t>(entry.Data.size()));
            sink.U32(static_cast<uint32_t>(entry.Data.size()));
            sink.U16(static_cast<uint16_t>(entry.Name.size()));
            sink.U16(0);
        }
    }

    void WriteOsz(const std::filesystem::path& path, std::span<const OszEntry> entries)
    {
        ByteSink archive;
        ByteSink central;

        for(const OszEntry& entry : entries)
        {
            if(entry.Data.size() > 0xFFFFFFFFull) throw std::length_error("osz entry too large: " + entry.Name);

            const uint32_t crc = static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(entry.Data.data()), static_cast<uInt>(entry.Data.size())));
            const auto offset = static_cast<uint32_t>(archive.Size());
            archive.U32(LOCAL_SIGNATURE);
            header(archive, entry, crc);
            archive.Text(entry.Name);
            archive.Raw(entry.Data);
            central.U32(CENTRAL_SIGNATURE);
            central.U16(VERSION);
            header(central, entry, crc);
            central.U16(0);
            central.U16(0);
            central.U16(0);
            central.U32(0);
            central.U32(offset);
            central.Text(entry.Name);
        }

        const auto centralOffset = static_cast<uint32_t>(archive.Size());
        ByteSink end;
        end.U32(END_SIGNATURE);
        end.U16(0);
        end.U16(0);
        end.U16(static_cast<uint16_t>(entries.size()));
        end.U16(static_cast<uint16_t>(entries.size()));
        end.U32(static_cast<uint32_t>(central.Size()));
        end.U32(centralOffset);
        end.U16(0);
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(archive.Bytes().data(), static_cast<std::streamsize>(archive.Size()));
        file.write(central.Bytes().data(), static_cast<std::streamsize>(central.Size()));
        file.write(end.Bytes().data(), static_cast<std::streamsize>(end.Size()));

        if(!file) throw std::runtime_error("cannot write " + path.string());
    }
}
