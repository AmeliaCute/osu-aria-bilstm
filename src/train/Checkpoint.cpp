#include <train/Checkpoint.hpp>

#include <fstream>
#include <stdexcept>

namespace osubilstm::train
{
    namespace
    {
        constexpr uint64_t CHECKPOINT_MAGIC = 0x3154504B434C424Full;
        constexpr uint32_t CHECKPOINT_VERSION = 1;

        struct Header
        {
            uint64_t Magic;
            uint32_t Version;
            uint32_t Reserved;
            Progress State;
            model::ModelShape Shape;
            model::DeviceScalars Scalars;
            uint64_t Count;
        };

        void writeFloats(std::ofstream& file, const std::vector<float>& values)
        {
            file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        }

        std::vector<float> readFloats(std::ifstream& file, uint64_t count)
        {
            std::vector<float> values(count);
            file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
            return values;
        }
    }

    void SaveCheckpoint(const std::filesystem::path& path, const Checkpoint& checkpoint)
    {
        const std::filesystem::path temporary = path.string() + ".tmp";
        const Header header{CHECKPOINT_MAGIC, CHECKPOINT_VERSION, 0, checkpoint.State, checkpoint.Shape, checkpoint.Scalars, checkpoint.Parameters.size()};

        if(checkpoint.FirstMoment.size() != header.Count || checkpoint.SecondMoment.size() != header.Count) throw std::invalid_argument("checkpoint tensors differ in size");

        {
            std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(&header), sizeof(header));
            writeFloats(file, checkpoint.Parameters);
            writeFloats(file, checkpoint.FirstMoment);
            writeFloats(file, checkpoint.SecondMoment);
            file.flush();

            if(!file) throw std::runtime_error("cannot write " + temporary.string());
        }

        std::filesystem::rename(temporary, path);
    }

    Checkpoint LoadCheckpoint(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        Header header{};
        file.read(reinterpret_cast<char*>(&header), sizeof(header));

        if(!file || header.Magic != CHECKPOINT_MAGIC || header.Version != CHECKPOINT_VERSION) throw std::runtime_error("not an osu-bilstm checkpoint: " + path.string());

        Checkpoint checkpoint;
        checkpoint.State = header.State;
        checkpoint.Shape = header.Shape;
        checkpoint.Scalars = header.Scalars;
        checkpoint.Parameters = readFloats(file, header.Count);
        checkpoint.FirstMoment = readFloats(file, header.Count);
        checkpoint.SecondMoment = readFloats(file, header.Count);

        if(!file) throw std::runtime_error("truncated checkpoint: " + path.string());

        return checkpoint;
    }

    Checkpoint CaptureCheckpoint(const model::BiLstmModel& model, const Progress& progress)
    {
        return {progress, model.Options().Shape, model.Scalars(), model.Parameters(), model.FirstMoment(), model.SecondMoment()};
    }
}
