#include <data/BatchAssembler.hpp>
#include <data/DeviceDataset.hpp>
#include <data/WindowSampler.hpp>
#include <gpu/Check.hpp>
#include <gpu/Stream.hpp>
#include <pack/PackReader.hpp>
#include <tests/PackFixture.hpp>
#include <tests/ReferenceData.hpp>

#include <cmath>
#include <dataset/NoteContext.hpp>
#include <dataset/SliderShapes.hpp>
#include <format>
#include <iostream>

namespace
{
    namespace bl = osubilstm;
    constexpr int BATCH = 64;
    constexpr int STEPS = 6;
    constexpr int STORED_ROWS = 21;
    constexpr int TARGET_ROWS = bl::config::MODEL_TARGET_SIZE;

    struct ReferenceSong
    {
        std::string Id;
        std::vector<dataset::PlacedNote> Notes;
        bl::tests::ReferenceMatrix Stored;
    };

    std::vector<dataset::PlacedNote> placedNotes(const bl::tests::ReferenceDiff& diff)
    {
        std::vector<dataset::PlacedNote> notes;

        for(const bl::tests::ReferenceNote& source : diff.Notes)
        {
            dataset::PlacedNote note;
            note.frame = source.Frame;
            note.type = static_cast<dataset::NoteType>(source.Type);
            note.headX = source.HeadX;
            note.headY = source.HeadY;
            note.exitX = source.ExitX;
            note.exitY = source.ExitY;
            note.hasHs = (source.HitSound & 1) != 0;
            note.newCombo = (source.HitSound & 2) != 0;
            note.additions = source.Additions;
            note.normalSet = source.NormalSet;
            note.additionSet = source.AdditionSet;
            notes.push_back(note);
        }

        return notes;
    }

    dataset::PlacedNote mirrored(dataset::PlacedNote note, bool flipX, bool flipY)
    {
        if(flipX)
        {
            note.headX = config::OSU_X_MAX - note.headX;
            note.exitX = config::OSU_X_MAX - note.exitX;
        }

        if(!flipY) return note;

        note.headY = config::OSU_Y_MAX - note.headY;
        note.exitY = config::OSU_Y_MAX - note.exitY;
        return note;
    }

    std::vector<float> storedWindow(const bl::tests::ReferenceMatrix& stored, int start, int actual, int window, bool flipX, bool flipY)
    {
        std::vector<float> columns(static_cast<size_t>(window) * STORED_ROWS, 0.0f);

        for(int u = 0; u < actual; ++u)
        {
            float* column = columns.data() + static_cast<size_t>(u) * STORED_ROWS;

            for(int row = 0; row < STORED_ROWS; ++row) column[row] = stored.At(row, start + u);

            if(column[0] <= 0.5f) continue;

            if(flipX) column[4] = 1.0f - column[4];
            if(flipY) column[5] = 1.0f - column[5];

            for(int i = 0; i < config::N_BEZIER_PTS; ++i)
            {
                if(flipX) column[6 + 2 * i] = 1.0f - column[6 + 2 * i];
                if(flipY) column[7 + 2 * i] = 1.0f - column[7 + 2 * i];
            }
        }

        return columns;
    }

    void writeSlider(const dataset::NoteContext& context, const dataset::PlacedNote& note, const float* column, float* out)
    {
        const dataset::SliderShape shape = context.EncodeSlider(note.headX, note.headY, dataset::NoteContext::StoredControlPoints(column, note.headX, note.headY));
        out[config::OUT_SLEN + shape.lenBin] = 1.0f;
        out[config::OUT_SDUR] = column[6 + 2 * config::N_BEZIER_PTS];

        if(!shape.shapeValid) return;

        out[config::OUT_SDIR + shape.dirBin] = 1.0f;

        for(int k = 0; k < config::N_SHAPE; ++k) out[config::OUT_SHAPE + k] = shape.shape[k];

        out[config::OUT_SHAPECLS + dataset::NearestShapeClass(shape.shape.data())] = 1.0f;
        out[config::TGT_SHAPE_MASK] = 1.0f;
    }

    void writeNote(const dataset::NoteContext& context, const float* column, int frame, float* out)
    {
        const dataset::PlacedNote note = dataset::NoteContext::FromStoredColumn(column, frame, STORED_ROWS);
        const dataset::Movement movement = context.Encode(note.headX, note.headY, note.type);
        out[config::OUT_NOTE] = 1.0f;

        for(int k = 0; k < 3; ++k) out[config::OUT_TYPE + k] = column[1 + k];

        out[config::OUT_DIST + movement.distBin] = 1.0f;

        if(movement.angleValid) out[config::OUT_ANGLE + movement.angleBin] = 1.0f;

        out[config::TGT_POS_MASK] = movement.posValid ? 1.0f : 0.0f;
        out[config::TGT_ANGLE_MASK] = movement.angleValid ? 1.0f : 0.0f;
        out[config::OUT_NC] = note.newCombo ? 1.0f : 0.0f;

        for(int k = 0; k < config::N_ADDITIONS; ++k) out[config::OUT_ADD + k] = ((note.additions >> k) & 1) ? 1.0f : 0.0f;

        out[config::OUT_NSET + note.normalSet] = 1.0f;
        out[config::OUT_ASET + note.additionSet] = 1.0f;
        out[config::TGT_HS_MASK] = 1.0f;

        if(note.type == dataset::NoteType::Slider) writeSlider(context, note, column, out);
    }

    std::vector<float> referenceTargets(const ReferenceSong& song, const bl::kernels::WindowState& state, int window)
    {
        const bool flipX = (state.Flags & bl::kernels::WINDOW_FLIP_X) != 0;
        const bool flipY = (state.Flags & bl::kernels::WINDOW_FLIP_Y) != 0;
        const std::vector<float> stored = storedWindow(song.Stored, static_cast<int>(state.Start), state.Actual, window, flipX, flipY);
        std::vector<float> dense(static_cast<size_t>(window) * TARGET_ROWS, 0.0f);
        dataset::NoteContext context;
        size_t next = 0;

        for(int u = 0; u < state.Actual; ++u)
        {
            const int frame = static_cast<int>(state.Start) + u;

            while(next < song.Notes.size() && song.Notes[next].frame <= frame - config::CONTEXT_LAG) context.Push(mirrored(song.Notes[next++], flipX, flipY));

            const float* column = stored.data() + static_cast<size_t>(u) * STORED_ROWS;

            if(column[0] <= 0.5f) continue;

            writeNote(context, column, frame, dense.data() + static_cast<size_t>(u) * TARGET_ROWS);
        }

        return dense;
    }

    std::map<uint32_t, ReferenceSong> referenceSongs(const bl::pack::PackReader& pack)
    {
        const std::filesystem::path processed = bl::tests::ProcessedDirectory();
        std::set<std::string> names;

        for(const bl::pack::SetRecord& set : pack.Sets()) names.emplace(pack.String(set.Name));

        const std::map<std::string, bl::tests::ReferenceDiff> index = bl::tests::LoadSongIndex(processed / "song_index.bin", names);
        std::map<uint32_t, ReferenceSong> songs;

        for(const auto& [id, diff] : index)
        {
            const std::string setName = id.substr(0, id.rfind("_d"));

            for(const bl::pack::SetRecord& set : pack.Sets())
            {
                if(pack.String(set.Name) != setName) continue;

                const bl::pack::DiffRecord* match = bl::tests::MatchDiff(pack, set, diff);

                if(match) songs[static_cast<uint32_t>(match - pack.Diffs().data())] = {id, placedNotes(diff), bl::tests::LoadMatrix(processed / (id + ".tgt.bin"))};
            }
        }

        return songs;
    }
}

int main()
{
    if(!bl::tests::ReferenceDataAvailable())
    {
        std::cout << "target parity: reference data not found, skipped\n";
        return bl::tests::SKIPPED;
    }

    bl::tests::Checker checker;
    const std::filesystem::path directory = bl::tests::FixturePack(40);
    const bl::pack::PackReader pack(directory);
    const bl::data::DeviceDataset dataset(pack, directory, bl::data::Residency::Automatic, 1u << 30);
    const std::map<uint32_t, ReferenceSong> songs = referenceSongs(pack);
    bl::data::SamplerOptions options;
    options.Part = bl::data::Split::All;
    options.Seed = 5;
    bl::data::WindowSampler sampler(pack, options);
    const std::vector<bl::kernels::WindowRef> windows = sampler.NextEpoch();
    bl::kernels::BatchLayout layout;
    layout.Batch = BATCH;
    bl::data::BatchAssembler assembler(dataset, layout, bl::kernels::Precision::Float32, windows.size());
    bl::gpu::Stream stream;
    assembler.SetWindows(windows, stream.Get());
    bl::gpu::DeviceBuffer<int> step(1);
    bl::gpu::DeviceBuffer<float> dense(static_cast<size_t>(BATCH) * layout.Window * TARGET_ROWS);
    bl::kernels::AugmentSettings augment;
    augment.Enabled = 1;
    augment.NoiseProbability = 0.0f;
    augment.JitterProbability = 0.0f;
    augment.DraftProbability = 1.0f;
    augment.FixProbability = 0.0f;
    augment.TrainKnownNotes = 1;
    augment.Seed = 11;
    size_t noteFrames = 0;
    size_t mismatchedFrames = 0;
    size_t comparedWindows = 0;
    size_t mirroredWindows = 0;
    double worstValue = 0.0;

    for(int s = 0; s < STEPS; ++s)
    {
        bl::gpu::ThrowIfFailed(cudaMemcpyAsync(step.Data(), &s, sizeof(int), cudaMemcpyHostToDevice, stream.Get()), "step");
        assembler.Record(step.Data(), augment, stream.Get());
        bl::kernels::LaunchExpandTargets(assembler.Targets(), layout, dense.Data(), stream.Get());
        std::vector<float> ours(dense.Size());
        std::vector<bl::kernels::WindowState> states(BATCH);
        bl::gpu::ThrowIfFailed(cudaMemcpyAsync(ours.data(), dense.Data(), dense.Bytes(), cudaMemcpyDeviceToHost, stream.Get()), "download targets");
        bl::gpu::ThrowIfFailed(cudaMemcpyAsync(states.data(), assembler.States(), states.size() * sizeof(bl::kernels::WindowState), cudaMemcpyDeviceToHost, stream.Get()), "download states");
        stream.Synchronize();

        for(int b = 0; b < BATCH; ++b)
        {
            const auto song = songs.find(states[b].Diff);

            if(song == songs.end()) continue;

            ++comparedWindows;
            mirroredWindows += (states[b].Flags & (bl::kernels::WINDOW_FLIP_X | bl::kernels::WINDOW_FLIP_Y)) ? 1 : 0;
            const std::vector<float> expected = referenceTargets(song->second, states[b], layout.Window);

            for(int u = 0; u < layout.Window; ++u)
            {
                const float* left = ours.data() + (static_cast<size_t>(b) * layout.Window + u) * TARGET_ROWS;
                const float* right = expected.data() + static_cast<size_t>(u) * TARGET_ROWS;
                double frameWorst = 0.0;

                for(int row = 0; row < TARGET_ROWS; ++row) frameWorst = std::max(frameWorst, static_cast<double>(std::abs(left[row] - right[row])));

                noteFrames += right[0] > 0.5f ? 1 : 0;
                mismatchedFrames += frameWorst > 2e-5 ? 1 : 0;
                worstValue = frameWorst > 2e-5 ? worstValue : std::max(worstValue, frameWorst);
            }
        }
    }

    std::cout << std::format("windows compared {} ({} mirrored), note frames {}, mismatched frames {}, worst continuous error {:.2e}\n", comparedWindows, mirroredWindows, noteFrames, mismatchedFrames, worstValue);
    checker.Expect(comparedWindows >= BATCH * STEPS * 9 / 10 && mirroredWindows > 0, "most windows map to an osu-lstm diff, some mirrored");
    checker.Expect(mismatchedFrames * 1000 <= noteFrames, "GPU scatter targets equal osu-lstm load_window on at least 99.9% of note frames");
    return checker.Finish("target parity");
}
