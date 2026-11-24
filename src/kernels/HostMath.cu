#include <kernels/ConditioningMath.hpp>
#include <kernels/HostMath.hpp>
#include <kernels/NoteMath.hpp>

namespace osubilstm::kernels
{
    namespace
    {
        struct SignatureSink
        {
            float* Signatures;
            int Count = 0;

            void Add(float u1, float v1, float u2, float v2, float u3, float v3)
            {
                const float u[3] = {u1, u2, u3};
                const float v[3] = {v1, v2, v3};
                const CurveSignature signature = SignatureOf(u, v);

                for(int i = 0; i < 2 * config::SHAPE_SIGNATURE_POINTS; ++i) Signatures[Count * 2 * config::SHAPE_SIGNATURE_POINTS + i] = signature.Points[i];

                ++Count;
            }
        };

        struct ControlSink
        {
            float* Controls;
            int Count = 0;

            void Add(float u1, float v1, float u2, float v2, float u3, float v3)
            {
                const float values[config::N_SHAPE] = {u1, v1, u2, v2, u3, v3};

                for(int i = 0; i < config::N_SHAPE; ++i) Controls[Count * config::N_SHAPE + i] = values[i];

                ++Count;
            }
        };

        template <typename Sink>
        void buildPrototypes(Sink& sink)
        {
            constexpr float ARC_SAGITTAS[4] = {0.12f, 0.25f, 0.4f, 0.6f};
            constexpr float S_AMPLITUDES[2] = {0.25f, 0.5f};
            constexpr float SIDES[2] = {1.0f, -1.0f};
            sink.Add(0.25f, 0.0f, 0.5f, 0.0f, 0.75f, 0.0f);

            for(float sagitta : ARC_SAGITTAS)
            {
                for(float side : SIDES)
                {
                    const float peak = side * sagitta / 0.75f;
                    sink.Add(0.25f, 0.75f * peak, 0.5f, peak, 0.75f, 0.75f * peak);
                }
            }

            for(float amplitude : S_AMPLITUDES)
            {
                for(float side : SIDES) sink.Add(0.25f, side * amplitude, 0.5f, 0.0f, 0.75f, -side * amplitude);
            }

            for(float side : SIDES) sink.Add(0.25f, side * 0.5f, 0.5f, side * 0.25f, 0.75f, 0.0f);

            for(float side : SIDES) sink.Add(0.25f, 0.0f, 0.5f, side * 0.25f, 0.75f, side * 0.5f);

            for(float side : SIDES) sink.Add(-0.15f, side * 0.75f, 0.5f, side * 1.0f, 1.15f, side * 0.75f);
        }
    }

    void ShapePrototypeSignatures(float* signatures)
    {
        SignatureSink sink{signatures};
        buildPrototypes(sink);
    }

    void ShapePrototypeControls(float* controls)
    {
        ControlSink sink{controls};
        buildPrototypes(sink);
    }

    double FrameTimeMsHost(int frame)
    {
        return FrameTimeMs(frame);
    }

    int MetricLevelHost(double beatLength, double offsetMs, int meter, double timeMs)
    {
        return MetricLevel({beatLength, offsetMs, meter, false, true}, timeMs);
    }

    void ConditioningRowsHost(const pack::TimingRecord* records, int count, const pack::DiffRecord& diff, int frame, float* rows)
    {
        ConditioningRows(records, count, diff, frame, rows);
    }

    HostNote DecodeNoteHost(const pack::NoteEvent& event, const pack::SliderGeometry* geometry)
    {
        const PlacedNote note = DecodeNote(event, geometry, false, false);
        return {note.Frame, note.Type, note.HeadX, note.HeadY, note.ExitX, note.ExitY};
    }
}
