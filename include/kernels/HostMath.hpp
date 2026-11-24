#pragma once

#include <core/PackFormat.hpp>

namespace osubilstm::kernels
{
    struct HostNote
    {
        int Frame;
        int Type;
        double HeadX;
        double HeadY;
        double ExitX;
        double ExitY;
    };

    double FrameTimeMsHost(int frame);
    int MetricLevelHost(double beatLength, double offsetMs, int meter, double timeMs);
    void ConditioningRowsHost(const pack::TimingRecord* records, int count, const pack::DiffRecord& diff, int frame, float* rows);
    void ShapePrototypeSignatures(float* signatures);
    void ShapePrototypeControls(float* controls);
    HostNote DecodeNoteHost(const pack::NoteEvent& event, const pack::SliderGeometry* geometry);
}
