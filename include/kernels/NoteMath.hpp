#pragma once

#include <core/Config.hpp>
#include <core/PackFormat.hpp>

#include <cuda_runtime.h>

#include <math.h>
#include <math_constants.h>

namespace osubilstm::kernels
{
    struct PlacedNote
    {
        int Frame;
        int Type;
        double HeadX;
        double HeadY;
        double ExitX;
        double ExitY;
    };

    __host__ __device__ inline double ClampRange(double value, double low, double high)
    {
        return fmin(fmax(value, low), high);
    }

    __host__ __device__ inline float EncodeRelative(int offsetPx)
    {
        return static_cast<float>(ClampRange(0.5 + offsetPx / (2.0 * config::SLIDER_REL_RANGE_PX), 0.0, 1.0));
    }

    __host__ __device__ inline double DecodeRelative(double head, float encoded, double maxPx)
    {
        return ClampRange(head + (encoded - 0.5) * 2.0 * config::SLIDER_REL_RANGE_PX, 0.0, maxPx);
    }

    __host__ __device__ inline float StoredCoordinate(int value, double maxPx, bool flip)
    {
        const float normalized = static_cast<float>(value / maxPx);
        return flip ? 1.0f - normalized : normalized;
    }

    __host__ __device__ inline float StoredControl(const pack::SliderGeometry* geometry, int index, bool flip)
    {
        const float encoded = geometry ? EncodeRelative(geometry->Ctrl[index]) : 0.0f;
        return flip ? 1.0f - encoded : encoded;
    }

    __host__ __device__ inline PlacedNote DecodeNote(const pack::NoteEvent& event, const pack::SliderGeometry* geometry, bool flipX, bool flipY)
    {
        constexpr int LAST_CONTROL = 2 * (config::N_BEZIER_PTS - 1);
        PlacedNote note;
        note.Frame = static_cast<int>(event.Frame);
        note.Type = pack::PrimaryType(event.TypeMask);
        note.HeadX = StoredCoordinate(event.X, config::OSU_X_MAX, flipX) * config::OSU_X_MAX;
        note.HeadY = StoredCoordinate(event.Y, config::OSU_Y_MAX, flipY) * config::OSU_Y_MAX;
        note.ExitX = note.HeadX;
        note.ExitY = note.HeadY;

        if(note.Type == pack::NOTE_SPINNER)
        {
            note.ExitX = config::OSU_X_MAX / 2.0;
            note.ExitY = config::OSU_Y_MAX / 2.0;
        }

        if(note.Type != pack::NOTE_SLIDER) return note;

        note.ExitX = DecodeRelative(note.HeadX, StoredControl(geometry, LAST_CONTROL, flipX), config::OSU_X_MAX);
        note.ExitY = DecodeRelative(note.HeadY, StoredControl(geometry, LAST_CONTROL + 1, flipY), config::OSU_Y_MAX);
        return note;
    }

    struct MovementCode
    {
        int DistBin;
        int AngleBin;
        bool PositionValid;
        bool AngleValid;
    };

    struct SliderCode
    {
        int DirectionBin;
        int LengthBin;
        bool ShapeValid;
        float Shape[config::N_SHAPE];
    };

    struct NoteContextView
    {
        bool HasPrevious;
        double ExitX;
        double ExitY;
        double ReferenceAngle;
    };

    __host__ __device__ inline int AngleBin(double angle)
    {
        constexpr double TWO_PI = 2.0 * CUDART_PI;
        constexpr double BIN_WIDTH = TWO_PI / config::N_ANGLE_BINS;
        angle -= TWO_PI * floor(angle / TWO_PI);
        return static_cast<int>(llround(angle / BIN_WIDTH)) % config::N_ANGLE_BINS;
    }

    __host__ __device__ inline int DistBin(double pixels)
    {
        if(pixels < config::STACK_PX) return 0;

        const int bin = 1 + static_cast<int>((pixels - config::STACK_PX) / config::DIST_BIN_PX);
        return bin < config::N_DIST_BINS - 1 ? bin : config::N_DIST_BINS - 1;
    }

    __host__ __device__ inline MovementCode EncodeMovement(const NoteContextView& context, double headX, double headY, int type)
    {
        MovementCode code{0, 0, context.HasPrevious && type != pack::NOTE_SPINNER, false};

        if(!code.PositionValid) return code;

        const double dx = headX - context.ExitX;
        const double dy = headY - context.ExitY;
        const double distance = hypot(dx, dy);
        code.DistBin = DistBin(distance);
        code.AngleValid = distance >= config::STACK_PX;

        if(!code.AngleValid) return code;

        code.AngleBin = AngleBin(atan2(dy, dx) - context.ReferenceAngle);
        return code;
    }

    __host__ __device__ inline double HeadDirection(const NoteContextView& context, double headX, double headY)
    {
        const double dx = headX - context.ExitX;
        const double dy = headY - context.ExitY;

        if(context.HasPrevious && hypot(dx, dy) >= config::STACK_PX) return atan2(dy, dx);

        return context.ReferenceAngle;
    }

    __host__ __device__ inline float EncodeShapeValue(double value, double low, double high)
    {
        return static_cast<float>(ClampRange((value - low) / (high - low), 0.0, 1.0));
    }

    __host__ __device__ inline SliderCode EncodeSlider(const NoteContextView& context, const PlacedNote& note, const pack::SliderGeometry* geometry, bool flipX, bool flipY)
    {
        constexpr int LAST = config::N_BEZIER_PTS - 1;
        double controlX[config::N_BEZIER_PTS];
        double controlY[config::N_BEZIER_PTS];

        for(int i = 0; i < config::N_BEZIER_PTS; ++i)
        {
            controlX[i] = DecodeRelative(note.HeadX, StoredControl(geometry, 2 * i, flipX), config::OSU_X_MAX);
            controlY[i] = DecodeRelative(note.HeadY, StoredControl(geometry, 2 * i + 1, flipY), config::OSU_Y_MAX);
        }

        SliderCode code{};
        const double endX = controlX[LAST] - note.HeadX;
        const double endY = controlY[LAST] - note.HeadY;
        const double length = hypot(endX, endY);
        code.LengthBin = DistBin(length);
        code.ShapeValid = length >= config::STACK_PX;

        if(!code.ShapeValid) return code;

        const double endDirection = atan2(endY, endX);
        const double cosine = cos(-endDirection);
        const double sine = sin(-endDirection);
        code.DirectionBin = AngleBin(endDirection - HeadDirection(context, note.HeadX, note.HeadY));

        for(int i = 0; i < LAST; ++i)
        {
            const double vx = controlX[i] - note.HeadX;
            const double vy = controlY[i] - note.HeadY;
            code.Shape[2 * i] = EncodeShapeValue((vx * cosine - vy * sine) / length, config::SHAPE_X_LO, config::SHAPE_X_HI);
            code.Shape[2 * i + 1] = EncodeShapeValue((vx * sine + vy * cosine) / length, config::SHAPE_Y_LO, config::SHAPE_Y_HI);
        }

        return code;
    }

    struct CurveSignature
    {
        float Points[2 * config::SHAPE_SIGNATURE_POINTS];
    };

    __host__ __device__ inline void EvaluateBezier(const float* controlX, const float* controlY, float t, float& x, float& y)
    {
        float px[5];
        float py[5];

        for(int i = 0; i < 5; ++i)
        {
            px[i] = controlX[i];
            py[i] = controlY[i];
        }

        for(int n = 4; n > 0; --n)
        {
            for(int i = 0; i < n; ++i)
            {
                px[i] += t * (px[i + 1] - px[i]);
                py[i] += t * (py[i + 1] - py[i]);
            }
        }

        x = px[0];
        y = py[0];
    }

    __host__ __device__ inline CurveSignature SignatureOf(const float* u, const float* v)
    {
        constexpr int STEPS = 48;
        const float controlX[5] = {0.0f, u[0], u[1], u[2], 1.0f};
        const float controlY[5] = {0.0f, v[0], v[1], v[2], 0.0f};
        float curveX[STEPS + 1];
        float curveY[STEPS + 1];
        float length[STEPS + 1];

        for(int k = 0; k <= STEPS; ++k)
        {
            EvaluateBezier(controlX, controlY, static_cast<float>(k) / STEPS, curveX[k], curveY[k]);
            length[k] = k == 0 ? 0.0f : length[k - 1] + hypotf(curveX[k] - curveX[k - 1], curveY[k] - curveY[k - 1]);
        }

        CurveSignature signature{};
        int segment = 0;

        for(int j = 0; j < config::SHAPE_SIGNATURE_POINTS; ++j)
        {
            const float target = length[STEPS] * (j + 1) / (config::SHAPE_SIGNATURE_POINTS + 1);

            while(segment < STEPS - 1 && length[segment + 1] < target) ++segment;

            const float span = fmaxf(length[segment + 1] - length[segment], 1e-9f);
            const float blend = fminf(fmaxf((target - length[segment]) / span, 0.0f), 1.0f);
            signature.Points[2 * j] = curveX[segment] + blend * (curveX[segment + 1] - curveX[segment]);
            signature.Points[2 * j + 1] = curveY[segment] + blend * (curveY[segment + 1] - curveY[segment]);
        }

        return signature;
    }

    __host__ __device__ inline CurveSignature SignatureOfEncoded(const float* encoded)
    {
        float u[3];
        float v[3];

        for(int i = 0; i < 3; ++i)
        {
            u[i] = static_cast<float>(config::SHAPE_X_LO + encoded[2 * i] * (config::SHAPE_X_HI - config::SHAPE_X_LO));
            v[i] = static_cast<float>(config::SHAPE_Y_LO + encoded[2 * i + 1] * (config::SHAPE_Y_HI - config::SHAPE_Y_LO));
        }

        return SignatureOf(u, v);
    }

    __host__ __device__ inline int NearestShapeClass(const float* encoded, const CurveSignature* prototypes)
    {
        const CurveSignature signature = SignatureOfEncoded(encoded);
        int best = 0;
        float bestDistance = 3.4e38f;

        for(int k = 0; k < config::N_SHAPE_CLASSES; ++k)
        {
            float distance = 0.0f;

            for(int i = 0; i < 2 * config::SHAPE_SIGNATURE_POINTS; ++i) distance += (signature.Points[i] - prototypes[k].Points[i]) * (signature.Points[i] - prototypes[k].Points[i]);

            if(distance >= bestDistance) continue;

            bestDistance = distance;
            best = k;
        }

        return best;
    }
}
