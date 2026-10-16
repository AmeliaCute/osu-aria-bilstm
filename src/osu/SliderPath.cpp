#include <osu/SliderPath.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace osubilstm::osu
{
    namespace
    {
        constexpr int BEZIER_STEPS_PER_POINT = 12;
        constexpr int ARC_STEPS = 64;
        constexpr int CATMULL_STEPS = 24;
        constexpr double COLLINEAR_EPSILON = 1e-3;
        constexpr double CHORD_ROTATION_RATIO = 0.2;

        PathPoint lerp(const PathPoint& a, const PathPoint& b, double t)
        {
            return {a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t};
        }

        void appendBezier(const std::vector<PathPoint>& controls, std::vector<PathPoint>& path)
        {
            const int steps = std::max(2, BEZIER_STEPS_PER_POINT * static_cast<int>(controls.size()));
            std::vector<PathPoint> work(controls.size());

            for(int step = path.empty() ? 0 : 1; step <= steps; ++step)
            {
                const double t = static_cast<double>(step) / steps;
                work = controls;

                for(size_t n = work.size(); n > 1; --n)
                {
                    for(size_t i = 0; i + 1 < n; ++i) work[i] = lerp(work[i], work[i + 1], t);
                }

                path.push_back(work[0]);
            }
        }

        void bezierPath(const std::vector<PathPoint>& points, std::vector<PathPoint>& path)
        {
            std::vector<PathPoint> segment{points.front()};

            for(size_t i = 1; i < points.size(); ++i)
            {
                segment.push_back(points[i]);
                const bool anchor = i + 1 < points.size() && points[i].X == points[i + 1].X && points[i].Y == points[i + 1].Y;

                if(!anchor && i + 1 < points.size()) continue;

                appendBezier(segment, path);
                segment = {points[i]};

                if(anchor) ++i;
            }
        }

        bool circlePath(const std::vector<PathPoint>& points, std::vector<PathPoint>& path)
        {
            const PathPoint a = points[0];
            const PathPoint b = points[1];
            const PathPoint c = points[2];
            const double determinant = 2.0 * (a.X * (b.Y - c.Y) + b.X * (c.Y - a.Y) + c.X * (a.Y - b.Y));

            if(std::abs(determinant) < COLLINEAR_EPSILON) return false;

            const double aa = a.X * a.X + a.Y * a.Y;
            const double bb = b.X * b.X + b.Y * b.Y;
            const double cc = c.X * c.X + c.Y * c.Y;
            const PathPoint center{(aa * (b.Y - c.Y) + bb * (c.Y - a.Y) + cc * (a.Y - b.Y)) / determinant, (aa * (c.X - b.X) + bb * (a.X - c.X) + cc * (b.X - a.X)) / determinant};
            const double radius = std::hypot(a.X - center.X, a.Y - center.Y);
            const double start = std::atan2(a.Y - center.Y, a.X - center.X);
            double end = std::atan2(c.Y - center.Y, c.X - center.X);
            const bool clockwise = (b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X) < 0.0;
            const double twoPi = 2.0 * std::numbers::pi;

            while(!clockwise && end < start) end += twoPi;
            while(clockwise && end > start) end -= twoPi;

            for(int step = 0; step <= ARC_STEPS; ++step)
            {
                const double angle = start + (end - start) * step / ARC_STEPS;
                path.push_back({center.X + radius * std::cos(angle), center.Y + radius * std::sin(angle)});
            }

            return true;
        }

        void catmullPath(const std::vector<PathPoint>& points, std::vector<PathPoint>& path)
        {
            const int count = static_cast<int>(points.size());

            for(int i = 0; i + 1 < count; ++i)
            {
                const PathPoint p0 = points[std::max(0, i - 1)];
                const PathPoint p1 = points[i];
                const PathPoint p2 = points[i + 1];
                const PathPoint p3 = points[std::min(count - 1, i + 2)];

                for(int step = i == 0 ? 0 : 1; step <= CATMULL_STEPS; ++step)
                {
                    const double t = static_cast<double>(step) / CATMULL_STEPS;
                    const double t2 = t * t;
                    const double t3 = t2 * t;
                    auto blend = [&](double v0, double v1, double v2, double v3) {
                        return 0.5 * (2.0 * v1 + (-v0 + v2) * t + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2 + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * t3);
                    };
                    path.push_back({blend(p0.X, p1.X, p2.X, p3.X), blend(p0.Y, p1.Y, p2.Y, p3.Y)});
                }
            }
        }

        std::vector<PathPoint> fitLength(const std::vector<PathPoint>& raw, double length)
        {
            std::vector<PathPoint> path{raw.front()};
            double travelled = 0.0;

            for(size_t i = 1; i < raw.size(); ++i)
            {
                const double step = std::hypot(raw[i].X - raw[i - 1].X, raw[i].Y - raw[i - 1].Y);

                if(travelled + step >= length && step > 0.0)
                {
                    path.push_back(lerp(raw[i - 1], raw[i], (length - travelled) / step));
                    return path;
                }

                travelled += step;
                path.push_back(raw[i]);
            }

            const PathPoint last = raw.back();
            const PathPoint before = raw.size() > 1 ? raw[raw.size() - 2] : last;
            const double tail = std::hypot(last.X - before.X, last.Y - before.Y);

            if(tail > 0.0 && length > travelled) path.push_back({last.X + (last.X - before.X) / tail * (length - travelled), last.Y + (last.Y - before.Y) / tail * (length - travelled)});

            return path;
        }

        PathPoint sampleAt(const std::vector<PathPoint>& path, const std::vector<double>& cumulative, double distance)
        {
            const auto upper = std::ranges::lower_bound(cumulative, distance);

            if(upper == cumulative.begin()) return path.front();
            if(upper == cumulative.end()) return path.back();

            const size_t i = static_cast<size_t>(upper - cumulative.begin());
            const double span = cumulative[i] - cumulative[i - 1];
            return lerp(path[i - 1], path[i], span > 0.0 ? (distance - cumulative[i - 1]) / span : 0.0);
        }
    }

    std::vector<PathPoint> EvaluateSliderPath(const HitObject& object)
    {
        std::vector<PathPoint> points{{static_cast<double>(object.X), static_cast<double>(object.Y)}};

        for(const ControlPoint& point : object.ControlPoints) points.push_back({point.X, point.Y});

        std::vector<PathPoint> raw;

        if(points.size() < 2) return points;

        if(object.Curve == 'L')
        {
            raw = points;
        }
        else if(object.Curve == 'C')
        {
            catmullPath(points, raw);
        }
        else if(!(object.Curve == 'P' && points.size() == 3 && circlePath(points, raw)))
        {
            bezierPath(points, raw);
        }

        return fitLength(raw, object.Length);
    }

    double PathLength(const std::vector<PathPoint>& path)
    {
        double length = 0.0;

        for(size_t i = 1; i < path.size(); ++i) length += std::hypot(path[i].X - path[i - 1].X, path[i].Y - path[i - 1].Y);

        return length;
    }

    PathSignature NormalizedSignature(const std::vector<PathPoint>& path, double& rotation, double& scale)
    {
        std::vector<double> cumulative{0.0};

        for(size_t i = 1; i < path.size(); ++i) cumulative.push_back(cumulative.back() + std::hypot(path[i].X - path[i - 1].X, path[i].Y - path[i - 1].Y));

        const double length = std::max(cumulative.back(), 1e-6);
        const PathPoint start = path.front();
        const PathPoint end = path.back();
        const double chord = std::hypot(end.X - start.X, end.Y - start.Y);
        const PathPoint early = sampleAt(path, cumulative, 0.1 * length);
        rotation = chord >= CHORD_ROTATION_RATIO * length ? std::atan2(end.Y - start.Y, end.X - start.X) : std::atan2(early.Y - start.Y, early.X - start.X);
        scale = length;
        const double cosine = std::cos(-rotation);
        const double sine = std::sin(-rotation);
        PathSignature signature{};

        for(int k = 0; k < PATH_SAMPLES; ++k)
        {
            const PathPoint point = sampleAt(path, cumulative, length * k / (PATH_SAMPLES - 1));
            const double dx = (point.X - start.X) / length;
            const double dy = (point.Y - start.Y) / length;
            signature[2 * k] = static_cast<float>(dx * cosine - dy * sine);
            signature[2 * k + 1] = static_cast<float>(dx * sine + dy * cosine);
        }

        return signature;
    }
}
