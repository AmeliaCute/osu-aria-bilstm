#include <kernels/HostMath.hpp>
#include <osu/SliderPath.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <infer/Placement.hpp>
#include <numbers>

namespace osubilstm::infer
{
    namespace
    {
        constexpr double TWO_PI = 2.0 * std::numbers::pi;
        constexpr double ANGLE_BIN_WIDTH = TWO_PI / config::N_ANGLE_BINS;
        constexpr double ARGMAX_TEMPERATURE = 0.05;
        constexpr double MIN_SLIDER_ROOM_BEATS = 0.5;
        constexpr double SLIDER_GAP_BEATS = 0.25;
        constexpr double MIN_SPINNER_GAP_BEATS = 3.0;
        constexpr double SPINNER_TAIL_BEATS = 1.0;
        constexpr double SPINNER_MAX_BEATS = 16.0;
        constexpr int SLIDER_ATTEMPTS = 8;
        constexpr int BEZIER_STEPS = 64;
        constexpr double PIXELS_PER_BEAT = 100.0;
        constexpr double FIRST_NOTE_MARGIN_X = 128.0;
        constexpr double FIRST_NOTE_MARGIN_Y = 96.0;
        constexpr double LOG_FLOOR = 1e-9;
        constexpr double HITSOUND_TEMPERATURE = 0.05;
        constexpr double GRID_EPSILON_BEATS = 1e-6;

        std::vector<double> softmax(const float* logits, int count)
        {
            const double largest = *std::max_element(logits, logits + count);
            std::vector<double> probabilities(static_cast<size_t>(count));
            double sum = 0.0;

            for(int k = 0; k < count; ++k) sum += probabilities[k] = std::exp(logits[k] - largest);
            for(double& p : probabilities) p /= sum;

            return probabilities;
        }

        double sigmoid(double value)
        {
            return 1.0 / (1.0 + std::exp(-value));
        }

        int sampleIndex(const std::vector<double>& probabilities, const std::vector<char>& valid, double temperature, std::mt19937& random)
        {
            std::vector<double> weights(probabilities.size(), 0.0);
            int best = -1;
            double sum = 0.0;

            for(size_t k = 0; k < probabilities.size(); ++k)
            {
                if(!valid[k]) continue;

                weights[k] = std::pow(std::max(probabilities[k], 1e-12), 1.0 / std::max(temperature, ARGMAX_TEMPERATURE));
                sum += weights[k];
                best = best < 0 || weights[k] > weights[best] ? static_cast<int>(k) : best;
            }

            if(sum <= 0.0) return -1;
            if(temperature <= ARGMAX_TEMPERATURE) return best;

            return std::discrete_distribution<int>(weights.begin(), weights.end())(random);
        }

        bool sampleFlag(double probability, double temperature, std::mt19937& random)
        {
            probability = std::clamp(probability, 1e-9, 1.0 - 1e-9);

            if(temperature <= ARGMAX_TEMPERATURE) return probability >= 0.5;

            const double yes = std::pow(probability, 1.0 / temperature);
            const double no = std::pow(1.0 - probability, 1.0 / temperature);
            return std::uniform_real_distribution<double>(0.0, 1.0)(random) < yes / (yes + no);
        }

        bool inside(double x, double y)
        {
            return x >= 0.0 && x <= config::OSU_X_MAX && y >= 0.0 && y <= config::OSU_Y_MAX;
        }

        double distanceFromBin(int bin, double fraction)
        {
            return bin <= 0 ? 0.0 : config::STACK_PX + (bin - 1 + fraction) * config::DIST_BIN_PX;
        }

        int angleBinOf(double angle)
        {
            angle -= TWO_PI * std::floor(angle / TWO_PI);
            return static_cast<int>(std::lround(angle / ANGLE_BIN_WIDTH)) % config::N_ANGLE_BINS;
        }

        double logOf(double probability)
        {
            return std::log(std::max(probability, LOG_FLOOR));
        }

        const std::array<float, config::N_SHAPE_CLASSES * config::N_SHAPE>& prototypeControls()
        {
            static const std::array<float, config::N_SHAPE_CLASSES * config::N_SHAPE> controls = [] {
                std::array<float, config::N_SHAPE_CLASSES * config::N_SHAPE> values{};
                kernels::ShapePrototypeControls(values.data());
                return values;
            }();
            return controls;
        }

        double bezierLength(const std::vector<osu::ControlPoint>& points)
        {
            double length = 0.0;
            double previousX = points.front().X;
            double previousY = points.front().Y;
            std::vector<osu::ControlPoint> work(points.size());

            for(int step = 1; step <= BEZIER_STEPS; ++step)
            {
                const double t = static_cast<double>(step) / BEZIER_STEPS;
                work = points;

                for(size_t n = work.size(); n > 1; --n)
                {
                    for(size_t i = 0; i + 1 < n; ++i) work[i] = {work[i].X + t * (work[i + 1].X - work[i].X), work[i].Y + t * (work[i + 1].Y - work[i].Y)};
                }

                length += std::hypot(work[0].X - previousX, work[0].Y - previousY);
                previousX = work[0].X;
                previousY = work[0].Y;
            }

            return length;
        }

        int chooseType(const float* row, const NoteSlot& slot, double beatMs, double temperature, std::mt19937& random, double& logProbability)
        {
            const std::vector<double> probabilities = softmax(row + config::OUT_TYPE, 3);
            const double gapBeats = (slot.NextTimeMs - slot.TimeMs) / beatMs + GRID_EPSILON_BEATS;
            const std::vector<char> valid{1, static_cast<char>(gapBeats >= MIN_SLIDER_ROOM_BEATS), static_cast<char>(gapBeats >= MIN_SPINNER_GAP_BEATS)};
            const int type = std::max(0, sampleIndex(probabilities, valid, temperature, random));
            logProbability += logOf(probabilities[type]);
            return type;
        }

        void placeHead(const float* row, const PlacementContext& context, double temperature, std::mt19937& random, double& logProbability, double& headX, double& headY)
        {
            std::uniform_real_distribution<double> unit(0.0, 1.0);

            if(!context.HasPrevious)
            {
                headX = FIRST_NOTE_MARGIN_X + unit(random) * (config::OSU_X_MAX - 2.0 * FIRST_NOTE_MARGIN_X);
                headY = FIRST_NOTE_MARGIN_Y + unit(random) * (config::OSU_Y_MAX - 2.0 * FIRST_NOTE_MARGIN_Y);
                return;
            }

            auto reach = [&](double distance, int bin) {
                const double direction = context.ReferenceAngle + bin * ANGLE_BIN_WIDTH;
                return inside(context.ExitX + distance * std::cos(direction), context.ExitY + distance * std::sin(direction));
            };
            const std::vector<double> distances = softmax(row + config::OUT_DIST, config::N_DIST_BINS);
            std::vector<char> validDistance(config::N_DIST_BINS, 0);
            validDistance[0] = 1;

            for(int k = 1; k < config::N_DIST_BINS; ++k)
            {
                for(int b = 0; b < config::N_ANGLE_BINS && !validDistance[k]; ++b) validDistance[k] = reach(distanceFromBin(k, 0.5), b) ? 1 : 0;
            }

            const int distanceBin = std::max(0, sampleIndex(distances, validDistance, temperature, random));
            logProbability += logOf(distances[distanceBin]);
            headX = context.ExitX;
            headY = context.ExitY;

            if(distanceBin == 0) return;

            const double distance = distanceFromBin(distanceBin, 0.5);
            const std::vector<double> angles = softmax(row + config::OUT_ANGLE, config::N_ANGLE_BINS);
            std::vector<char> validAngle(config::N_ANGLE_BINS, 0);

            for(int b = 0; b < config::N_ANGLE_BINS; ++b) validAngle[b] = reach(distance, b) ? 1 : 0;

            const int angleBin = sampleIndex(angles, validAngle, temperature, random);

            if(angleBin < 0) return;

            logProbability += logOf(angles[angleBin]);
            const double jitter = (unit(random) - 0.5) * 0.5 * ANGLE_BIN_WIDTH;
            const double spread = distanceFromBin(distanceBin, unit(random)) - distance;
            const double direction = context.ReferenceAngle + angleBin * ANGLE_BIN_WIDTH + jitter;
            headX = std::clamp(context.ExitX + (distance + spread) * std::cos(direction), 0.0, config::OSU_X_MAX);
            headY = std::clamp(context.ExitY + (distance + spread) * std::sin(direction), 0.0, config::OSU_Y_MAX);
        }

        std::array<float, config::N_SHAPE> sliderShape(const float* row, double temperature, std::mt19937& random)
        {
            const std::vector<double> classes = softmax(row + config::OUT_SHAPECLS, config::N_SHAPE_CLASSES);
            const int prototype = sampleIndex(classes, std::vector<char>(config::N_SHAPE_CLASSES, 1), temperature, random);
            std::array<float, config::N_SHAPE> shape{};

            for(int k = 0; k < config::N_SHAPE; ++k) shape[k] = prototypeControls()[static_cast<size_t>(prototype) * config::N_SHAPE + k];

            return shape;
        }

        bool sliderCurve(double headX, double headY, double direction, double length, const std::array<float, config::N_SHAPE>& shape, std::vector<osu::ControlPoint>& curve)
        {
            const double cosine = std::cos(direction);
            const double sine = std::sin(direction);
            std::vector<osu::ControlPoint> points{{headX, headY}};

            for(int i = 0; i < config::N_BEZIER_PTS; ++i)
            {
                const double u = i + 1 == config::N_BEZIER_PTS ? 1.0 : shape[2 * i];
                const double v = i + 1 == config::N_BEZIER_PTS ? 0.0 : shape[2 * i + 1];
                points.push_back({u * cosine - v * sine, u * sine + v * cosine});
            }

            for(size_t i = 1; i < points.size(); ++i) points[i] = {headX + points[i].X, headY + points[i].Y};

            const double unitLength = bezierLength(points);

            if(unitLength <= 1e-6) return false;

            const double scale = length / unitLength;
            curve.clear();

            for(size_t i = 1; i < points.size(); ++i)
            {
                const osu::ControlPoint point{headX + (points[i].X - headX) * scale, headY + (points[i].Y - headY) * scale};

                if(!inside(point.X, point.Y)) return false;

                curve.push_back(point);
            }

            return true;
        }

        double headDirection(const PlacementContext& context, double headX, double headY)
        {
            if(context.HasPrevious && std::hypot(headX - context.ExitX, headY - context.ExitY) >= config::STACK_PX) return std::atan2(headY - context.ExitY, headX - context.ExitX);

            return context.ReferenceAngle;
        }

        double sliderEnd(const float* row, const NoteSlot& slot, const std::vector<TempoSection>& sections, double beatMs, const PlacementSettings& settings)
        {
            const double predicted = sigmoid(row[config::OUT_SDUR]) * config::SLIDER_BEATS_MAX * beatMs;
            const double latest = slot.NextTimeMs - SLIDER_GAP_BEATS * beatMs;
            const double end = std::min(SnapToGrid(slot.TimeMs + std::max(predicted, SLIDER_GAP_BEATS * beatMs), sections, settings.MaxDivisor), latest);
            return end - slot.TimeMs >= SLIDER_GAP_BEATS * beatMs - 1.0 ? end : -1.0;
        }

        bool pathInside(const osu::HitObject& object)
        {
            const std::vector<osu::PathPoint> path = osu::EvaluateSliderPath(object);
            return std::ranges::all_of(path, [](const osu::PathPoint& point) { return inside(point.X, point.Y); });
        }

        osu::HitObject prototypeSlider(const pack::ShapePrototype& prototype, int headX, int headY, double direction, double length)
        {
            const double cosine = std::cos(direction);
            const double sine = std::sin(direction);
            osu::HitObject object;
            object.X = headX;
            object.Y = headY;
            object.Type = osu::HitType::Slider;
            object.Curve = static_cast<char>(prototype.Curve);
            object.Length = length;

            for(uint32_t k = 0; k < prototype.Count; ++k)
            {
                const double u = prototype.Points[2 * k] * length;
                const double v = prototype.Points[2 * k + 1] * length;
                object.ControlPoints.push_back({std::round(headX + u * cosine - v * sine), std::round(headY + u * sine + v * cosine)});
            }

            return object;
        }

        struct SliderTiming
        {
            int Repeats;
            double Velocity;
            double PassBeats;
        };

        SliderTiming extendedTiming(const float* row, const NoteSlot& slot, const std::vector<TempoSection>& sections, double beatMs, const PlacementSettings& settings, double temperature, std::mt19937& random, double& logProbability)
        {
            const std::vector<double> repeats = softmax(row + config::OUT_REPEATS, config::N_REPEAT_CLASSES);
            const std::vector<double> velocities = softmax(row + config::OUT_SV, config::N_SV_CLASSES);
            int repeatClass = std::max(0, sampleIndex(repeats, std::vector<char>(config::N_REPEAT_CLASSES, 1), temperature, random));
            const int velocityClass = std::max(0, sampleIndex(velocities, std::vector<char>(config::N_SV_CLASSES, 1), temperature, random));
            logProbability += logOf(repeats[repeatClass]) + logOf(velocities[velocityClass]);
            const double latest = slot.NextTimeMs - SLIDER_GAP_BEATS * beatMs;
            const double pass = std::max(sigmoid(row[config::OUT_SDUR]) * config::SLIDER_BEATS_MAX, SLIDER_GAP_BEATS);

            while(repeatClass > 0 && slot.TimeMs + (repeatClass + 1) * pass * beatMs > latest) --repeatClass;

            const double end = std::min(SnapToGrid(slot.TimeMs + (repeatClass + 1) * pass * beatMs, sections, settings.MaxDivisor), latest);
            return {repeatClass + 1, std::exp2(config::SV_LOG_MIN + velocityClass * config::SV_LOG_STEP), (end - slot.TimeMs) / beatMs / (repeatClass + 1)};
        }

        bool buildExtendedSlider(const float* row, const PlacementContext& context, const NoteSlot& slot, const std::vector<TempoSection>& sections, const PlacementSettings& settings, double temperature, std::mt19937& random, PlacedNote& note)
        {
            const double beatMs = SectionAt(sections, slot.TimeMs).BeatMs();
            const SliderTiming timing = extendedTiming(row, slot, sections, beatMs, settings, temperature, random, note.LogProbability);

            if(timing.PassBeats * timing.Repeats < SLIDER_GAP_BEATS - 1e-3) return false;

            const double length = timing.PassBeats * settings.SliderMultiplier * PIXELS_PER_BEAT * timing.Velocity;
            const double reference = headDirection(context, note.Object.X, note.Object.Y);
            const std::vector<double> directions = softmax(row + config::OUT_SDIR, config::N_ANGLE_BINS);
            const std::vector<double> shapes = softmax(row + config::OUT_PATH_SHAPE, static_cast<int>(settings.Prototypes.size()));
            std::vector<char> valid(config::N_ANGLE_BINS, 1);

            for(int attempt = 0; attempt < SLIDER_ATTEMPTS; ++attempt)
            {
                const int bin = sampleIndex(directions, valid, temperature, random);
                const int shape = sampleIndex(shapes, std::vector<char>(shapes.size(), 1), temperature, random);

                if(bin < 0 || shape < 0) return false;

                valid[bin] = 0;
                osu::HitObject slider = prototypeSlider(settings.Prototypes[shape], note.Object.X, note.Object.Y, reference + bin * ANGLE_BIN_WIDTH, length);

                if(slider.ControlPoints.empty() || !pathInside(slider)) continue;

                const std::vector<osu::PathPoint> path = osu::EvaluateSliderPath(slider);
                slider.Slides = timing.Repeats;
                slider.NewCombo = note.Object.NewCombo;
                slider.TimeMs = note.Object.TimeMs;
                note.LogProbability += logOf(directions[bin]) + logOf(shapes[shape]);
                note.Object = slider;
                note.Velocity = timing.Velocity;
                note.ExitX = timing.Repeats % 2 == 1 ? path.back().X : note.Object.X;
                note.ExitY = timing.Repeats % 2 == 1 ? path.back().Y : note.Object.Y;
                return true;
            }

            return false;
        }

        bool buildSlider(const float* row, const PlacementContext& context, const NoteSlot& slot, const std::vector<TempoSection>& sections, const PlacementSettings& settings, double temperature, std::mt19937& random, PlacedNote& note)
        {
            if(settings.Extended && !settings.Prototypes.empty() && buildExtendedSlider(row, context, slot, sections, settings, temperature, random, note)) return true;

            const double beatMs = SectionAt(sections, slot.TimeMs).BeatMs();
            const double endMs = sliderEnd(row, slot, sections, beatMs, settings);

            if(endMs < 0.0) return false;

            const double beats = (endMs - slot.TimeMs) / beatMs;
            const double length = beats * settings.SliderMultiplier * PIXELS_PER_BEAT;
            const double reference = headDirection(context, note.Object.X, note.Object.Y);
            const std::vector<double> directions = softmax(row + config::OUT_SDIR, config::N_ANGLE_BINS);
            std::vector<char> valid(config::N_ANGLE_BINS, 1);
            std::vector<osu::ControlPoint> curve;

            for(int attempt = 0; attempt < SLIDER_ATTEMPTS; ++attempt)
            {
                const int bin = sampleIndex(directions, valid, temperature, random);

                if(bin < 0) return false;

                valid[bin] = 0;

                if(!sliderCurve(note.Object.X, note.Object.Y, reference + bin * ANGLE_BIN_WIDTH, length, sliderShape(row, temperature, random), curve)) continue;

                note.LogProbability += logOf(directions[bin]);
                note.Object.Type = osu::HitType::Slider;
                note.Object.Curve = 'B';
                note.Object.ControlPoints = curve;
                note.Object.Slides = 1;
                note.Object.Length = length;
                note.ExitX = curve.back().X;
                note.ExitY = curve.back().Y;
                return true;
            }

            return false;
        }

        int sampleAdditions(const float* row, int first, double temperature, std::mt19937& random)
        {
            int bits = 0;

            for(int k = 0; k < config::N_ADDITIONS; ++k) bits |= sampleFlag(sigmoid(row[first + k]), temperature, random) ? 2 << k : 0;

            return bits;
        }

        void applySounds(const float* row, double temperature, std::mt19937& random, osu::HitObject& object)
        {
            const std::vector<char> anySet(config::N_SAMPLE_SETS, 1);
            const int additions = sampleAdditions(row, config::OUT_ADD, temperature, random);
            const int normal = 1 + std::max(0, sampleIndex(softmax(row + config::OUT_NSET, config::N_SAMPLE_SETS), anySet, temperature, random));
            const int addition = additions ? 1 + std::max(0, sampleIndex(softmax(row + config::OUT_ASET, config::N_SAMPLE_SETS), anySet, temperature, random)) : 0;
            const int volume = 10 * std::max(0, sampleIndex(softmax(row + config::OUT_VOLUME, config::N_VOLUME_CLASSES), std::vector<char>(config::N_VOLUME_CLASSES, 1), temperature, random));
            const int index = std::max(0, sampleIndex(softmax(row + config::OUT_SAMPLE_INDEX, config::N_SAMPLE_INDEX_CLASSES), std::vector<char>(config::N_SAMPLE_INDEX_CLASSES, 1), temperature, random));
            object.NewCombo = object.NewCombo || sampleFlag(sigmoid(row[config::OUT_NC]), temperature, random);

            if(object.Type != osu::HitType::Slider)
            {
                object.HitSound = additions;
                object.HitSample = std::format("{}:{}:{}:{}:", normal, addition, index, volume);
                return;
            }

            const int tail = sampleAdditions(row, config::OUT_EDGE_ADD, temperature, random);
            object.HitSound = sampleAdditions(row, config::OUT_BODY_ADD, temperature, random);
            object.HitSample = std::format("{}:0:{}:{}:", normal, index, volume);
            object.EdgeSounds = {additions};
            object.EdgeSets = {std::format("{}:{}", normal, addition)};

            for(int edge = 0; edge < std::max(1, object.Slides); ++edge)
            {
                object.EdgeSounds.push_back(tail);
                object.EdgeSets.push_back(std::format("{}:{}", normal, tail ? addition : 0));
            }
        }
    }

    PlacedNote PlaceNote(const float* row, const PlacementContext& context, const NoteSlot& slot, const std::vector<TempoSection>& sections, const PlacementSettings& settings, std::mt19937& random)
    {
        const double temperature = settings.Temperature * slot.TemperatureScale;
        const double beatMs = SectionAt(sections, slot.TimeMs).BeatMs();
        PlacedNote note;
        note.Object.TimeMs = static_cast<int>(std::lround(slot.TimeMs));
        note.Object.NewCombo = !context.HasPrevious;
        const int type = chooseType(row, slot, beatMs, temperature, random, note.LogProbability);

        if(type == pack::NOTE_SPINNER)
        {
            note.Object.Type = osu::HitType::Spinner;
            note.Object.X = static_cast<int>(config::OSU_X_MAX / 2.0);
            note.Object.Y = static_cast<int>(config::OSU_Y_MAX / 2.0);
            note.Object.EndTimeMs = static_cast<int>(std::lround(std::min(slot.NextTimeMs - SPINNER_TAIL_BEATS * beatMs, slot.TimeMs + SPINNER_MAX_BEATS * beatMs)));
            note.Object.NewCombo = true;
            note.ExitX = note.Object.X;
            note.ExitY = note.Object.Y;
            applySounds(row, HITSOUND_TEMPERATURE, random, note.Object);
            return note;
        }

        double headX = 0.0;
        double headY = 0.0;
        placeHead(row, context, temperature, random, note.LogProbability, headX, headY);
        note.Object.X = static_cast<int>(std::lround(headX));
        note.Object.Y = static_cast<int>(std::lround(headY));
        note.ExitX = note.Object.X;
        note.ExitY = note.Object.Y;

        if(type == pack::NOTE_SLIDER && !buildSlider(row, context, slot, sections, settings, temperature, random, note)) note.Object.Type = osu::HitType::Circle;

        applySounds(row, HITSOUND_TEMPERATURE, random, note.Object);
        return note;
    }

    PlacementContext Advance(const PlacementContext& context, const PlacedNote& note)
    {
        PlacementContext next;
        next.HasPrevious = true;
        next.ExitX = note.ExitX;
        next.ExitY = note.ExitY;
        next.ReferenceAngle = context.ReferenceAngle;

        if(note.Object.Type == osu::HitType::Spinner)
        {
            next.ReferenceAngle = 0.0;
            return next;
        }

        const double dx = note.Object.X - context.ExitX;
        const double dy = note.Object.Y - context.ExitY;

        if(context.HasPrevious && std::hypot(dx, dy) >= config::STACK_PX) next.ReferenceAngle = std::atan2(dy, dx);

        return next;
    }

    double ScoreNote(const float* row, const PlacementContext& context, const PlacedNote& note)
    {
        const osu::HitObject& object = note.Object;
        const int type = object.Type == osu::HitType::Slider ? pack::NOTE_SLIDER : (object.Type == osu::HitType::Spinner ? pack::NOTE_SPINNER : pack::NOTE_CIRCLE);
        double score = logOf(softmax(row + config::OUT_TYPE, 3)[type]);

        if(type == pack::NOTE_SPINNER || !context.HasPrevious) return score;

        const double dx = object.X - context.ExitX;
        const double dy = object.Y - context.ExitY;
        const double distance = std::hypot(dx, dy);
        const int distanceBin = distance < config::STACK_PX ? 0 : std::min(config::N_DIST_BINS - 1, 1 + static_cast<int>((distance - config::STACK_PX) / config::DIST_BIN_PX));
        score += logOf(softmax(row + config::OUT_DIST, config::N_DIST_BINS)[distanceBin]);

        if(distanceBin > 0) score += logOf(softmax(row + config::OUT_ANGLE, config::N_ANGLE_BINS)[angleBinOf(std::atan2(dy, dx) - context.ReferenceAngle)]);
        if(type != pack::NOTE_SLIDER || object.ControlPoints.empty()) return score;

        const double endDirection = std::atan2(object.ControlPoints.back().Y - object.Y, object.ControlPoints.back().X - object.X);
        return score + logOf(softmax(row + config::OUT_SDIR, config::N_ANGLE_BINS)[angleBinOf(endDirection - headDirection(context, object.X, object.Y))]);
    }
}
