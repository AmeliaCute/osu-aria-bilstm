#pragma once

namespace osubilstm::config
{
    constexpr int AlignUp(int value, int alignment)
    {
        return (value + alignment - 1) / alignment * alignment;
    }

    inline constexpr int SAMPLE_RATE = 22050;
    inline constexpr int FFT_SIZE = 2048;
    inline constexpr int FFT_BINS = FFT_SIZE / 2 + 1;
    inline constexpr int HOP_SIZE = 256;
    inline constexpr int N_MELS = 256;
    inline constexpr int N_MFCC = 64;
    inline constexpr double MEL_F_MIN = 0.0;
    inline constexpr double MEL_F_MAX = 11025.0;
    inline constexpr double MEL_EPS = 1e-9;
    inline constexpr double FRAME_DT_MS = 1000.0 * HOP_SIZE / SAMPLE_RATE;

    inline constexpr double MFCC_CLIP_SIGMA = 6.0;
    inline constexpr int MFCC_QUANT_MAX = 127;
    inline constexpr float MFCC_DEQUANT_SCALE = static_cast<float>(MFCC_CLIP_SIGMA / MFCC_QUANT_MAX);

    inline constexpr int N_COND = 12;
    inline constexpr int COND_ROW = N_MFCC;
    inline constexpr int BPM_ROW = COND_ROW + 6;
    inline constexpr int KIAI_ROW = COND_ROW + 7;
    inline constexpr int BEAT_SIN_ROW = COND_ROW + 8;
    inline constexpr int STORED_INPUT_SIZE = N_MFCC + N_COND;
    inline constexpr int N_GLOBAL = 2;
    inline constexpr int DENSITY_ROW = STORED_INPUT_SIZE;
    inline constexpr int PROGRESS_ROW = DENSITY_ROW + 1;
    inline constexpr int N_STYLE = 4;
    inline constexpr int STYLE_ROW = STORED_INPUT_SIZE + N_GLOBAL;
    inline constexpr int RHYTHM_INPUT_SIZE = STYLE_ROW + N_STYLE;
    inline constexpr int N_MUSIC = 8;
    inline constexpr int MUSIC_ROW = RHYTHM_INPUT_SIZE;
    inline constexpr int N_STAR = 2;
    inline constexpr int STAR_ROW = MUSIC_ROW + N_MUSIC;
    inline constexpr int N_DRAFT = 16;
    inline constexpr int DRAFT_ROW = STAR_ROW + N_STAR;
    inline constexpr int KNOB_KNOWN_ROW = DRAFT_ROW + N_DRAFT;
    inline constexpr int N_DESCRIPTORS = 26;
    inline constexpr int N_TAGS = 24;
    inline constexpr int N_LEGACY_KNOBS = 1 + N_STYLE;
    inline constexpr int N_EXTRA_DESCRIPTORS = N_DESCRIPTORS - N_LEGACY_KNOBS;
    inline constexpr int DESCRIPTOR_ROW = KNOB_KNOWN_ROW + 1;
    inline constexpr int DESCRIPTOR_KNOWN_ROW = DESCRIPTOR_ROW + N_EXTRA_DESCRIPTORS;
    inline constexpr int TAG_ROW = DESCRIPTOR_KNOWN_ROW + N_DESCRIPTORS;
    inline constexpr int TAG_KNOWN_ROW = TAG_ROW + N_TAGS;
    inline constexpr int FULL_INPUT_SIZE = TAG_KNOWN_ROW + 1;
    inline constexpr double DESCRIPTOR_SUBSET_PROB = 0.3;
    inline constexpr double DESCRIPTOR_SUBSET_SHARE = 0.5;
    inline constexpr double TAG_HIDDEN_PROB = 0.3;
    inline constexpr double KNOB_HIDDEN_PROB = 0.3;
    inline constexpr double STAR_SCALE = 10.0;
    inline constexpr double STAR_HIDDEN_PROB = 0.15;
    inline constexpr int N_TEMPO_CLASSES = 48;
    inline constexpr double TEMPO_MIN_BPM = 60.0;
    inline constexpr double TEMPO_MAX_BPM = 300.0;
    inline constexpr double DENSITY_HALF_WINDOW_BEATS = 2.0;
    inline constexpr double DENSITY_QUANT = 32.0;
    inline constexpr int INPUT_ALIGNMENT = 8;
    inline constexpr int DESCRIPTOR_SLOTS = 32;
    inline constexpr int TAG_IDS[N_TAGS] = {15, 16, 17, 23, 18, 42, 57, 58, 19, 20, 21, 132, 26, 24, 25, 27, 34, 30, 32, 4, 8, 41, 5, 12};
    inline constexpr int PATH_POINTS = 16;
    inline constexpr int N_PATH_SHAPES = 64;

    inline constexpr int STYLE_SLIDERS = 0;
    inline constexpr int STYLE_TRIPLETS = 1;
    inline constexpr int STYLE_STREAMS = 2;
    inline constexpr int STYLE_SPACING = 3;
    inline constexpr double STYLE_SPACING_PX = 400.0;
    inline constexpr double DENSITY_MAX = 4.0;

    inline constexpr int HIDDEN_SIZE = 256;
    inline constexpr int NUM_LAYERS = 2;
    inline constexpr float DROPOUT_RATE = 0.2f;
    inline constexpr int WINDOW_SIZE = 1024;
    inline constexpr int BATCH_SIZE = 64;
    inline constexpr double WINDOW_COVERAGE = 1.5;

    inline constexpr int N_BEZIER_PTS = 4;
    inline constexpr double SLIDER_REL_RANGE_PX = 256.0;
    inline constexpr double SLIDER_BEATS_MAX = 4.0;
    inline constexpr double OSU_X_MAX = 512.0;
    inline constexpr double OSU_Y_MAX = 384.0;
    inline constexpr double STACK_PX = 8.0;
    inline constexpr double DIST_BIN_PX = 16.0;
    inline constexpr double MOVE_DIST_MAX_PX = 512.0;
    inline constexpr int N_ANGLE_BINS = 24;
    inline constexpr int N_DIST_BINS = 32;
    inline constexpr int N_SHAPE = 2 * (N_BEZIER_PTS - 1);
    inline constexpr double SHAPE_X_LO = -1.0;
    inline constexpr double SHAPE_X_HI = 2.0;
    inline constexpr double SHAPE_Y_LO = -1.5;
    inline constexpr double SHAPE_Y_HI = 1.5;
    inline constexpr int N_SHAPE_CLASSES = 19;
    inline constexpr int SHAPE_SIGNATURE_POINTS = 8;
    inline constexpr int N_ADDITIONS = 3;
    inline constexpr int N_SAMPLE_SETS = 3;
    inline constexpr int SAMPLE_LENIENCY_MS = 5;

    inline constexpr int OUT_NOTE = 0;
    inline constexpr int OUT_TYPE = 1;
    inline constexpr int OUT_DIST = 4;
    inline constexpr int OUT_ANGLE = OUT_DIST + N_DIST_BINS;
    inline constexpr int OUT_SLIDER = OUT_ANGLE + N_ANGLE_BINS;
    inline constexpr int OUT_SDIR = OUT_SLIDER;
    inline constexpr int OUT_SLEN = OUT_SDIR + N_ANGLE_BINS;
    inline constexpr int OUT_SHAPE = OUT_SLEN + N_DIST_BINS;
    inline constexpr int OUT_SDUR = OUT_SHAPE + N_SHAPE;
    inline constexpr int OUT_SHAPECLS = OUT_SDUR + 1;
    inline constexpr int OUT_NC = OUT_SHAPECLS + N_SHAPE_CLASSES;
    inline constexpr int OUT_ADD = OUT_NC + 1;
    inline constexpr int OUT_NSET = OUT_ADD + N_ADDITIONS;
    inline constexpr int OUT_ASET = OUT_NSET + N_SAMPLE_SETS;
    inline constexpr int OUT_SIZE = OUT_ASET + N_SAMPLE_SETS;
    inline constexpr int TGT_POS_MASK = OUT_SIZE;
    inline constexpr int TGT_ANGLE_MASK = OUT_SIZE + 1;
    inline constexpr int TGT_SHAPE_MASK = OUT_SIZE + 2;
    inline constexpr int TGT_HS_MASK = OUT_SIZE + 3;
    inline constexpr int MODEL_TARGET_SIZE = OUT_SIZE + 4;

    inline constexpr int N_VOLUME_CLASSES = 11;
    inline constexpr int N_SAMPLE_INDEX_CLASSES = 4;
    inline constexpr int OUT_BEAT = OUT_SIZE;
    inline constexpr int OUT_DOWNBEAT = OUT_BEAT + 1;
    inline constexpr int OUT_KIAI = OUT_DOWNBEAT + 1;
    inline constexpr int OUT_TEMPO = OUT_KIAI + 1;
    inline constexpr int OUT_DENSITY = OUT_TEMPO + N_TEMPO_CLASSES;
    inline constexpr int OUT_VOLUME = OUT_DENSITY + 1;
    inline constexpr int OUT_SAMPLE_INDEX = OUT_VOLUME + N_VOLUME_CLASSES;
    inline constexpr int OUT_BODY_ADD = OUT_SAMPLE_INDEX + N_SAMPLE_INDEX_CLASSES;
    inline constexpr int OUT_EDGE_ADD = OUT_BODY_ADD + N_ADDITIONS;
    inline constexpr int OUT_STAGE_B_SIZE = OUT_EDGE_ADD + N_ADDITIONS;
    inline constexpr int N_KNOBS = 1 + N_STYLE;
    inline constexpr int OUT_KNOBS = OUT_STAGE_B_SIZE;
    inline constexpr int N_KNOB_BINS = 8;
    inline constexpr int OUT_KNOB_STAGE_SIZE = OUT_KNOBS + N_KNOBS * N_KNOB_BINS;
    inline constexpr int OUT_DESCRIPTORS = OUT_KNOB_STAGE_SIZE;
    inline constexpr int OUT_TAGS = OUT_DESCRIPTORS + (N_DESCRIPTORS - N_KNOBS) * N_KNOB_BINS;
    inline constexpr int N_REPEAT_CLASSES = 4;
    inline constexpr int OUT_REPEATS = OUT_TAGS + N_TAGS;
    inline constexpr int N_SV_CLASSES = 9;
    inline constexpr double SV_LOG_MIN = -2.0;
    inline constexpr double SV_LOG_STEP = 0.5;
    inline constexpr int OUT_SV = OUT_REPEATS + N_REPEAT_CLASSES;
    inline constexpr int OUT_PATH_SHAPE = OUT_SV + N_SV_CLASSES;
    inline constexpr int OUT_FULL_SIZE = OUT_PATH_SHAPE + N_PATH_SHAPES;

    inline constexpr double ALPHA = 0.60;
    inline constexpr double BETA = 0.20;
    inline constexpr double GAMMA = 0.12;
    inline constexpr double DELTA = 0.08;
    inline constexpr double ANGLE_W = 0.10;
    inline constexpr double SDIR_W = 0.05;
    inline constexpr double SLEN_W = 0.05;
    inline constexpr double SHAPECLS_W = 0.05;
    inline constexpr double NC_W = 0.10;
    inline constexpr double ADD_W = 0.10;
    inline constexpr double SSET_W = 0.05;
    inline constexpr double BEAT_W = 0.10;
    inline constexpr double DOWNBEAT_W = 0.05;
    inline constexpr double KIAI_W = 0.05;
    inline constexpr double TEMPO_W = 0.05;
    inline constexpr double TEMPO_NEIGHBOUR_SHARE = 0.15;
    inline constexpr double LOCAL_DENSITY_W = 0.05;
    inline constexpr double VOLUME_W = 0.03;
    inline constexpr double SAMPLE_INDEX_W = 0.02;
    inline constexpr double SLIDER_SOUND_W = 0.05;
    inline constexpr double KNOB_W = 0.10;
    inline constexpr double TAG_W = 0.05;
    inline constexpr double REPEAT_W = 0.05;
    inline constexpr double SV_W = 0.05;
    inline constexpr double PATH_SHAPE_W = 0.05;
    inline constexpr double BEAT_POS_WEIGHT = 8.0;
    inline constexpr double LOCAL_DENSITY_MAX = 8.0;
    inline constexpr double TARGET_WIDEN = 0.25;
    inline constexpr double LABEL_SMOOTH = 0.05;
    inline constexpr double POS_WEIGHT_MAX = 150.0;
    inline constexpr double VAL_FRACTION = 0.05;

    inline constexpr double LEARNING_RATE = 1e-3;
    inline constexpr int WARMUP_STEPS = 300;
    inline constexpr double LR_MIN_RATIO = 0.02;
    inline constexpr double ADAM_BETA1 = 0.9;
    inline constexpr double ADAM_BETA2 = 0.999;
    inline constexpr double ADAM_EPS = 1e-8;
    inline constexpr double GRAD_CLIP = 5.0;
    inline constexpr double WEIGHT_DECAY = 1e-2;
    inline constexpr int PATIENCE = 3;

    inline constexpr double MIRROR_PROB = 0.5;
    inline constexpr double NOISE_PROB = 0.5;
    inline constexpr float NOISE_SIGMA = 0.01f;
    inline constexpr double PHASE_JITTER_FRAMES = 2.0;
    inline constexpr double BPM_JITTER = 0.002;
    inline constexpr double TIMING_JITTER_PROB = 0.5;
    inline constexpr double PLACEMENT_MODE_PROB = 0.5;
    inline constexpr double DRAFT_JITTER_PX = 4.0;
    inline constexpr double TIMING_HIDDEN_PROB = 0.5;
    inline constexpr double FIX_MODE_PROB = 0.5;
    inline constexpr int FIX_SPAN_MAX_BARS = 8;

    inline constexpr int PEAK_RADIUS = 2;
    inline constexpr int CONTEXT_LAG = PEAK_RADIUS + 1;
    inline constexpr int N_ONSET_THRESHOLDS = 7;
    inline constexpr float ONSET_THRESHOLDS[N_ONSET_THRESHOLDS] = {0.5f, 0.6f, 0.7f, 0.8f, 0.85f, 0.9f, 0.93f};

    inline constexpr float INITIAL_LOSS_SCALE = 32768.0f;
    inline constexpr int LOSS_SCALE_GROWTH_INTERVAL = 1000;
}
