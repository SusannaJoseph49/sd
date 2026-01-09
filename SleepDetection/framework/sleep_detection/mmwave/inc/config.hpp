#pragma once

// CXX standard libraries
#include <vector>
#include "common.h"

class Config {
public:
    // Basic parameters
    int NUM_TX = 2;
    int NUM_RX = 3;
    int NUM_ANTENNA_PAIR = NUM_TX * NUM_RX;
    bool REAL_SIGNAL = true;

    // Frequency and timing parameters
    float START_FREQ = 60.0;          // GHz
    float FREQ_SLOPE = 47.95;          // MHz/us = 1e12 Hz/s
    int ADC_SAMPLES = 128;             // data samples per chirp
    float SAMPLE_RATE = 100.0 / 15.0;  // msps = 1e6 sample per second
    float BURST_PERIOD = 600.0;        // us
    float ADC_START_TIME = 3.9;        // us
    int BURST_PER_FRAME = 64;          // num of burst
    float FRAME_PERIOD = 200.0;        // ms
    float LIGHT_SPEED = 3e8;           // m/s

    // Derived parameters
    float FRAME_Rate = 1.0 / (FRAME_PERIOD * 0.001); // Hz
    float CHIRP_TIME = ADC_SAMPLES / SAMPLE_RATE;   // us
    float BANDWIDTH = CHIRP_TIME * FREQ_SLOPE;       // MHz
    float CARRIER_FREQ =
        START_FREQ +
        (FREQ_SLOPE * ADC_START_TIME + BANDWIDTH / 2) * 1e-3; // GHz

    // Bin parameters
    int NUM_CHIRPS = BURST_PER_FRAME;
    int NUM_RANGE_BINS = REAL_SIGNAL ? ADC_SAMPLES / 2 : ADC_SAMPLES;
    // int NUM_ANGLE_BINS = 64;

    // Resolution parameters
    float RANGE_RESOLUTION =
        LIGHT_SPEED / (2 * (BANDWIDTH * 1e6)); // meter
    float MAX_RANGE = RANGE_RESOLUTION * NUM_RANGE_BINS; // meter

    float MAX_DOPPLER =
        LIGHT_SPEED /
        (4 * (CARRIER_FREQ * 1e9) * (BURST_PERIOD * 1e-6)); // m/s

    float DOPPLER_RESOLUTION = 2 * MAX_DOPPLER / NUM_CHIRPS;

    float MAX_DOPPLER_SLOWTIME =
        LIGHT_SPEED /
        (4 * (CARRIER_FREQ * 1e9) * (FRAME_PERIOD * 1e-3)); // m/s

    // Range and velocity limits
    float min_range = 0.0;
    float max_range = MAX_RANGE;
    float MIN_DOPPLER = -MAX_DOPPLER;

    // Index vectors
    std::vector<float> range_idx;
    std::vector<float> doppler_idx;

    // Initialize doppler_idx vector
    void init_doppler() {
        NUM_CHIRPS = BURST_PER_FRAME;
        MAX_DOPPLER =
            LIGHT_SPEED /
            (4 * (CARRIER_FREQ * 1e9) * (BURST_PERIOD * 1e-6));
        DOPPLER_RESOLUTION = 2 * MAX_DOPPLER / NUM_CHIRPS;

        doppler_idx.resize(NUM_CHIRPS);
        for (int i = 0; i < NUM_CHIRPS; i++) {
            doppler_idx[i] =
                (i - NUM_CHIRPS / 2) * DOPPLER_RESOLUTION;
        }
    }

    Config() {
        // Initialize range_idx
        range_idx.resize(NUM_RANGE_BINS);
        for (int i = 0; i < NUM_RANGE_BINS; i++) {
            range_idx[i] = i * RANGE_RESOLUTION;
        }

        // Initialize doppler_idx using the new function
        init_doppler();
    }

    void print() const {
        SD_LOGD("\nConfig Parameters:\n");
        SD_LOGD(" NUM_TX: %d\n", NUM_TX);
        SD_LOGD(" NUM_RX: %d\n", NUM_RX);
        SD_LOGD(" NUM_ANTENNA_PAIR: %d\n", NUM_ANTENNA_PAIR);
        SD_LOGD(" REAL_SIGNAL: %s\n", REAL_SIGNAL ? "true" : "false");
        SD_LOGD(" START_FREQ: %.6f GHz\n", START_FREQ);
        SD_LOGD(" FREQ_SLOPE: %.2f MHz/us\n", FREQ_SLOPE);
        SD_LOGD(" ADC_SAMPLES: %d\n", ADC_SAMPLES);
        SD_LOGD(" SAMPLE_RATE: %.2f msps\n", SAMPLE_RATE);
        SD_LOGD(" BURST_PERIOD: %.2f us\n", BURST_PERIOD);
        SD_LOGD(" ADC_START_TIME: %.2f us\n", ADC_START_TIME);
        SD_LOGD(" BURST_PER_FRAME: %d\n", BURST_PER_FRAME);
        SD_LOGD(" FRAME_PERIOD: %.2f ms\n", FRAME_PERIOD);
        SD_LOGD(" FRAME_Rate: %.2f Hz\n", FRAME_Rate);
        SD_LOGD(" CHIRP_TIME: %.2f us\n", CHIRP_TIME);
        SD_LOGD(" BANDWIDTH: %.2f MHz\n", BANDWIDTH);
        SD_LOGD(" CARRIER_FREQ: %.6f GHz\n", CARRIER_FREQ);
        SD_LOGD(" NUM_CHIRPS: %d\n", NUM_CHIRPS);
        SD_LOGD(" NUM_RANGE_BINS: %d\n", NUM_RANGE_BINS);
        SD_LOGD(" RANGE_RESOLUTION: %.4f m\n", RANGE_RESOLUTION);
        SD_LOGD(" MAX_RANGE: %.2f m\n", MAX_RANGE);
        SD_LOGD(" MAX_DOPPLER: %.4f m/s\n", MAX_DOPPLER);
        SD_LOGD(" DOPPLER_RESOLUTION: %.4f m/s\n", DOPPLER_RESOLUTION);
        SD_LOGD(" MAX_DOPPLER_SLOWTIME: %.4f m/s\n", MAX_DOPPLER_SLOWTIME);
        SD_LOGD(" min_range: %.2f m\n", min_range);
        SD_LOGD(" max_range: %.2f m\n", max_range);
        SD_LOGD(" MIN_DOPPLER: %.4f m/s\n", MIN_DOPPLER);

        // Print range_idx
        SD_LOGD(" range_idx: [");
        for (size_t i = 0; i < range_idx.size(); ++i) {
            SD_LOGD("%.4f", range_idx[i]);
            if (i != range_idx.size() - 1) {
                SD_LOGD(", ");
            }
        }
        SD_LOGD("]\n");

        // Print doppler_idx
        SD_LOGD(" doppler_idx: [");
        for (size_t i = 0; i < doppler_idx.size(); ++i) {
            SD_LOGD("%.4f", doppler_idx[i]);
            if (i != doppler_idx.size() - 1) {
                SD_LOGD(", ");
            }
        }
        SD_LOGD("]\n");
    }
};