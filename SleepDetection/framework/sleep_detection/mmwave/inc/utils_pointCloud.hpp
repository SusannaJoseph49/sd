#pragma once

// C++ standard libraries
#include <complex>
#include <vector>
#include <iostream>
#include <cmath>
#include <tuple>

// External libraries
// #include <fftw3.h>

// Custom libraries
#include "config.hpp"
#include "MultiVector.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct ClutterRemovalResult {
    MultiVector<std::complex<float>, 4> output;
    MultiVector<std::complex<float>, 4> clutter;
};

namespace utils {

    // Data conversion utilities
    template <typename T>
    std::vector<std::complex<float>> convertToComplex(const std::vector<T>& data);

    // Peak finding
    struct Peak {
        int row;
        int col;
        float value;
    };

    // Reshape frame data into a 4D tensor
    MultiVector<std::complex<float>, 4> frameReshape(
        const MultiVector<std::complex<float>, 2>& frame,
        const Config& cfg
    );

    std::tuple<std::vector<float>, std::vector<float>, std::vector<float>> naive_xyz(
        const MultiVector<std::complex<float>, 2>& virtual_ant,
        const std::string& radar_type = "6432",
        int fft_size = 64,
        const Config& cfg = Config()
    );

    ClutterRemovalResult clutter_removal(
        const MultiVector<std::complex<float>, 4>& input_val,
        int axis,
        const Config& cfg
    );

    MultiVector<std::complex<float>, 4> rangeFFT(
        const MultiVector<std::complex<float>, 4>& input,
        const Config& cfg
    );

    MultiVector<std::complex<float>, 4> dopplerFFT(
        const MultiVector<std::complex<float>, 4>& input,
        const Config& cfg
    );

    // Add this function declaration
    std::vector<float> create_hamming_window(size_t window_size);

    // C interface functions
    void rangeFFT_c(void* frameWithChirp, const Config& cfg);
    void dopplerFFT_c(void* input, const Config& cfg);

    std::pair<void*, MultiVector<std::complex<float>, 4>>
    clutter_removal_c(void* input, int axis, const Config& cfg);

    std::tuple<void*, void*, void*> naive_xyz_c(
        void* virtual_ant,
        size_t num_detected_obj,
        const std::string& radar_type,
        int fft_size,
        const Config& cfg
    );
}