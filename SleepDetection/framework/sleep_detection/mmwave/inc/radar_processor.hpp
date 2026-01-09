#pragma once

// CXX standard libraries
#include <vector>
#include <deque>
#include <complex>

// Custom libraries
#include "config.hpp"
#include "MultiVector.h"

struct PointCloudResult {
    MultiVector<std::complex<float>, 4> rangeFFT_mean;   // Shape: (1, 2, 3, 64)
    int raw_max_points;                                  // Total peaks before filtering
    float rangeDoppler_mean;

    // Change PCL to MultiVector (n_points, 6)
    // where 6 represents [x, y, z, velocity, intensity, range]
    MultiVector<float, 2> PCL;

    PointCloudResult()
        : rangeFFT_mean(std::vector<size_t>{1, 2, 3, 64},
                         std::complex<float>(0, 0)),
          raw_max_points(0),
          rangeDoppler_mean(0.0),
          PCL(std::vector<size_t>{0, 6}, 0.0) {}

    void print() {
        SD_LOGD("\n\n==================== PointCloudResult ====================\n");
        SD_LOGD("raw_max_points: %d\n", raw_max_points);
        SD_LOGD("rangeDoppler_mean: %f\n", rangeDoppler_mean);
        SD_LOGD("range fft\n");
        rangeFFT_mean.print(rangeFFT_mean.data);
        SD_LOGD("PCL\n");
        PCL.print(PCL.data);
        SD_LOGD("\n==========================================================\n\n");
    }
};

class RadarProcessor {
public:
    RadarProcessor();
    ~RadarProcessor() = default;

    PointCloudResult frame2pointcloud_2(
        MultiVector<std::complex<float>, 4>& frame_reshape,
        const Config& cfg,
        bool range_fft_enable = false,
        int max_points = 100,
        std::string radar_type = "6432",
        float min_vel_PCL_used = 0.002,
        bool clutter_removal = true,
        float cfar_threshold_used = 0.7,
        bool is_slow = false
    );

    PointCloudResult frame2pointcloud_2_c(
        void* frame_reshape,
        const Config& cfg,
        bool range_fft_enable = false,
        int max_points = 100,
        std::string radar_type = "6432",
        float min_vel_PCL_used = 0.002,
        bool clutter_removal = true,
        float cfar_threshold_used = 0.7,
        bool is_slow = false
    );
};