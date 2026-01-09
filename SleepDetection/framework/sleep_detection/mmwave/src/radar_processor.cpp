// Custom libraries
#include "radar_processor.hpp"

#include "MultiArray.h"
#include "MultiVector.h"
#include "utils_pointcloud.hpp"

// External libraries
// #include <fftw3.h>

// CXX standard libraries
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <deque>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <tuple>

#include "common.h"

RadarProcessor::RadarProcessor() {}

PointCloudResult RadarProcessor::frame2pointcloud_2(
    MultiVector<std::complex<float>, 4> &frame_reshape, const Config &cfg,
    bool range_fft_enable, int max_points, std::string radar_type,
    float min_vel_PCL_used, bool clutter_removal, float cfg_threshold_used,
    bool is_slow) {

    // Inputs (TX, RX, chirps per frame, samples per chirp)

    // Initialize result structure
    PointCloudResult result;

    auto t1 = std::chrono::system_clock::now();

    // Phase compensation for radar type "6432"
    if (radar_type == "6432" && range_fft_enable) {
        std::vector<int> phase_comp = {1, -1, 1, -1, 1, -1};
        int k = 0;
        for (int tx = 0; tx < cfg.NUM_TX; tx++) {
            for (int rx = 0; rx < cfg.NUM_RX; rx++) {
                for (int chirp = 0; chirp < cfg.NUM_CHIRPS; chirp++) {
                    for (int sample = 0; sample < cfg.ADC_SAMPLES; sample++) {
                        std::complex<float> val = frame_reshape(
                            static_cast<size_t>(tx), static_cast<size_t>(rx),
                            static_cast<size_t>(chirp), static_cast<size_t>(sample));
                        float real = val.real() * phase_comp[k];
                        float imag = val.imag() * phase_comp[k];
                        frame_reshape(static_cast<size_t>(tx),
                                      static_cast<size_t>(rx),
                                      static_cast<size_t>(chirp),
                                      static_cast<size_t>(sample)) =
                            std::complex<float>(real, imag);
                    }
                }
                k++;
            }
        }
    }

    auto t2 = std::chrono::system_clock::now();
    printf("[PERF] phase compensation for radar type: %.3fms",
           std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(t2 - t1).count());

    auto t3 = std::chrono::system_clock::now();

    // Initialize rangeFFTResult with the same dimensions as frame_reshape
    std::vector<size_t> dimensions = {
        static_cast<size_t>(cfg.NUM_TX),
        static_cast<size_t>(cfg.NUM_RX),
        static_cast<size_t>(cfg.NUM_CHIRPS),
        static_cast<size_t>(cfg.NUM_RANGE_BINS)};

    MultiVector<std::complex<float>, 4> rangeFFTResult(dimensions, std::complex<float>(0, 0));

    if (range_fft_enable) {
        // Perform range FFT only if enabled
        rangeFFTResult = utils::rangeFFT(frame_reshape, cfg);

        // Print debug information for rangeFFTResult[0,0,20,:]
        // std::cout << "=== Debug: rangeFFTResult(0,0,20,:) ===" << std::endl;
        // for (size_t i = 0; i < rangeFFTResult.get_shape()[3]; i++) {
        //     std::complex<float> val = rangeFFTResult({0, 0, 20, i});
        //     std::cout << "Bin " << i << ": " << val.real() << " + " << val.imag() << "i" << std::endl;
        // }
    } else {
        // If range FFT is disabled, just copy frame_reshape
        rangeFFTResult = frame_reshape;
    }

    auto t4 = std::chrono::system_clock::now();
    printf("[PERF] phase compensation for radar type: %.3fms",
           std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(t4 - t3).count());

    auto t_after_range_fft = std::chrono::system_clock::now();

    // Initialize tensor for clutter-removed result
    MultiVector<std::complex<float>, 4> rangeFFT_clutterRemoved(
        dimensions, std::complex<float>(0, 0));

    if (clutter_removal) {
        // Clutter removal
        ClutterRemovalResult result_clutter =
            utils::clutter_removal(rangeFFTResult, 2, cfg);
        rangeFFT_clutterRemoved =
            result_clutter.output;  // Assuming these are the struct member names
        result.rangeFFT_mean = result_clutter.clutter;
    } else {
        rangeFFT_clutterRemoved = rangeFFTResult;
    }

    // Doppler FFT
    MultiVector<std::complex<float>, 4> dopplerFFTResult =
        utils::dopplerFFT(rangeFFT_clutterRemoved, cfg);

    // Calculate the amplitude of range-doppler
    MultiVector<float, 4> dopplerResult_amp = dopplerFFTResult.abs();

    // Normalized the amplitude
    std::vector<size_t> scale_dims = {
        static_cast<size_t>(cfg.NUM_TX),
        static_cast<size_t>(cfg.NUM_RX),
        static_cast<size_t>(1),
        static_cast<size_t>(1)};
    MultiVector<float, 4> scale(scale_dims, 0.0);

    for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
        for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
            float max_val = 0.0;
            for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
                for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                    max_val = std::max(max_val, dopplerResult_amp(tx, rx, d, r));
                }
            }
            scale(tx, rx, 0, 0) = max_val;
        }
    }

    for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
        for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
            for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
                for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                    dopplerResult_amp(tx, rx, d, r) =
                        dopplerResult_amp(tx, rx, d, r) /
                        (scale(tx, rx, 0, 0) + 1e-9);
                }
            }
        }
    }

    // Merge doppler-range energy from multi-antennas (sum over tx/rx dimensions)
    std::vector<size_t> doppler_dims = {
        static_cast<size_t>(cfg.NUM_CHIRPS),
        static_cast<size_t>(cfg.NUM_RANGE_BINS)};
    MultiVector<float, 2> dopplerResultSumAllAntenna(doppler_dims, 0.0);

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            float sum = 0.0;
            for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
                for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
                    sum += dopplerResult_amp(tx, rx, d, r);
                }
            }
            dopplerResultSumAllAntenna(d, r) = sum;
        }
    }

    // Calculate mean of summed values
    float rangeDoppler_mean = 0.0;
    size_t total_elements =
        static_cast<size_t>(cfg.NUM_CHIRPS) *
        static_cast<size_t>(cfg.NUM_RANGE_BINS);

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            rangeDoppler_mean += dopplerResultSumAllAntenna(d, r);
        }
    }

    rangeDoppler_mean /= total_elements;
    result.rangeDoppler_mean = rangeDoppler_mean;

        // Convert dopplerResultSumAllAntenna to dB scale
    std::vector<size_t> db_dims = {
        static_cast<size_t>(cfg.NUM_CHIRPS),
        static_cast<size_t>(cfg.NUM_RANGE_BINS)};
    MultiVector<float, 2> dopplerResultInDB(db_dims, 0.0);

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            dopplerResultInDB(d, r) =
                std::log10(dopplerResultSumAllAntenna(d, r) + 1e-9);
        }
    }

    // Subtract with the minimum value
    float min_db = std::numeric_limits<float>::max();
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            min_db = std::min(min_db, dopplerResultInDB(d, r));
        }
    }

    int min_r = static_cast<int>(std::round(0.3 / cfg.RANGE_RESOLUTION));
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            // dopplerResultInDB(d, r) = dopplerResultInDB(d, r) - min_db;

            // RangeCut
            if (r < static_cast<size_t>(min_r)) {
                dopplerResultInDB(d, r) = -100.0;
            }
        }
    }

    // Calculate absolute values of doppler indices
    std::vector<float> doppler_idx_abs(cfg.NUM_CHIRPS);
    for (int i = 0; i < cfg.NUM_CHIRPS; i++) {
        if (cfg.doppler_idx[i] < 0) {
            doppler_idx_abs[i] = cfg.doppler_idx[i] * -1.0;
        } else {
            doppler_idx_abs[i] = cfg.doppler_idx[i];
        }
    }

    // Filter out small velocities (set to -100 dB)
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        if (doppler_idx_abs[d] < min_vel_PCL_used) {
            for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                dopplerResultInDB(d, r) = -100.0;
            }
        }
    }

    // Initialize CFAR result tensor (boolean mask)
    std::vector<size_t> cfar_dims = {
        static_cast<size_t>(cfg.NUM_CHIRPS),
        static_cast<size_t>(cfg.NUM_RANGE_BINS)};
    MultiVector<bool, 2> cfarResult(cfar_dims, false);

    // Find maximum value in dopplerResultInDB
    float dopplerResultInDB_max = std::numeric_limits<float>::lowest();
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            dopplerResultInDB_max =
                std::max(dopplerResultInDB_max, dopplerResultInDB(d, r));
        }
    }

    // Find peaks using energy threshold
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            if (dopplerResultInDB(d, r) >
                cfar_threshold_used * dopplerResultInDB_max) {
                cfarResult(d, r) = true;
            }
        }
    }

    // Find indices where cfarResult is true
    std::vector<std::pair<int, int>> det_peaks_indices;
    std::vector<float> energy;
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            if (cfarResult(d, r)) {
                det_peaks_indices.push_back(
                    {static_cast<int>(d), static_cast<int>(r)});
                energy.push_back(dopplerResultInDB(d, r));
            }
        }
    }

    // Sort indices based on energy (in descending order)
    std::vector<size_t> sort_idx(energy.size());
    std::iota(sort_idx.begin(), sort_idx.end(), 0);  // Fill with 0, 1, 2, ...
    std::sort(sort_idx.begin(), sort_idx.end(),
              [&energy](size_t i1, size_t i2) {
                  return energy[i1] > energy[i2];
              });

    // Reorder energy and det_peaks_indices based on sort_idx
    std::vector<float> energy_sorted;
    std::vector<std::pair<int, int>> det_peaks_indices_sorted;
    for (size_t idx : sort_idx) {
        energy_sorted.push_back(energy[idx]);
        det_peaks_indices_sorted.push_back(det_peaks_indices[idx]);
    }

    // Replace original vectors with sorted versions
    energy = std::move(energy_sorted);
    det_peaks_indices = std::move(det_peaks_indices_sorted);

    // Store the total number of peaks before filtering
    result.raw_max_points = det_peaks_indices.size();

    // Only keep max_points number of peaks
    size_t num_peaks_to_keep =
        std::min(size_t(max_points), det_peaks_indices.size());
    if (max_points > 0) {
        // Resize vectors to keep only max_points
        energy.resize(num_peaks_to_keep);
        det_peaks_indices.resize(num_peaks_to_keep);

        // Reset CFAR result to all false
        for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
            for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                cfarResult(d, r) = false;
            }
        }

        // Set true only for kept peaks
        for (const auto &peak : det_peaks_indices) {
            cfarResult(static_cast<size_t>(peak.first),
                       static_cast<size_t>(peak.second)) = true;
        }
    }

    // Take the AOA Input
    std::vector<size_t> aoa_dims = {
        static_cast<size_t>(cfg.NUM_TX * cfg.NUM_RX),
        static_cast<size_t>(det_peaks_indices.size())};
    MultiVector<std::complex<float>, 2> AOAInput(
        aoa_dims, std::complex<float>(0, 0));

    for (size_t i = 0; i < det_peaks_indices.size(); i++) {
        size_t d_idx = static_cast<size_t>(det_peaks_indices[i].first);
        size_t r_idx = static_cast<size_t>(det_peaks_indices[i].second);
        size_t ant_idx = 0;

        for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); ++tx) {
            for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); ++rx) {
                AOAInput(ant_idx++, i) =
                    dopplerFFTResult(tx, rx, d_idx, r_idx);
            }
        }
    }

    // Angle estimation
    std::vector<float> x_vector, y_vector, z_vector;
    std::tie(x_vector, y_vector, z_vector) =
        utils::naive_xyz(AOAInput, radar_type, 64, cfg);

    // Calculate range and velocity for detected peaks
    std::vector<float> velocity_vector;
    velocity_vector.reserve(det_peaks_indices.size());
    std::vector<float> range_vector;
    range_vector.reserve(det_peaks_indices.size());

    // Get point cloud
    for (size_t i = 0; i < det_peaks_indices.size(); i++) {
        // Calculate range
        float range =
            static_cast<float>(det_peaks_indices[i].second) *
            cfg.RANGE_RESOLUTION;
        range_vector.push_back(range);

        x_vector[i] *= range;
        y_vector[i] *= range;
        z_vector[i] *= range;

        // Calculate velocity (doppler)
        float velocity =
            static_cast<float>(det_peaks_indices[i].first -
                               cfg.NUM_CHIRPS / 2) *
            cfg.DOPPLER_RESOLUTION;
        velocity_vector.push_back(velocity);
    }

        std::vector<size_t> valid_indices;
    for (size_t i = 0; i < y_vector.size(); i++) {
        if (y_vector[i] != 0) {
            valid_indices.push_back(i);
        }
    }

    // Create filtered vectors
    std::vector<float> x_filtered, y_filtered, z_filtered;
    std::vector<float> velocity_filtered, intensity_filtered, range_filtered;

    for (size_t idx : valid_indices) {
        x_filtered.push_back(x_vector[idx]);
        y_filtered.push_back(y_vector[idx]);
        z_filtered.push_back(z_vector[idx]);
        velocity_filtered.push_back(velocity_vector[idx]);
        intensity_filtered.push_back(energy[idx]);
        range_filtered.push_back(range_vector[idx]);
    }

    // Create PCL with proper dimensions
    std::vector<size_t> pcl_dims = {x_filtered.size(), 6};
    result.PCL = MultiVector<float, 2>(pcl_dims, 0.0);

    for (size_t i = 0; i < x_filtered.size(); i++) {
        result.PCL(i, 0) = x_filtered[i];
        result.PCL(i, 1) = y_filtered[i];
        result.PCL(i, 2) = z_filtered[i];
        result.PCL(i, 3) = velocity_filtered[i];
        result.PCL(i, 4) = intensity_filtered[i];
        result.PCL(i, 5) = range_filtered[i];
    }

    auto t_after_all = std::chrono::system_clock::now();

    SD_LOGD("frame2pointcloud excluding rangeFFT processing time: %.3fms",
            std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(
                t_after_all - t_after_range_fft)
                .count());

    return result;
}

PointCloudResult RadarProcessor::frame2pointcloud_2_c(
    void *frame_reshape, const Config &cfg, bool range_fft_enable,
    int max_points, std::string radar_type, float min_vel_PCL_used,
    bool clutter_removal, float cfar_threshold_used, bool is_slow) {

    // Inputs (TX, RX, chirps per frame, samples per chirp)

    // Initialize result structure
    PointCloudResult result;

    int dim1 = cfg.NUM_TX;
    int dim2 = cfg.NUM_RX;
    int dim3 = cfg.NUM_CHIRPS;
    int dim4 = cfg.NUM_RANGE_BINS;

    c_complex ****frame = static_cast<c_complex ****>(frame_reshape);

    auto t1 = std::chrono::system_clock::now();

    // Phase compensation for radar type "6432"
    if (radar_type == "6432" && range_fft_enable) {
        int phase_comp[] = {1, -1, 1, -1, 1, -1};
        int k = 0;
        for (int tx = 0; tx < cfg.NUM_TX; tx++) {
            for (int rx = 0; rx < cfg.NUM_RX; rx++) {
                for (int chirp = 0; chirp < cfg.NUM_CHIRPS; chirp++) {
                    for (int sample = 0; sample < cfg.ADC_SAMPLES; sample++) {
                        if (phase_comp[k] == -1) {
                            c_complex val = frame[tx][rx][chirp][sample];
                            frame[tx][rx][chirp][sample] =
                                {-val.real, -val.imag};
                        }

                        // c_complex val = frame[tx][rx][chirp][sample];
                        // float real = val.real * phase_comp[k];
                        // float imag = val.imag * phase_comp[k];
                        // frame[tx][rx][chirp][sample] = {real, imag};
                    }
                }
                k++;
            }
        }
    }

    auto t2 = std::chrono::system_clock::now();
    printf("[PERF] phase compensation for radar type: %.3fms\n",
           std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(
               t2 - t1)
               .count());

    // Initialize rangeFFTResult with the same dimensions as frame_reshape
    auto t3 = std::chrono::system_clock::now();

    c_complex ****rangeFFTResult;

    if (range_fft_enable) {
        // Perform range FFT only if enabled
        rangeFFTResult =
            static_cast<c_complex ****>(utils::rangeFFT_c((void *)frame, cfg));

        // Print debug information for rangeFFTResult[0][0][20][:]
        // printf("\n=== Debug: rangeFFTResult[0][0][20][:] ===\n");
        // for (int i = 0; i < cfg.NUM_CHIRPS; i++) {
        //     c_complex val = rangeFFTResult[0][0][i][30];
        //     float magnitude = sqrt(val.real * val.real + val.imag * val.imag);
        //     printf("Index %3d: %12.6f (real: %12.6f, imag: %12.6f)\n",
        //            i, magnitude, val.real, val.imag);
        // }
        // printf("\n");
    } else {
        // If range FFT is disabled, just copy frame_reshape
        rangeFFTResult = frame;
    }

    auto t4 = std::chrono::system_clock::now();
    printf("[PERF] rangeFFT: %.3fms\n",
           std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(
               t4 - t3)
               .count());

    auto t_after_range_fft = std::chrono::system_clock::now();

    // Initialize tensor for clutter-removed result
    c_complex ****rangeFFT_clutterRemoved;

    if (clutter_removal) {
        // Clutter removal
        std::pair<void *, MultiVector<std::complex<float>, 4>> result_clutter =
            utils::clutter_removal_c(rangeFFTResult, 2, cfg);
        rangeFFT_clutterRemoved =
            static_cast<c_complex ****>(result_clutter.first);
        result.rangeFFT_mean = result_clutter.second;
    } else {
        rangeFFT_clutterRemoved = rangeFFTResult;
    }

    // Doppler FFT
    c_complex ****dopplerFFTResult =
        static_cast<c_complex ****>(
            utils::dopplerFFT_c((void *)rangeFFT_clutterRemoved, cfg));

    // Calculate the amplitude of range-doppler
    float ****dopplerResult_amp =
        static_cast<float ****>(
            allocate_array(ArrayType::FLOAT, 4, dim1, dim2, dim3, dim4));

    for (int i = 0; i < dim1; i++) {
        for (int j = 0; j < dim2; j++) {
            for (int k = 0; k < dim3; k++) {
                for (int l = 0; l < dim4; l++) {
                    float d1 =
                        dopplerFFTResult[i][j][k][l].real *
                        dopplerFFTResult[i][j][k][l].real;
                    float d2 =
                        dopplerFFTResult[i][j][k][l].imag *
                        dopplerFFTResult[i][j][k][l].imag;
                    dopplerResult_amp[i][j][k][l] = std::sqrt(d1 + d2);
                }
            }
        }
    }

    // Normalized the amplitude
    float ****scale =
        static_cast<float ****>(
            allocate_array(ArrayType::FLOAT, 4, dim1, dim2, 1, 1));

        for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
        for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
            float max_val = 0.0;
            for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
                for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                    max_val = std::max(
                        max_val, dopplerResult_amp[tx][rx][d][r]);
                }
            }
            scale[tx][rx][0][0] = max_val;
        }
    }

    for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
        for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
            for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
                for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                    dopplerResult_amp[tx][rx][d][r] =
                        dopplerResult_amp[tx][rx][d][r] /
                        (scale[tx][rx][0][0] + 1e-9);
                }
            }
        }
    }

    // Merge doppler-range energy from multi-antenna (sum over tx,rx dimensions)
    float **dopplerResultSumAllAntenna =
        static_cast<float **>(allocate_array(ArrayType::FLOAT, 2, dim3, dim4));

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            float sum = 0.0;
            for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); tx++) {
                for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); rx++) {
                    sum += dopplerResult_amp[tx][rx][d][r];
                }
            }
            dopplerResultSumAllAntenna[d][r] = sum;
        }
    }

    // Calculate mean of summed values
    float rangeDoppler_mean = 0.0;
    size_t total_elements =
        static_cast<size_t>(cfg.NUM_CHIRPS) *
        static_cast<size_t>(cfg.NUM_RANGE_BINS);

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            rangeDoppler_mean += dopplerResultSumAllAntenna[d][r];
        }
    }

    rangeDoppler_mean /= total_elements;
    result.rangeDoppler_mean = rangeDoppler_mean;

    // Convert dopplerResultSumAllAntenna to dB scale
    float **dopplerResultInDB =
        static_cast<float **>(allocate_array(ArrayType::FLOAT, 2, dim3, dim4));

    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            dopplerResultInDB[d][r] =
                std::log10(dopplerResultSumAllAntenna[d][r] + 1e-9);
        }
    }

    // Subtract with the minimum value
    float min_db = std::numeric_limits<float>::max();
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            min_db = std::min(min_db, dopplerResultInDB[d][r]);
        }
    }

    int min_r = static_cast<int>(std::round(0.3 / cfg.RANGE_RESOLUTION));
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            dopplerResultInDB[d][r] =
                dopplerResultInDB[d][r] - min_db;

            // RangeCut
            if (r < static_cast<size_t>(min_r)) {
                dopplerResultInDB[d][r] = -100.0;
            }
        }
    }

    // Calculate absolute values of doppler indices
    float *doppler_idx_abs = new float[cfg.NUM_CHIRPS];
    for (int i = 0; i < cfg.NUM_CHIRPS; i++) {
        if (cfg.doppler_idx[i] < 0) {
            doppler_idx_abs[i] = cfg.doppler_idx[i] * -1.0;
        } else {
            doppler_idx_abs[i] = cfg.doppler_idx[i];
        }
    }

    // Filter out small velocities (set to -100 dB)
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        if (doppler_idx_abs[d] < min_vel_PCL_used) {
            for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
                dopplerResultInDB[d][r] = -100.0;
            }
        }
    }

    // Initialize CFAR result tensor (boolean mask)
    bool **cfarResult =
        static_cast<bool **>(allocate_array(ArrayType::BOOLEAN, 2, dim3, dim4));

    // Find maximum value in dopplerResultInDB
    float dopplerResultInDB_max =
        std::numeric_limits<float>::lowest();
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            dopplerResultInDB_max =
                std::max(dopplerResultInDB_max, dopplerResultInDB[d][r]);
        }
    }

    // Find peaks using energy threshold
    int det_peaks_indices_size = 0;
    for (size_t d = 0; d < static_cast<size_t>(cfg.NUM_CHIRPS); d++) {
        for (size_t r = 0; r < static_cast<size_t>(cfg.NUM_RANGE_BINS); r++) {
            if (dopplerResultInDB[d][r] >
                cfar_threshold_used * dopplerResultInDB_max) {
                cfarResult[d][r] = true;
                det_peaks_indices_size++;
            }
        }
    }

        for (size_t i = 0; i < det_peaks_indices_size; ++i) {
        size_t d_idx = static_cast<size_t>(det_peaks_indices[i].first);
        size_t r_idx = static_cast<size_t>(det_peaks_indices[i].second);
        size_t ant_idx = 0;

        for (size_t tx = 0; tx < static_cast<size_t>(cfg.NUM_TX); ++tx) {
            for (size_t rx = 0; rx < static_cast<size_t>(cfg.NUM_RX); ++rx) {
                AOAInput[ant_idx++][i] = {
                    dopplerFFTResult[tx][rx][d_idx][r_idx].real,
                    dopplerFFTResult[tx][rx][d_idx][r_idx].imag};
            }
        }
    }

    // Debug print AOAInput values
    // printf("AOAInput values (up to first 50 points):\n");
    // size_t num_antennas = cfg.NUM_TX * cfg.NUM_RX;
    // size_t num_points = std::min(static_cast<size_t>(50),
    //                              static_cast<size_t>(det_peaks_indices_size));
    // for (size_t ant = 0; ant < num_antennas; ++ant) {
    //     printf("Antenna %zu: ", ant);
    //     for (size_t p = 0; p < num_points; ++p) {
    //         c_complex val = AOAInput[ant][p];
    //         printf("(%.6f,%.6f) ", val.real, val.imag);
    //     }
    //     printf("\n");
    // }
    // printf("\n");

    // Angle estimation
    void *x_vector;
    void *y_vector;
    void *z_vector;
    std::tie(x_vector, y_vector, z_vector) =
        utils::naive_xyz_c(AOAInput, det_peaks_indices_size, radar_type, 64, cfg);

    float *x_vector_double = static_cast<float *>(x_vector);
    float *y_vector_double = static_cast<float *>(y_vector);
    float *z_vector_double = static_cast<float *>(z_vector);

    // Calculate range and velocity for detected peaks
    float *velocity_vector = new float[det_peaks_indices_size];
    float *range_vector = new float[det_peaks_indices_size];

    // Get point cloud
    size_t idx = 0;
    for (size_t i = 0; i < det_peaks_indices_size; i++) {
        // Calculate range
        float range =
            static_cast<float>(det_peaks_indices[i].second) *
            cfg.RANGE_RESOLUTION;
        range_vector[idx] = range;

        x_vector_double[i] *= range;
        y_vector_double[i] *= range;
        z_vector_double[i] *= range;

        // Calculate velocity (doppler)
        float velocity =
            static_cast<float>(det_peaks_indices[i].first -
                               cfg.NUM_CHIRPS / 2) *
            cfg.DOPPLER_RESOLUTION;
        velocity_vector[idx] = velocity;
        idx++;
    }

    // Filter out points where y is zero
    // Define epsilon for floating point comparison
    const float EPSILON = 1e-5;  // Adjust this value based on your precision needs
    size_t *valid_indices = new size_t[det_peaks_indices_size];
    size_t valid_indices_size = 0;
    for (size_t i = 0; i < det_peaks_indices_size; i++) {
        // Check if y value is significantly different from zero
        if (y_vector_double[i] > EPSILON) {
            valid_indices[valid_indices_size++] = i;
        }
    }

    // Create filtered vectors
    float *x_filtered = new float[valid_indices_size];
    float *y_filtered = new float[valid_indices_size];
    float *z_filtered = new float[valid_indices_size];
    float *velocity_filtered = new float[valid_indices_size];
    float *intensity_filtered = new float[valid_indices_size];
    float *range_filtered = new float[valid_indices_size];

    idx = 0;
    while (idx < valid_indices_size) {
        x_filtered[idx] = x_vector_double[valid_indices[idx]];
        y_filtered[idx] = y_vector_double[valid_indices[idx]];
        z_filtered[idx] = z_vector_double[valid_indices[idx]];
        velocity_filtered[idx] = velocity_vector[valid_indices[idx]];
        intensity_filtered[idx] = energy[valid_indices[idx]];
        range_filtered[idx] = range_vector[valid_indices[idx]];
        idx++;
    }

    // Create PCL with proper dimensions
    std::vector<size_t> pcl_dims = {valid_indices_size, 6};
    result.PCL = MultiVector<float, 2>(pcl_dims, 0.0);

    for (size_t i = 0; i < valid_indices_size; i++) {
        result.PCL(i, 0) = x_filtered[i];
        result.PCL(i, 1) = y_filtered[i];
        result.PCL(i, 2) = z_filtered[i];
        result.PCL(i, 3) = velocity_filtered[i];
        result.PCL(i, 4) = intensity_filtered[i];
        result.PCL(i, 5) = range_filtered[i];
    }

    // lets free memory
    deallocate_array(ArrayType::FLOAT, (void *)dopplerResult_amp, 4,
                     dim1, dim2, dim3, dim4);
    deallocate_array(ArrayType::COMPLEX, (void *)dopplerFFTResult, 4,
                     dim1, dim2, dim3, dim4);
    deallocate_array(ArrayType::FLOAT, (void *)scale, 4,
                     dim1, dim2, 1, 1);
    deallocate_array(ArrayType::FLOAT, (void *)dopplerResultSumAllAntenna, 2,
                     dim3, dim4);
    deallocate_array(ArrayType::FLOAT, (void *)dopplerResultInDB, 2,
                     dim3, dim4);
    deallocate_array(ArrayType::BOOLEAN, (void *)cfarResult, 2,
                     dim3, dim4);
    deallocate_array(ArrayType::COMPLEX, (void *)AOAInput, 2,
                     cfg.NUM_TX * cfg.NUM_RX, det_peaks_indices_size);

    delete[] doppler_idx_abs;
    delete[] energy;
    delete[] det_peaks_indices;
    delete[] x_vector_double;
    delete[] y_vector_double;
    delete[] z_vector_double;
    delete[] velocity_vector;
    delete[] range_vector;
    delete[] valid_indices;
    delete[] x_filtered;
    delete[] y_filtered;
    delete[] z_filtered;
    delete[] velocity_filtered;
    delete[] intensity_filtered;
    delete[] range_filtered;

    if (range_fft_enable) {
        deallocate_array(ArrayType::COMPLEX, (void *)rangeFFTResult, 4,
                         dim1, dim2, dim3, dim4);
    }
    if (clutter_removal) {
        deallocate_array(ArrayType::COMPLEX, rangeFFT_clutterRemoved, 4,
                         dim1, dim2, dim3, dim4);
    }

    auto t_after_all = std::chrono::system_clock::now();
    printf("[PERF] frame2pointcloud excluding rangeFFT processing time: %.3fms\n",
           std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(
               t_after_all - t_after_range_fft)
               .count());

    return result;
}

