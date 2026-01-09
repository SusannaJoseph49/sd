#pragma once

#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <ostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <aifw/AIProcessHandler.h>
#include <aifw/aifw.h>
#include <stdint.h>

// Custom libraries
#include "MultiArray.h"
#include "MultiVector.h"
#include "config.hpp"
#include "logger.hpp"
#include "people_tracking.hpp"
#include "radar_processor.hpp"
#include "tracking_info.h"
#include "utils_pointcloud.hpp"
#include "utils_rtdp.hpp"

class MMWProcessHandler : public aifw::AIProcessHandler {
public:
    MMWProcessHandler();
    ~MMWProcessHandler();

    AIFW_RESULT parseData(
        void *data,
        uint16_t count,
        float *parsedData,
        AIModelAttribute *modelAttribute);

    AIFW_RESULT preProcessData(
        std::shared_ptr<aifw::AIDataBuffer> buffer,
        uint16_t countInputSets,
        float **invokeInput,
        AIModelAttribute *modelAttribute);

    AIFW_RESULT postProcessData(
        std::shared_ptr<aifw::AIDataBuffer> buffer,
        float *resultData,
        AIModelAttribute *modelAttribute);

    int n_frames_slow;

    Config cfg;
    Config cfg_slow;

    RadarProcessor radar_processor;
    PeopleTracker *people_tracker;

    bool room_cali;

    std::map<std::string, MultiVector<float, 2>> room_cali_info;

    std::vector<float> distance_range = {0.3, 10.0};
    std::vector<float> azimuth_range = {-6.0, 6.0};

    int frames_track = 3;      // Number of frames to track
    int max_n_people = 3;

    std::deque<float> rangeFFT_mean_dpmap_time;

    bool init_tag_people_tracking = true;

    Track current_track;

    const int frames_track_init = 3;
    const float init_time = 2.0;

    int frames_pre;

    std::vector<Track> track_history;

    std::vector<float> rangeFFT_mean_sleep_time;

    const float stft_timeWindow = 12.0;
    const float dpmap_timeWindow = 1800.0;
    const float time_shift = 30.0;
    const float time_w = stft_timeWindow + time_shift;

    const std::vector<float> RER_freq_range = {
        10.0 / 60.0,
        35.0 / 60.0
    };

    int num_frame_w;
    int num_frame_shift;

    std::vector<float> dpmap_freq;
    float freq_step = (5.0 / 2.0) / 128.0;

    std::vector<size_t> dpmap_freq_valid_idx;

    MultiVector<float, 3> input_dpmap;

    Track track;
    std::string trackString;

    int frame_no = -1;

#ifdef USE_CPP_CODE
    std::vector<MultiVector<std::complex<float>, 3>> rangeFFT_mean_sleep;
#else
    std::deque<C_complex ***> rangeFFT_mean_dpmap;
    std::vector<C_complex ***> rangeFFT_mean_sleep;
#endif

private:
    AIFW_RESULT dopplerMapGeneration(
        std::vector<std::string> &track_people_list);

    void fillRFSignal(
        MultiVector<std::complex<float>, 4> &RF_signal);

    void fillRFSignal(void *RF_signal);

    size_t num_elements;

    MultiVector<std::complex<float>, 4> frame_reshape;
};