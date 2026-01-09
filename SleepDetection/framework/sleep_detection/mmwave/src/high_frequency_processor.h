#pragma once

#include <pthread.h>
#include <semaphore.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <mutex>
#include <vector>
#include <map>
#include <string>

#include "MultiArray.h"
#include "MultiVector.h"
#include "aifw/AIModelService.h"
#include "config.hpp"
#include "low_frequency_preprocessor.h"
#include "people_tracking.hpp"
#include "preprocessor_queue.h"
#include "radar_processor.hpp"
#include "tracking_info.h"

#ifdef USE_CPP_CODE
#include "utils_pointcloud.hpp"
#include "utils_rtdp.hpp"
#endif

typedef struct {
    float data[49152];
    uint16_t frame_id;
} queue_item;

class HighFreqPreprocessor {
public:
    HighFreqPreprocessor(aifw::AIModelService *aiservice);
    ~HighFreqPreprocessor();

    void push_data(float *data, size_t data_size, uint16_t frame_id = 0);
    int init(void);
    void deinit(void);

private:
    // task
    static void *runner(void *arg);
    void run(void);

    // signal
    void wait_signal();
    void post_signal();

    // logic
    void pointCloudGeneration(void);
    int handle_message(float *data, size_t data_size, uint16_t driver_frame_id);
    int initNPeopleWithCurrentFrame(void);
    void peopleTracking(void);

private:
    int n_frames_slow;
    size_t num_elements;

    Config cfg;
    Config cfg_slow;

    int frame_no = -1;
    int frames_pre;

    Track current_track;
    bool init_tag_people_tracking = true;

    std::map<std::string, MultiVector<float, 2>> room_cali_info;

    std::deque<MultiVector<float, 2>> pcl_fast_history;
    std::deque<MultiVector<float, 2>> pcl_slow_history;

    RadarProcessor radar_processor;
    PeopleTracker *people_tracker;

    bool room_cali;

    std::deque<float> rangeFFT_mean_dpmap_time;
    std::deque<c_complex *** > rangeFFT_mean;
    std::vector<c_complex *** > rangeFFT_matrix_mem_pool;

    // Variables for C Code
    c_complex **frame_data_matrix_c;
    c_complex ****frame_reshape_c;
    c_complex ****frame_reshape_slow_c;

    // const
    const float init_time = 2.0;
    const int frames_track_init = 3;

    std::vector<float> distance_range = {0.3, 10.0};
    std::vector<float> azimuth_range  = {-6.0, 6.0};

    int max_n_people = 3;
    int frames_track = 3;  // Number of frames to track

    std::deque<c_complex *** > rangeFFT_mean_dpmap;
    std::vector<Track> track_history_init;

    // task
    pthread_t m_tid;

    // signal
    sem_t m_signal;
    pthread_mutex_t m_lock;
    std::deque<queue_item> m_queue;

    // AI
    aifw::AIModelService *m_aiservice;
    LowFreqPreprocessor *m_low_task;
};