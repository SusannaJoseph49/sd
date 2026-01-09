#include "high_frequency_preprocessor.h"
#include "common.h"
#include "low_frequency_preprocessor.h"
#include "preprocessor_queue.h"
#include "profile_tool.h"

#include <chrono>     // For std::chrono::milliseconds
#include <ctime>      // For timespec
#include <errno.h>    // For ETIMEDOUT
#include <pthread.h>
#include <semaphore.h>
#include <unistd.h>

#define LOCKQ \
    do { \
        pthread_mutex_lock(&m_lock); \
    } while (0)

#define UNLOCKQ \
    do { \
        pthread_mutex_unlock(&m_lock); \
    } while (0)

float g_data[49152];
extern PreprocessorQueue g_ipc_queue;
extern ProfileTool g_profile_tool;

const size_t MAX_QUEUE_CAPACITY = 50;

HighFreqPreprocessor::HighFreqPreprocessor(aifw::AIModelService *aiservice) {
    m_aiservice = aiservice;
    m_low_task = new LowFreqPreprocessor(aiservice);

    num_elements = cfg.ADC_SAMPLES * cfg.NUM_CHIRPS * cfg.NUM_RX * cfg.NUM_TX;

    n_frames_slow = 5;
    cfg_slow = cfg;
    cfg_slow.NUM_CHIRPS = n_frames_slow;
    cfg_slow.BURST_PER_FRAME = n_frames_slow;
    cfg_slow.BURST_PERIOD = cfg_slow.FRAME_Period * fast_pow(10, 3);
    cfg_slow.init_doppler();

    people_tracker = new PeopleTracker(cfg);
    room_cali = false;

    frames_pre = static_cast<int>(cfg.FRAME_Rate * init_time);

    frame_data_matrix_c =
        static_cast<c_complex **>(
            allocate_array(ArrayType::COMPLEX, 2, num_elements, 1));

    frame_reshape_c =
        static_cast<c_complex ****>(
            allocate_array(ArrayType::COMPLEX, 4,
                           cfg.NUM_TX,
                           cfg.NUM_RX,
                           cfg.NUM_CHIRPS,
                           cfg.ADC_SAMPLES));

    frame_reshape_slow_c =
        static_cast<c_complex ****>(
            allocate_array(ArrayType::COMPLEX, 4,
                           cfg.NUM_TX,
                           cfg.NUM_RX,
                           cfg.NUM_CHIRPS,
                           cfg.ADC_SAMPLES));
}

HighFreqPreprocessor::~HighFreqPreprocessor() {
    delete m_low_task;
    delete people_tracker;

    deallocate_array(ArrayType::COMPLEX,
                     (void *)frame_data_matrix_c,
                     2,
                     num_elements,
                     1);

    deallocate_array(ArrayType::COMPLEX,
                     (void *)frame_reshape_c,
                     4,
                     cfg.NUM_TX,
                     cfg.NUM_RX,
                     cfg.NUM_CHIRPS,
                     cfg.ADC_SAMPLES);

    deallocate_array(ArrayType::COMPLEX,
                     (void *)frame_reshape_slow_c,
                     4,
                     cfg.NUM_TX,
                     cfg.NUM_RX,
                     cfg.NUM_CHIRPS,
                     cfg.ADC_SAMPLES);

    while (rangeFFT_matrix_mem_pool.size()) {
        c_complex ***temp = rangeFFT_matrix_mem_pool.back();
        deallocate_array(ArrayType::COMPLEX,
                         (void *)temp,
                         3,
                         cfg.NUM_TX,
                         cfg.NUM_RX,
                         cfg.NUM_RANGE_BINS);
        rangeFFT_matrix_mem_pool.pop_back();
    }

    sem_destroy(&m_signal);
    pthread_mutex_destroy(&m_lock);
}

int HighFreqPreprocessor::init(void) {
    // TODO: create thread another function to check success and fail
    // TODO: free allocated resource when if failed

    int res = sem_init(&m_signal, 0, 0);
    printf("high_freq: signal init %d\n", res);
    if (res != 0) {
        return -1;
    }

    res = pthread_mutex_init(&m_lock, NULL);
    printf("high_freq: lock result %d\n", res);
    if (res != 0) {
        return -1;
    }

#ifndef __LINUX__
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        printf("high_freq: failed pthread_attr_init");
        return -1;
    }

    pthread_attr_setstacksize(&attr, 16 * 1024);

    if (pthread_create(&m_tid, &attr,
                       &HighFreqPreprocessor::runner,
                       this) != 0) {
        printf("high_freq: pthread_create error");
        return -1;
    }

    pthread_setname_np(m_tid, "HF_Processor");
    printf("high_freq: High Frequency Processor thread created.\n");
#else
    if (pthread_create(&m_tid, NULL,
                       &HighFreqPreprocessor::runner,
                       this) != 0) {
        printf("high_freq: pthread_create error");
        return -1;
    }

    pthread_setname_np(m_tid, "HF_Processor");
    printf("high_freq: High Frequency Processor thread created.\n");
#endif

    m_low_task->init();
    return 0;
}

void HighFreqPreprocessor::deinit(void) {
    // TODO
    printf("high_freq: wait high freq runner termination\n");
    pthread_join(m_tid, NULL);

    m_low_task->deinit();
    printf("high_freq: <-- %s\n", __FUNCTION__);
}

void HighFreqPreprocessor::peopleTracking() {
    // Take all available frames up to frames_track_init (like Python's [-frames_track:])
    size_t fast_frames_to_take =
        pcl_fast_history.size() < (size_t)frames_track_init
            ? pcl_fast_history.size()
            : (size_t)frames_track_init;

    size_t **pcl_fast_vec_shape = new size_t *[fast_frames_to_take];
    float ***pcl_fast_vec = new float **[fast_frames_to_take];

    for (int i = 0; i < fast_frames_to_take; i++) {
        pcl_fast_vec_shape[i] = new size_t[2];
    }

    for (size_t i = 0; i < fast_frames_to_take; i++) {
        // Get index from the end of history
        size_t hist_idx = pcl_fast_history.size() - fast_frames_to_take + i;

        pcl_fast_vec[i] =
            new float *[pcl_fast_history[hist_idx].get_shape()[0]];
        pcl_fast_vec_shape[i][0] =
            pcl_fast_history[hist_idx].get_shape()[0];

        for (size_t j = 0;
             j < pcl_fast_history[hist_idx].get_shape()[0]; j++) {
            pcl_fast_vec[i][j] =
                new float[pcl_fast_history[hist_idx].get_shape()[1]];
            pcl_fast_vec_shape[i][1] =
                pcl_fast_history[hist_idx].get_shape()[1];

            for (size_t k = 0;
                 k < pcl_fast_history[hist_idx].get_shape()[1]; k++) {
                pcl_fast_vec[i][j][k] =
                    pcl_fast_history[hist_idx]({j, k});
            }
        }
    }

    size_t slow_frames_to_take =
        pcl_slow_history.size() < (size_t)frames_track_init
            ? pcl_slow_history.size()
            : (size_t)frames_track_init;

    float ***pcl_slow_vec;
    size_t **pcl_slow_vec_shape;

    if (slow_frames_to_take > 0) {
        pcl_slow_vec = new float **[slow_frames_to_take];
        pcl_slow_vec_shape = new size_t *[slow_frames_to_take];

        for (int i = 0; i < slow_frames_to_take; i++) {
            pcl_slow_vec_shape[i] = new size_t[2];
        }

        for (size_t i = 0; i < slow_frames_to_take; i++) {
            // Get index from the end of history
            size_t hist_idx =
                pcl_slow_history.size() - slow_frames_to_take + i;

            pcl_slow_vec[i] =
                new float *[pcl_slow_history[hist_idx].get_shape()[0]];
            pcl_slow_vec_shape[i][0] =
                pcl_slow_history[hist_idx].get_shape()[0];

            for (size_t j = 0;
                 j < pcl_slow_history[hist_idx].get_shape()[0]; j++) {
                pcl_slow_vec[i][j] =
                    new float[pcl_slow_history[hist_idx].get_shape()[1]];
                pcl_slow_vec_shape[i][1] =
                    pcl_slow_history[hist_idx].get_shape()[1];

                for (size_t k = 0;
                     k < pcl_slow_history[hist_idx].get_shape()[1]; k++) {
                    pcl_slow_vec[i][j][k] =
                        pcl_slow_history[hist_idx]({j, k});
                }
            }
        }
    }

    SD_LOGD("===People Counting Process===\n");

    auto t7 = std::chrono::system_clock::now();

    people_tracker->people_counting_6_c(
        pcl_fast_vec,
        fast_frames_to_take,
        pcl_fast_vec_shape,
        pcl_slow_vec,
        slow_frames_to_take,
        pcl_slow_vec_shape,
        current_track,
        distance_range,
        azimuth_range,
        room_cali_info,
        max_n_people);

    auto t8 = std::chrono::system_clock::now();

    printf("people_counting_6 processing time: %.3fms\n",
           std::chrono::duration_cast<
               std::chrono::duration<float, std::milli>>(t8 - t7)
               .count());

    SD_LOGD("Tracking results after update:\n");

    if (current_track.tracks.empty()) {
        SD_LOGD("No existing tracks\n");
    } else {
        SD_LOGD("Number of tracked objects: %ld\n",
                current_track.tracks.size());
        SD_LOGD("Moving objects: %ld\n",
                current_track.moving_list.size());
        SD_LOGD("Static objects: %ld\n",
                current_track.static_list.size());

        for (const auto &[track_id, track_info] : current_track.tracks) {
            SD_LOGD("Track %s:\n", track_id.c_str());
            SD_LOGD("Position: (%f, %f, %f)\n",
                    track_info.loc({0, 0}),
                    track_info.loc({0, 1}),
                    track_info.loc({0, 2}));
            SD_LOGD("Status: %s\n", track_info.status.c_str());
        }
    }

    // track_history_init.push_back(current_track);
    g_ipc_queue.track_history_push(current_track);

    // clean memory (fast)
    for (size_t i = 0; i < fast_frames_to_take; ++i) {
        delete[] pcl_fast_vec_shape[i];
    }
    delete[] pcl_fast_vec_shape;

    for (size_t i = 0; i < fast_frames_to_take; ++i) {
        size_t hist_idx =
            pcl_fast_history.size() - fast_frames_to_take + i;
        for (size_t j = 0;
             j < pcl_fast_history[hist_idx].get_shape()[0]; ++j) {
            delete[] pcl_fast_vec[i][j];
        }
        delete[] pcl_fast_vec[i];
    }
    delete[] pcl_fast_vec;

    // clean memory (slow)
    if (slow_frames_to_take > 0) {
        for (size_t i = 0; i < slow_frames_to_take; ++i) {
            delete[] pcl_slow_vec_shape[i];
        }
        delete[] pcl_slow_vec_shape;

        for (size_t i = 0; i < slow_frames_to_take; ++i) {
            size_t hist_idx =
                pcl_slow_history.size() - slow_frames_to_take + i;
            for (size_t j = 0;
                 j < pcl_slow_history[hist_idx].get_shape()[0]; ++j) {
                delete[] pcl_slow_vec[i][j];
            }
            delete[] pcl_slow_vec[i];
        }
        delete[] pcl_slow_vec;
    }
}

int HighFreqPreprocessor::initNPeopleWithCurrentFrame(void) {
    SD_LOGD("=== Debug: init_n_people Input ===\n");
    SD_LOGD("Current frame number: %d\n", frame_no);
    SD_LOGD("Buffer contains frames %d to %d\n",
            frame_no,
            static_cast<int>(frame_no - pcl_fast_history.size() + 1));
    SD_LOGD("Number of frames in PCL: %ld\n", pcl_fast_history.size());

    auto t5 = std::chrono::system_clock::now();

    // Call init n people with current frame number
    size_t frames_to_take = pcl_fast_history.size();
    float ***pcl_vec = nullptr;
    size_t **pcl_vec_shape = nullptr;

    if (frames_to_take > 0) {
        pcl_vec = new float **[frames_to_take];
        pcl_vec_shape = new size_t *[frames_to_take];

        for (size_t i = 0; i < frames_to_take; i++) {
            pcl_vec_shape[i] = new size_t[2];
        }

        for (size_t i = 0; i < frames_to_take; i++) {
            size_t hist_idx = pcl_fast_history.size() - frames_to_take + i;

            pcl_vec[i] =
                new float *[pcl_fast_history[hist_idx].get_shape()[0]];
            pcl_vec_shape[i][0] =
                pcl_fast_history[hist_idx].get_shape()[0];

            for (size_t j = 0;
                 j < pcl_fast_history[hist_idx].get_shape()[0]; j++) {
                pcl_vec[i][j] =
                    new float[pcl_fast_history[hist_idx].get_shape()[1]];
                pcl_vec_shape[i][1] =
                    pcl_fast_history[hist_idx].get_shape()[1];

                for (size_t k = 0;
                     k < pcl_fast_history[hist_idx].get_shape()[1]; k++) {
                    pcl_vec[i][j][k] =
                        pcl_fast_history[hist_idx]({j, k});
                }
            }
        }
    }

    auto result = people_tracker->init_n_people_c(
        pcl_vec,
        frames_to_take,
        pcl_vec_shape,
        distance_range.data(),
        azimuth_range.data(),
        frames_track,
        2,      // dis_dim
        room_cali_info);

    auto init_PCL = std::get<0>(result);
    auto init_PCL_shape = std::get<1>(result);
    auto n_people = std::get<2>(result);
    auto init_track = std::get<3>(result);

    auto t6 = std::chrono::system_clock::now();

    printf("init_n_people processing time: %.3fms\n",
           std::chrono::duration_cast<
               std::chrono::duration<float, std::milli>>(t6 - t5)
               .count());

    SD_LOGD("Initial: %d moving people\n", n_people);

    if (n_people > 0) {
        current_track = init_track;
        g_ipc_queue.track_history_push(current_track);
        init_tag_people_tracking = false;
        SD_LOGD("Initialization successful, switching to normal tracking\n");
    }

    if (init_PCL_shape != nullptr) {
        deallocate_array(ArrayType::FLOAT,
                         (void *)init_PCL,
                         2,
                         init_PCL_shape[0],
                         init_PCL_shape[1]);
        delete[] init_PCL_shape;
    }

    if (frames_to_take > 0) {
        for (size_t i = 0; i < frames_to_take; ++i) {
            delete[] pcl_vec_shape[i];
        }
        delete[] pcl_vec_shape;

        for (size_t i = 0; i < frames_to_take; ++i) {
            size_t hist_idx = pcl_fast_history.size() - frames_to_take + i;
            for (size_t j = 0;
                 j < pcl_fast_history[hist_idx].get_shape()[0]; ++j) {
                delete[] pcl_vec[i][j];
            }
            delete[] pcl_vec[i];
        }
        delete[] pcl_vec;
    }

    return 0;
}

int HighFreqPreprocessor::handle_message(
    float *data,
    size_t data_size,
    uint16_t driver_frame_id) {

    frame_no++;

    printf("\n----- handle message ----- frame_no: %03d, driver_frame_id: %03d\n",
           frame_no, driver_frame_id);

    for (size_t i = 0; i < num_elements; ++i) {
        frame_data_matrix_c[i][0] =
            { static_cast<float>(((float *)data)[i]), 0.0 };
    }

    static auto totalParse_start = std::chrono::system_clock::now();
    auto t11 = std::chrono::system_clock::now();

    int samples_per_chirp = cfg.ADC_SAMPLES;

    for (int tx = 0; tx < cfg.NUM_TX; tx++) {
        for (int rx = 0; rx < cfg.NUM_RX; rx++) {
            for (int burst = 0; burst < cfg.NUM_CHIRPS; burst++) {
                for (int sample = 0; sample < samples_per_chirp; sample++) {

                    int frame_idx =
                        tx * (cfg.NUM_RX * samples_per_chirp * cfg.NUM_CHIRPS) +
                        burst * (cfg.NUM_TX * cfg.NUM_RX * samples_per_chirp) +
                        rx * samples_per_chirp + sample;

                    if (frame_idx < num_elements) {
                        frame_reshape_c[tx][rx][burst][sample] =
                            frame_data_matrix_c[frame_idx][0];
                    }
                }
            }
        }
    }

    /////////////////////////////////////////////
    // Point cloud generation
    /////////////////////////////////////////////

    pointCloudGeneration();

    auto t12 = std::chrono::system_clock::now();
    printf("Total Preprocessing including fast and slow PCL %.3fms\n",
           std::chrono::duration_cast<
               std::chrono::duration<float, std::milli>>(t12 - t11)
               .count());

    /////////////////////////////////////////////
    // People tracking
    /////////////////////////////////////////////

    if (pcl_fast_history.size() >= frames_pre) {
        auto t13 = std::chrono::system_clock::now();

        if (init_tag_people_tracking) {
            return initNPeopleWithCurrentFrame();
        }

        peopleTracking();

        auto t14 = std::chrono::system_clock::now();
        printf("Total People Tracking time %.3fms\n",
               std::chrono::duration_cast<
                   std::chrono::duration<float, std::milli>>(t14 - t13)
                   .count());
    }

    // it is frame number and post signal to aifw task
    m_low_task->push_data(frame_no);

    return 0;
}

queue_item o_item;

void HighFreqPreprocessor::run(void) {
    printf("high_freq: -->%s\n", __FUNCTION__);

    while (1) {
        wait_signal();
        LOCKQ;

        if (m_queue.empty()) {
            UNLOCKQ;
            continue;
        }

        o_item = m_queue.front();
        m_queue.pop_front();
        UNLOCKQ;

        g_profile_tool.push_profile(ProfileTool::HIGH_FREQ, ProfileTool::START);
        handle_message(o_item.data, 49152, o_item.frame_id);
        g_profile_tool.push_profile(ProfileTool::HIGH_FREQ, ProfileTool::END);

        if (frame_no == 403) {
            break;
        }
    }

    printf("high_freq: wait low task signal\n");
    m_low_task->wait_task_done();
    printf("high_freq: <--%s\n", __FUNCTION__);
}

void *HighFreqPreprocessor::runner(void *arg) {
    char thread_name[16];

#ifndef __LINUX__
    if (pthread_getname_np(pthread_self(), thread_name)) {
        strncpy((char *)thread_name, "NONE", 5);
    }
#else
    if (pthread_getname_np(pthread_self(), thread_name,
                           sizeof(thread_name))) {
        strncpy(thread_name, "NONE", 5);
    }
#endif

    printf("[%s] Thread started\n", thread_name);
    HighFreqPreprocessor *instance =
        static_cast<HighFreqPreprocessor *>(arg);
    instance->run();
    printf("[%s] Thread exiting\n", thread_name);
    return nullptr;
}

void HighFreqPreprocessor::pointCloudGeneration() {
    auto t1 = std::chrono::system_clock::now();
    float frame_time_cur = cfg.FRAME_Period * 0.001 * frame_no;

    auto pcl_result =
        radar_processor.frame2pointcloud_2_c(
            frame_reshape_c,
            cfg,
            true,   // range_fft_enable
            100,    // max_points
            "6432", // radar_type
            0.0,    // min_vel_PCL_used
            true,   // clutter_removal
            0.7,    // cfar_threshold_used
            false);

    auto t2 = std::chrono::system_clock::now();

    size_t pcl_points  = pcl_result.PCL.get_shape()[0];
    size_t pcl_columns = pcl_result.PCL.get_shape()[1];
    size_t pcl_bytes   = pcl_points * pcl_columns * sizeof(float);

    size_t rangefft_elements =
        pcl_result.rangeFFT_mean.get_shape()[0] *
        pcl_result.rangeFFT_mean.get_shape()[1] *
        pcl_result.rangeFFT_mean.get_shape()[2] *
        pcl_result.rangeFFT_mean.get_shape()[3];

    size_t rangefft_bytes =
        rangefft_elements * sizeof(std::complex<float>);

    SD_LOGD("=== PCL BYTE SIZE ANALYSIS ===\n");
    SD_LOGD("PCL data bytes: %zu bytes (%zu points, %zu columns)\n",
            pcl_bytes, pcl_points, pcl_columns);

    printf("Fast-time PCL processing time: %.3fms\n",
           std::chrono::duration_cast<
               std::chrono::duration<float, std::milli>>(t2 - t1)
               .count());

    if (pcl_result.rangeDoppler_mean > 1.0) {
        pcl_result.PCL = MultiVector<float, 2>({0, 6}, 0.0);
        SD_LOGD("No fast-time PCL at frame %d\n", frame_no);
    }

    if (pcl_fast_history.size() >= frames_pre) {
        pcl_fast_history.pop_front();
    }
    pcl_fast_history.push_back(pcl_result.PCL);

    c_complex ***rangeFFT_matrix =
        static_cast<c_complex ***>(
            allocate_array(ArrayType::COMPLEX,
                           3,
                           cfg.NUM_TX,
                           cfg.NUM_RX,
                           cfg.NUM_RANGE_BINS));

    for (int tx = 0; tx < cfg.NUM_TX; tx++) {
        for (int rx = 0; rx < cfg.NUM_RX; rx++) {
            for (int k = 0; k < cfg.NUM_RANGE_BINS; k++) {
                rangeFFT_matrix[tx][rx][k] = {0.0, 0.0};
            }
        }
    }

    for (int tx = 0; tx < cfg.NUM_TX; tx++) {
        for (int rx = 0; rx < cfg.NUM_RX; rx++) {
            for (int range_bin = 0;
                 range_bin < cfg.NUM_RANGE_BINS;
                 range_bin++) {

                rangeFFT_matrix[tx][rx][range_bin] = {
                    pcl_result.rangeFFT_mean(
                        {0,
                         static_cast<size_t>(tx),
                         static_cast<size_t>(rx),
                         static_cast<size_t>(range_bin)})
                        .real(),
                    pcl_result.rangeFFT_mean(
                        {0,
                         static_cast<size_t>(tx),
                         static_cast<size_t>(rx),
                         static_cast<size_t>(range_bin)})
                        .imag()};
            }
        }
    }

    rangeFFT_mean.push_back(rangeFFT_matrix);
    g_ipc_queue.dpmap_push(rangeFFT_matrix);
    rangeFFT_matrix_mem_pool.push_back(rangeFFT_matrix);
    g_ipc_queue.dpmap_time_push(frame_time_cur);

    if (rangeFFT_mean.size() > n_frames_slow) {
        rangeFFT_mean.pop_front();
    }

    if (rangeFFT_mean.size() == n_frames_slow) {
        for (size_t tx = 0; tx < cfg_slow.NUM_TX; tx++) {
            for (size_t rx = 0; rx < cfg_slow.NUM_RX; rx++) {
                for (size_t hist_idx = 0;
                     hist_idx < n_frames_slow;
                     hist_idx++) {
                    for (size_t range_idx = 0;
                         range_idx < cfg_slow.NUM_RANGE_BINS;
                         range_idx++) {

                        frame_reshape_slow_c[tx][rx][hist_idx][range_idx] =
                            rangeFFT_mean[hist_idx][tx][rx][range_idx];
                    }
                }
            }
        }

        auto t3 = std::chrono::system_clock::now();

        auto pcl_result_slow =
            radar_processor.frame2pointcloud_2_c(
                frame_reshape_slow_c,
                cfg_slow,
                false,
                100,
                "6432",
                0.002,
                true,
                0.7,
                false);

        auto t4 = std::chrono::system_clock::now();

        printf("Slow-time PCL processing time: %.3fms\n",
               std::chrono::duration_cast<
                   std::chrono::duration<float, std::milli>>(t4 - t3)
                   .count());

        pcl_slow_history.push_back(pcl_result_slow.PCL);
    } else {
        pcl_slow_history.push_back(
            MultiVector<float, 2>({0, 6}, 0.0));
    }

    if (pcl_slow_history.size() > frames_pre) {
        pcl_slow_history.pop_front();
    }
}

void HighFreqPreprocessor::post_signal() {
    sem_post(&m_signal);
}

void HighFreqPreprocessor::wait_signal() {
    sem_wait(&m_signal);
}

/*
 * API
 */
queue_item g_item;
static int32_t dbg_idx = 0;

void HighFreqPreprocessor::push_data(
    float *data,
    size_t data_size,
    uint16_t frame_id) {

#ifdef MMWAVE_DATA_FROM_SENSOR
    LOCKQ;

    if (m_queue.size() >= MAX_QUEUE_CAPACITY) {
        m_queue.pop_front();
    }

    for (int i = 0; i < data_size; i++) {
        g_item.data[i] = data[i];
    }

    g_item.frame_id = frame_id;
    m_queue.push_back(g_item);

    UNLOCKQ;
    post_signal();
#else
    LOCKQ;

    for (int i = 0; i < data_size; i++) {
        g_item.data[i] = data[i];
    }

    m_queue.push_back(g_item);

    UNLOCKQ;
    post_signal();
#endif
}
