// /////////////////////////////////////////////////////////////////////////////
// /////////////////////////////////////////////////////////////////////////////

#include "MMWProcessHandler.h"

// CXX standard libraries
#include "MultiArray.h"
#include "aifw/AIDataBuffer.h"
#include "common.h"
#include "preprocessor_queue.h"

extern PreprocessorQueue g_ipc_queue;

MMWProcessHandler::MMWProcessHandler() {
    n_frames_slow = 8;
    cfg_slow = cfg;
    cfg_slow.NUM_CHIRPS = n_frames_slow;
    cfg_slow.BURST_PER_FRAME = n_frames_slow;
    cfg_slow.BURST_PERIOD = cfg_slow.FRAME_Period * fast_pow(10, 3);
    cfg_slow.init_doppler();

    people_tracker = new PeopleTracker(cfg);
    room_call = false;
    frames_pre = static_cast<int>(cfg.FRAME_Rate * init_time);
    num_frame_w = static_cast<int>(std::round(time_w * cfg.FRAME_Rate));
    num_frame_shift = static_cast<int>(std::round(time_shift * cfg.FRAME_Rate));

    dpmap_freq.reserve(129);
    for (size_t i = 0; i < 129; ++i) {
        dpmap_freq[i] = i * freq_step;
    }

    for (size_t i = 0; i < dpmap_freq.size(); ++i) {
        if (dpmap_freq[i] >= 0.1 && dpmap_freq[i] <= 1.0) {
            dpmap_freq_valid_idx.push_back(i);
        }
    }

    num_elements = cfg.ADC_SAMPLES * cfg.NUM_CHIRPS * cfg.NUM_RX * cfg.NUM_TX;
    input_dpmap = MultiVector<float, 3>({1, 960, 46}, 0.0f);
}

MMWProcessHandler::~MMWProcessHandler() {
    delete people_tracker;
}

AIFW_RESULT MMWProcessHandler::dopplerMapGeneration(
    std::vector<std::string> &track_people_list) {

    while (!g_ipc_queue.dpmap_empty()) {
        rangeFFT_mean_sleep.push_back(g_ipc_queue.dpmap_get());
        rangeFFT_mean_sleep_time.push_back(g_ipc_queue.dpmap_time_get());
    }

    // Only keep the necessary rangeFFT
    while (rangeFFT_mean_sleep.size() > num_frame_w) {
        rangeFFT_mean_sleep.erase(rangeFFT_mean_sleep.begin());
    }
    while (rangeFFT_mean_sleep_time.size() > num_frame_w) {
        rangeFFT_mean_sleep_time.erase(rangeFFT_mean_sleep_time.begin());
    }

    SD_LOGD("rangeFFT_mean_sleep: %ld\n", rangeFFT_mean_sleep.size());
    SD_LOGD("rangeFFT_mean_sleep_time: %ld\n", rangeFFT_mean_sleep_time.size());

    // If no track_history_init, continue
    if (g_ipc_queue.track_history_empty()) {
        return AIFW_INFERENCE_PROCEEDING;
    }

    // Clear Buffer of track_history
    if (track_history.size() > 2) {
        track_history.erase(track_history.begin(), track_history.end() - 2);
    }

    // Clear Buffer of track_history_init
    if (g_ipc_queue.track_history_size() > 50) {
        // todo: add index
        g_ipc_queue.track_history_erase();
    }

    track = g_ipc_queue.track_history_get();

    // Create a vector that combines both lists
    track_people_list.reserve(
        track.static_list.size() +
        track.moving_list.size());

    track_people_list.insert(
        track_people_list.end(),
        track.static_list.begin(),
        track.static_list.end());

    track_people_list.insert(
        track_people_list.end(),
        track.moving_list.begin(),
        track.moving_list.end());

    // Copy sleep-related data for both static and moving people
    if (!track_history.empty()) {
        SD_LOGD("track_history.size(): %ld\n", track_history.size());

        const Track &track_prev = track_history.back();

        for (const auto &p : track_people_list) {
            if (track_prev.tracks.find(p) != track_prev.tracks.end()) {
                track.tracks.at(p).copySleepData(
                    track_prev.tracks.at(p));
                SD_LOGD("copySleepData of %s\n", p.c_str());
            }
        }
    }

    return AIFW_OK;
}

#ifdef USE_CPP_CODE
void MMWProcessHandler::fillRFSignal(
    MultiVector<std::complex<float>, 4> &RF_signal) {

    for (size_t frame = 0; frame < rangeFFT_mean_sleep.size(); frame++) {
        for (size_t tx = 0; tx < cfg.NUM_TX; tx++) {
            for (size_t rx = 0; rx < cfg.NUM_RX; rx++) {
                for (size_t range_bin = 0;
                     range_bin < cfg.NUM_RANGE_BINS;
                     range_bin++) {

                    RF_signal({frame, tx, rx, range_bin}) =
                        rangeFFT_mean_sleep[frame](
                            {tx, rx, range_bin});
                }
            }
        }
    }
}
#else
void MMWProcessHandler::fillRFSignal(void *rf_signal) {
    c_complex ****RF_signal =
        static_cast<c_complex ****>(rf_signal);

    for (size_t frame = 0; frame < rangeFFT_mean_sleep.size(); frame++) {
        for (size_t tx = 0; tx < cfg.NUM_TX; tx++) {
            for (size_t rx = 0; rx < cfg.NUM_RX; rx++) {
                for (size_t range_bin = 0;
                     range_bin < cfg.NUM_RANGE_BINS;
                     range_bin++) {

#ifdef USE_CPP_CODE
                    RF_signal[frame][tx][rx][range_bin] = {
                        rangeFFT_mean_sleep[frame](
                            {tx, rx, range_bin}).real(),
                        rangeFFT_mean_sleep[frame](
                            {tx, rx, range_bin}).imag()
                    };
#else
                    RF_signal[frame][tx][rx][range_bin] =
                        rangeFFT_mean_sleep[frame][tx][rx][range_bin];
#endif
                }
            }
        }
    }
}
#endif

#define AIFW_RETURN(res) \
    do { \
        if (res != AIFW_OK) { \
            printf("return here %d\n", __LINE__); \
        } \
        return res; \
    } while (0)

AIFW_RESULT MMWProcessHandler::parseData(void *data,uint16_t count,float *parsedData,AIModelAttribute *modelAttribute) {
    if (!data) {
        SD_LOGD("raw data from source is NULL");
        AIFW_RETURN(AIFW_INVALID_ARG);
    }
    if (!parsedData) {
        SD_LOGD("parsed data buffer argument is NULL");
        AIFW_RETURN(AIFW_INVALID_ARG);
    }
    frame_no = *((float *)data);
    printf("AIFW %s handle data %f %d %d\n", __FUNCTION__,*((float *)data),count,frame_no);
    static auto totalParse_start =std::chrono::system_clock::now();
    ////////////////////////////////////////////////////////////////
    // Doppler map generation
    ////////////////////////////////////////////////////////////////
    // Retrieve data from rangeFFT_mean_dpmap queue
    auto t15 = std::chrono::system_clock::now();
    std::vector<std::string> track_people_list;
    AIFW_RESULT res =
        dopplerMapGeneration(track_people_list);

    if (res == AIFW_INFERENCE_PROCEEDING) {
        AIFW_RETURN(AIFW_INFERENCE_PROCEEDING);
    }

    for (const auto &p : track_people_list) {
        // Iterate through static_list
        const std::vector<bool> &static_his =
            track.tracks.at(p).static_his;

        // Calculate static_ratio (sum of true values divided by length)
        float static_ratio = 0;
        for (bool value : static_his) {
            if (value == true) ++static_ratio;
        }

        static_ratio =
            static_ratio /
            static_cast<float>(static_his.size());

        SD_LOGD("frame_no %d, frame_no_s %d, num_frame_w %d\n",
                frame_no,
                track.tracks.at(p).frame_no_s,
                num_frame_w);

        SD_LOGD("static_ratio of person %s is %f\n",
                p.c_str(),
                static_ratio);

        if ((frame_no >=(track.tracks.at(p).frame_no_s + num_frame_w - 1)) && (track.tracks.at(p).frame_no_s > 0 || static_ratio > 0.9)) {
            // Select dpmap range
            track.tracks.at(p).sel_range_dpmap = 3.0;
            // Time shifting
            track.tracks.at(p).frame_no_s = frame_no - num_frame_w + num_frame_shift + 1;
#ifdef USE_CPP_CODE
            // Convert rangeFFT_mean_sleep_time vector to RF_time
            std::vector<float> RF_time = rangeFFT_mean_sleep_time;

            // Create 4D RF_signal using MultiVector
            std::vector<size_t> dimensions = {
                rangeFFT_mean_sleep.size(),   // frames
                static_cast<size_t>(cfg.NUM_TX), // TX
                static_cast<size_t>(cfg.NUM_RX), // RX
                static_cast<size_t>(cfg.NUM_RANGE_BINS) // range bins
            };

            MultiVector<std::complex<float>, 4> RF_signal(
                dimensions,
                std::complex<float>(0, 0)
            );

            // Fill RF_signal with data from the new MultiVector structure
            fillRFSignal(RF_signal);

            // Print RF_time dimension
            SD_LOGD("RF_time dimension: %ld\n", RF_time.size());

            const auto &shape = RF_signal.get_shape();

            // RF_time - RF_time[0]
            float RF_time_first = RF_time[0];  // Store RF_time[0]
            for (float &val : RF_time) {
                val -= RF_time_first;
            }

            auto t9 = std::chrono::system_clock::now();

            // Dpmap calculation
            auto result = rt_cal_dpmap(
                RF_time,
                RF_signal,
                cfg,
                5.0,                     // Fs
                stft_timeWindow,
                RER_freq_range,
                track.tracks.at(p).sel_range_dpmap,
                3,                       // n_sel_ant (default value)
                1.0,                     // range_search
                "rotate"                 // method
            );

            auto dpmap_time_cur = std::get<0>(result);
            auto dpmap_freq_cur = std::get<1>(result);
            auto dpmap_cur      = std::get<2>(result);
            auto RER_cur        = std::get<3>(result);

            auto t10 = std::chrono::system_clock::now();

            printf(
                "rt_cal_dpmap processing time: %.3fms\n",
                std::chrono::duration_cast<
                    std::chrono::duration<float, std::milli>>(
                    t10 - t9
                ).count()
            );
#else
            size_t RF_time_size = rangeFFT_mean_sleep_time.size();
            float *RF_time = new float[RF_time_size];

            for (size_t size = 0; size < RF_time_size; size++) {
                RF_time[size] = rangeFFT_mean_sleep_time[size];
            }

            // Create 4D RF_signal using MultiVector
            C_complex ****RF_signal =
                static_cast<C_complex ****>(allocate_array(
                    ArrayType::COMPLEX,
                    4,
                    rangeFFT_mean_sleep.size(),
                    static_cast<size_t>(cfg.NUM_TX),
                    static_cast<size_t>(cfg.NUM_RX),
                    static_cast<size_t>(cfg.NUM_RANGE_BINS)
                ));

            for (int i = 0; i < rangeFFT_mean_sleep.size(); i++) {
                for (int j = 0; j < static_cast<size_t>(cfg.NUM_TX); j++) {
                    for (int k = 0; k < static_cast<size_t>(cfg.NUM_RX); k++) {
                        for (int l = 0; l < static_cast<size_t>(cfg.NUM_RANGE_BINS); l++) {
                            RF_signal[i][j][k][l] = {0, 0};
                        }
                    }
                }
            }

            // Fill RF_signal with data from the new MultiVector structure
            fillRFSignal(RF_signal);

            // Print RF_time dimension
            SD_LOGD("RF_time dimension: %ld\n", RF_time_size);

            size_t RF_signal_shape[4] = {
                rangeFFT_mean_sleep.size(),
                static_cast<size_t>(cfg.NUM_TX),
                static_cast<size_t>(cfg.NUM_RX),
                static_cast<size_t>(cfg.NUM_RANGE_BINS)
            };

            // RF_time - RF_time[0]
            float RF_time_first = RF_time[0];  // Store RF_time[0]
            for (int i = 0; i < RF_time_size; i++) {
                RF_time[i] -= RF_time_first;
            }

            auto t9 = std::chrono::system_clock::now();

            // Dpmap calculation
            auto result = rt_cal_dpmap_c(
                RF_time,
                RF_time_size,
                RF_signal,
                RF_signal_shape,
                cfg,
                5.0,                     // Fs
                stft_timeWindow,
                RER_freq_range,
                track.tracks.at(p).sel_range_dpmap,
                3,                       // n_sel_ant (default value)
                1.0,                     // range_search
                "rotate"                 // method
            );

            auto dpmap_time_cur = std::get<0>(result);
            auto dpmap_freq_cur = std::get<1>(result);
            auto dpmap_cur = std::get<2>(result);
            auto RER_cur   = std::get<3>(result);

            auto t10 = std::chrono::system_clock::now();

            printf(
                "rt_cal_dpmap processing time: %.3fms\n",
                std::chrono::duration_cast<
                    std::chrono::duration<float, std::milli>>(
                    t10 - t9
                ).count()
            );

            deallocate_array(
                ArrayType::COMPLEX,
                RF_signal,
                4,
                rangeFFT_mean_sleep.size(),
                static_cast<size_t>(cfg.NUM_TX),
                static_cast<size_t>(cfg.NUM_RX),
                static_cast<size_t>(cfg.NUM_RANGE_BINS)
            );

            delete[] RF_time;
#endif
            // dpmap_time_cur += RF_time[0]
            for (float &t : dpmap_time_cur) {
                t += RF_time_first;
            }

            // Concatenate dpmap_time
            track.tracks.at(p).dpmap_time.insert(
                track.tracks.at(p).dpmap_time.end(),
                dpmap_time_cur.begin(),
                dpmap_time_cur.end()
            );

            // Concatenate dpmap over axis 1 (columns)
            track.tracks.at(p).dpmap = MultiVector<float, 2>::concatenate(
                track.tracks.at(p).dpmap,
                dpmap_cur
            );

            // Print dpmap dimensions after concatenation
            SD_LOGD(
                "track.tracks.at(%s).dpmap dimensions: [%ld, %ld]\n",
                p.c_str(),
                track.tracks.at(p).dpmap.get_shape()[0],
                track.tracks.at(p).dpmap.get_shape()[1]
            );

            auto t16 = std::chrono::system_clock::now();
            printf(
                "Total Doppler Map Generation time %.3fms\n",
                std::chrono::duration_cast<
                    std::chrono::duration<float, std::milli>>(
                    t16 - t15
                ).count()
            );

            ////////////////////////////////////////////////////////////
            // Sleep model inference
            ////////////////////////////////////////////////////////////

            auto t17 = std::chrono::system_clock::now();
            bool dummy_input = true;   // True to input random doppler map
            if (track.tracks.at(p).dpmap.get_shape()[1] >= 960 || dummy_input) {
                if (!dummy_input) {
                    // Take last 960 columns of dpmap
                    size_t start_col =track.tracks.at(p).dpmap.get_shape()[1] - 960;
                    MultiVector<float, 2> dpmap_subset(
                        {track.tracks.at(p).dpmap.get_shape()[0], 960}, 0.0
                    );
                    for (size_t i = 0; i < track.tracks.at(p).dpmap.get_shape()[0]; ++i) {
                        for (size_t j = 0; j < 960; ++j) {
                            dpmap_subset(i, j) =
                                track.tracks.at(p).dpmap(i, start_col + j);
                        }
                    }
                    track.tracks.at(p).dpmap = dpmap_subset;
                    // Take last 960 elements of dpmap_time
                    auto start_it =
                        track.tracks.at(p).dpmap_time.end() - 960;

                    std::vector<float> new_dpmap_time(
                        start_it,
                        track.tracks.at(p).dpmap_time.end()
                    );
                    track.tracks.at(p).dpmap_time = new_dpmap_time;

                    // Take the dpmap and transpose it
                    // Assuming dpmap_freq_valid_idx is available and contains the valid indices
                    MultiVector<float, 3> temp_dpmap(
                        {1, 960, dpmap_freq_valid_idx.size()}, 0.0f);

                    for (size_t j = 0; j < 960; ++j) {
                        for (size_t k = 0; k < dpmap_freq_valid_idx.size(); ++k) {
                            temp_dpmap({0, j, k}) = static_cast<float>(
                                track.tracks.at(p).dpmap(dpmap_freq_valid_idx[k], j));
                        }
                    }
                    input_dpmap = temp_dpmap;
                }

                /* Invoke */
                auto t18 = std::chrono::system_clock::now();
                auto totalParse_end = std::chrono::system_clock::now();
                printf("Total Parse Function Time %.3fms\n",
                    std::chrono::duration_cast<
                        std::chrono::duration<float, std::milli>>(
                        totalParse_end - totalParse_start).count());
                printf("Total Sleep Model Inf time %.3fms\n",
                    std::chrono::duration_cast<
                        std::chrono::duration<float, std::milli>>(t18 - t17).count());
                AIFW_RETURN(AIFW_OK);
            }
        }
    }
    track_history.push_back(track);
    AIFW_RETURN(AIFW_INFERENCE_PROCEEDING);
}

AIFW_RESULT MMWProcessHandler::preProcessData(
    std::shared_ptr<aifw::AIDataBuffer> buffer,
    uint16_t countInputSets,
    float **invokeInput,
    AIModelAttribute *modelAttribute) {

    SD_LOGD("==================pre process Started==================\n");

    if (!buffer) {
        SD_LOGD("Invalid argument - input data buffer");
        return AIFW_INVALID_ARG;
    }

    if (!invokeInput) {
        SD_LOGD("Invalid argument - output data buffer");
        return AIFW_INVALID_ARG;
    }

    auto normalized_input_dpmap = normalization(input_dpmap, "SR");

    float *tempInvokeInput = invokeInput[0];
    if (!tempInvokeInput) {
        SD_LOGD("Invalid argument - output data buffer");
        return AIFW_INVALID_ARG;
    }

    /*
     * Pre processing can be done at this point. Pre Process result save in
     * invokeInput
     */
    std::memcpy(
        tempInvokeInput,
        normalized_input_dpmap.begin(),
        modelAttribute->invokeInputCount * sizeof(float)
    );

    return AIFW_OK;
}
AIFW_RESULT MMWProcessHandler::postProcessData(
    std::shared_ptr<aifw::AIDataBuffer> buffer,
    float *resultData,
    AIModelAttribute *modelAttribute) {

    SD_LOGD("==================postProcess Start==================\n");

    if (!buffer) {
        SD_LOGD("Invalid argument - input data buffer");
        return AIFW_INVALID_ARG;
    }

    if (!resultData) {
        SD_LOGD("Invalid argument - output buffer");
        return AIFW_INVALID_ARG;
    }

    float *tempInvokeOutput =
        new float[modelAttribute->invokeOutputCount];

    if (!tempInvokeOutput) {
        SD_LOGD("Memory Allocation failed - data read buffer");
        return AIFW_NO_MEM;
    }

    AIFW_RESULT res = buffer->readData(
        tempInvokeOutput,
        modelAttribute->rawDataCount,
        modelAttribute->rawDataCount +
            modelAttribute->invokeOutputCount - 1,
        0
    );

    if (res != AIFW_OK) {
        SD_LOGD("Reading Data from the buffer failed.");
        delete[] tempInvokeOutput;
        return res;
    }

    std::vector<std::vector<float>> logit(
        60, std::vector<float>(4));

    // Convert output tensor to 60x4 matrix
    for (int row = 0; row < 60; ++row) {
        for (int col = 0; col < 4; ++col) {
            logit[row][col] = tempInvokeOutput[row * 4 + col];
        }
    }

    // Get the current soft prediction
    std::vector<std::vector<float>> pred_prob_cur(
        60, std::vector<float>(4));

    for (int row = 0; row < 60; ++row) {
        float sum_exp = 0.0f;

        for (int col = 0; col < 4; ++col) {
            pred_prob_cur[row][col] = std::exp(logit[row][col]);
            sum_exp += pred_prob_cur[row][col];
        }

        for (int col = 0; col < 4; ++col) {
            pred_prob_cur[row][col] /= sum_exp;
        }
    }

    // Combine with previous soft prediction (add instead of replace)
    for (int row = 0; row < 60; ++row) {
        for (int col = 0; col < 4; ++col) {
            track.tracks.at(trackString).pred_prob[row][col] +=
                pred_prob_cur[row][col];
        }
    }

    int sleep_stage_pred_cur = 0;
    float max_val =
        track.tracks.at(trackString).pred_prob[59][0];

    for (int i = 1; i < 4; ++i) {
        if (track.tracks.at(trackString).pred_prob[59][i] > max_val) {
            max_val =
                track.tracks.at(trackString).pred_prob[59][i];
            sleep_stage_pred_cur = i;
        }
    }

    int sleep_stage_pred_30m = 0;
    max_val =
        track.tracks.at(trackString).pred_prob[0][0];

    for (int i = 1; i < 4; ++i) {
        if (track.tracks.at(trackString).pred_prob[0][i] > max_val) {
            max_val =
                track.tracks.at(trackString).pred_prob[0][i];
            sleep_stage_pred_30m = i;
        }
    }

    // Concatenate the sleep stages
    if (track.tracks.at(trackString).sleep_stage_pred.empty()) {
        track.tracks.at(trackString)
            .sleep_stage_pred.push_back(sleep_stage_pred_cur);
    } else {
        // Add all predictions
        for (int i = 0; i < 60; ++i) {
            int pred = 0;
            float max_val =
                track.tracks.at(trackString).pred_prob[i][0];

            for (int j = 1; j < 4; ++j) {
                if (track.tracks.at(trackString).pred_prob[i][j] > max_val) {
                    max_val =
                        track.tracks.at(trackString).pred_prob[i][j];
                    pred = j;
                }
            }

            track.tracks.at(trackString)
                .sleep_stage_pred.push_back(pred);
        }
    }

    track.tracks.at(trackString)
        .sleep_stage_pred_30m.push_back(sleep_stage_pred_30m);

    // Shift pred_prob
    for (int i = 0; i < 59; ++i) {
        track.tracks.at(trackString).pred_prob[i] =
            track.tracks.at(trackString).pred_prob[i + 1];
    }

    track.tracks.at(trackString).pred_prob[59] =
        std::vector<float>(4, 0.0f);

    track_history.push_back(track);

    resultData[0] =
        static_cast<float>(sleep_stage_pred_cur);

    delete[] tempInvokeOutput;

    return AIFW_OK;
}
