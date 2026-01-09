#pragma once

// CXX standard libraries
#include <vector>
#include <string>
#include <map>

// Custom libraries
#include "config.hpp"
#include "MultiVector.h"

struct TrackInfo {
    MultiVector<float, 2> loc;
    MultiVector<float, 2> first_loc;
    int id;
    std::string status;
    int static_count;
    int moving_count;
    int frame_no_s;
    MultiVector<float, 2> PCL_fast;
    MultiVector<float, 2> PCL_slow;
    float max_vel_fast;
    float median_vel_fast;
    float sel_range_dpmap;
    std::vector<bool> static_his;

    // Add these new members
    int no_PCL_count;
    int low_vel_count;
    int high_vel_count;
    int move_inplace_count;
    bool move_inplace;
    int no_fastPCL_count;

    std::vector<float> dpmap_time;
    MultiVector<float, 2> dpmap;
    std::vector<int> sleep_stage_pred;
    std::vector<int> sleep_stage_pred_30m;
    std::vector<std::vector<float>> pred_prob;

    TrackInfo() :
        loc({1, 3}, 0.0),
        first_loc({1, 3}, 0.0),
        id(0),
        status("unknown"),
        static_count(0),
        moving_count(0),
        frame_no_s(0),
        sel_range_dpmap(-1.0),
        PCL_fast({0, 7}, 0.0),
        PCL_slow({0, 7}, 0.0),
        max_vel_fast(0.0),
        median_vel_fast(0.0),
        static_his(150, false),
        no_PCL_count(0),
        low_vel_count(0),
        high_vel_count(0),
        move_inplace_count(0),
        move_inplace(false),
        no_fastPCL_count(0),
        dpmap_time(),
        dpmap({128, 0}, 0.0),
        sleep_stage_pred(),
        sleep_stage_pred_30m()
    {
        pred_prob.resize(60, std::vector<float>(4, 0.0f));
    }

    void copySleepData(const TrackInfo& prev) {
        frame_no_s = prev.frame_no_s;
        sel_range_dpmap = prev.sel_range_dpmap;
        dpmap_time = prev.dpmap_time;
        dpmap = prev.dpmap;
        pred_prob = prev.pred_prob;
        sleep_stage_pred = prev.sleep_stage_pred;
        sleep_stage_pred_30m = prev.sleep_stage_pred_30m;
    }
};

struct Track {
    std::map<std::string, TrackInfo> tracks;
    std::vector<std::string> moving_list;
    std::vector<std::string> static_list;
    int track_id_max;

    Track() : track_id_max(0) {}
};

class PeopleTracker {
public:
    PeopleTracker(const Config& config) : cfg(config), track_id_max(0) {}

    std::map<std::string, MultiVector<float, 2>> load_room_call(const std::string& filename);

    // Initialize number of people
    std::tuple<std::vector<MultiVector<float, 2>>, int, Track> init_n_people(
        const std::vector<MultiVector<float, 2>>& PCL,
        const std::vector<float>& distance_range,
        const std::vector<float>& azimuth_range,
        int frames_track,
        int dis_dim,
        const std::map<std::string, MultiVector<float, 2>>& room_call_info =
            std::map<std::string, MultiVector<float, 2>>());

    std::tuple<float**, size_t*, int, Track> init_n_people_c(
        void* PCL_vec,
        size_t PCL_size,
        void* PCL_shape,
        float* distance_range,
        float* azimuth_range,
        int frames_track,
        int dis_dim,
        const std::map<std::string, MultiVector<float, 2>>& room_call_info =
            std::map<std::string, MultiVector<float, 2>>());

    // Main people counting function
    void people_counting_6(
        const std::vector<MultiVector<float, 2>>& PCL_fast_vec,
        const std::vector<MultiVector<float, 2>>& PCL_slow_vec,
        Track& track_current,
        const std::vector<float>& distance_range,
        const std::vector<float>& azimuth_range,
        const std::map<std::string, MultiVector<float, 2>>& room_call_info =
            std::map<std::string, MultiVector<float, 2>>(),
        int max_n_people = 3);

    // Main people counting function (C interface)
    void people_counting_6_c(
        void* pcl_fast_vec,
        size_t* pcl_fast_size,
        void* pcl_fast_vec_shape,
        void* pcl_slow_vec,
        size_t* pcl_slow_size,
        void* pcl_slow_vec_shape,
        Track& track_current,
        const std::vector<float>& distance_range,
        const std::vector<float>& azimuth_range,
        const std::map<std::string, MultiVector<float, 2>>& room_call_info =
            std::map<std::string, MultiVector<float, 2>>(),
        int max_n_people = 3);

private:
    Config cfg;
    std::map<std::string, TrackInfo> track_data;
    std::vector<std::string> track_list_moving;
    std::vector<std::string> track_list_static;
    int track_id_max;

    // Calculate median location from cluster points
    MultiVector<float, 2> cal_median_loc(
        const MultiVector<float, 2>& cluster_points) const;

    MultiVector<float, 2> cal_median_loc_c(
        void* cluster_points,
        size_t* shape) const;

    // Helper functions
    std::vector<size_t> sel_PCL(
        const MultiVector<float, 2>& PCL,
        const MultiVector<float, 2>& anchor,
        float max_dis,
        const std::vector<size_t>& label = std::vector<size_t>());

    MultiVector<float, 2> flatten_extend(
        const std::vector<MultiVector<float, 2>>& list_raw);

    std::tuple<float**, size_t*> flatten_extend_c(
        float*** list_raw,
        size_t list_raw_size,
        size_t** shape);
};
