#ifndef TRACKING_INFO_H
#define TRACKING_INFO_H

// CXX standard libraries
#include <vector>
#include <map>
#include <cstdint>

// The tracking information for each user
struct TrackingInfoUser {
    bool static_flag;
    std::vector<int8_t> static_his;
    std::vector<float> dpmap_time;
    std::vector<std::vector<float>> dpmap;   // Initialized as 128 rows
    std::vector<int> sleep_stage_pred;
    std::vector<int> sleep_stage_pred_30m;
    std::vector<std::vector<float>> pred_prob; // 60x4 matrix
    int frame_no_s;

    TrackingInfoUser();
};

// The tracking information for all users in one MMW frame
struct TrackingInfo {
    int id_max;
    std::map<int, TrackingInfoUser> tracks;

    TrackingInfo();
};

#endif // TRACKING_INFO_H