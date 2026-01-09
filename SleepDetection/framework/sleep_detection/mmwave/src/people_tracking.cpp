// Custom libraries
#include "people_tracking.hpp"
#include "dbscan.h"
#include "logger.hpp"

// CXX standard libraries
#include "MultiArray.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <unistd.h>
#include <vector>
// External libraries
// #include <msgpack.hpp>

namespace {
float **select_rows_c(float **src, size_t rows, size_t cols,
                      const std::vector<size_t> &indices)
{
    float **out =
        static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2, indices.size(), cols));

    for (size_t i = 0; i < indices.size(); i++) {
        for (size_t j = 0; j < cols; j++) {
            out[i][j] = src[indices[i]][j];
        }
    }
    return out;
}

float **copy_frame_c(float **src, size_t rows, size_t cols)
{
    float **out =
        static_cast<float **>(allocate_array(ArrayType::FLOAT, 2, rows, cols));

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            out[i][j] = src[i][j];
        }
    }
    return out;
}

std::vector<size_t> sel_PCL_c(float **pcl, size_t pcl_rows,
                              float **anchor, size_t anchor_rows,
                              size_t dis_dim, float max_dis)
{
    std::vector<size_t> selected_indices;

    if (pcl_rows == 0 || anchor_rows == 0) {
        return selected_indices;
    }

    for (size_t i = 0; i < pcl_rows; ++i) {
        bool within_max_dis = false;
        for (size_t j = 0; j < anchor_rows; ++j) {
            float sum = 0.0;
            for (size_t k = 0; k < dis_dim; ++k) {
                float diff = pcl[i][k] - anchor[j][k];
                sum += diff * diff;
            }
            float distance = std::sqrt(sum);
            if (distance <= max_dis) {
                within_max_dis = true;
                break;
            }
        }

        if (within_max_dis) {
            selected_indices.push_back(i);
        }
    }

    return selected_indices;
}
} // namespace

std::tuple<std::vector<MultiVector<float, 2>>, int, Track>
PeopleTracker::init_n_people(
    const std::vector<MultiVector<float, 2>> &PCL,
    const std::vector<float> &distance_range,
    const std::vector<float> &azimuth_range,
    int frames_track,
    int dis_dim,
    const std::map<std::string, MultiVector<float, 2>> &room_cali_info)
{
    const float max_moving_dis = 0.2;
    const float max_dis_people = 0.5;
    const int min_samples = 5;

    std::vector<MultiVector<float, 2>> filtered_PCL = PCL;
    int n_frames = PCL.size();

    // Filter out of range points for each frame
    for (int z = 0; z < n_frames; z++) {
        std::vector<size_t> valid_indices;
        const auto &shape = PCL[z].get_shape();

        for (size_t i = 0; i < shape[0]; i++) {
            float azimuth = PCL[z](i, 0);
            float distance = PCL[z](i, 1);

            if (azimuth >= azimuth_range[0] && azimuth <= azimuth_range[1] &&
                distance >= distance_range[0] && distance <= distance_range[1]) {
                valid_indices.push_back(i);
            }
        }

        if (valid_indices.empty()) {
            filtered_PCL[z] = MultiVector<float, 2>({0, shape[1]}, 0.0);
        } else {
            MultiVector<float, 2> filtered_points(
                {valid_indices.size(), shape[1]}, 0.0);

            for (size_t i = 0; i < valid_indices.size(); i++) {
                for (size_t j = 0; j < shape[1]; j++) {
                    filtered_points(i, j) = PCL[z](valid_indices[i], j);
                }
            }
            filtered_PCL[z] = filtered_points;
        }
    }

    // Filter out ghost points
    std::vector<MultiVector<float, 2>> PCL_filter_ghost = filtered_PCL;

    for (int z = 0; z < n_frames; z++) {
        const auto &shape = PCL_filter_ghost[z].get_shape();

        for (int k = 1; k < frames_track; k++) {

            if (z - k >= 0 && filtered_PCL[z - k].get_shape()[0] > 0) {
                MultiVector<float, 2> current_points(
                    {shape[0], static_cast<size_t>(dis_dim)}, 0.0);
                MultiVector<float, 2> prev_points(
                    {filtered_PCL[z - k].get_shape()[0],
                     static_cast<size_t>(dis_dim)},
                    0.0);

                // Copy relevant dimensions
                for (size_t i = 0; i < shape[0]; i++) {
                    for (int d = 0; d < dis_dim; d++) {
                        current_points(i, static_cast<size_t>(d)) =
                            PCL_filter_ghost[z](i, static_cast<size_t>(d));
                    }
                }

                for (size_t i = 0;
                     i < filtered_PCL[z - k].get_shape()[0]; i++) {
                    for (int d = 0; d < dis_dim; d++) {
                        prev_points(i, static_cast<size_t>(d)) =
                            filtered_PCL[z - k](i, static_cast<size_t>(d));
                    }
                }

                std::vector<size_t> idx =
                    sel_PCL(current_points, prev_points, max_moving_dis * k);

                if (!idx.empty()) {
                    MultiVector<float, 2> new_points(
                        {idx.size(), shape[1]}, 0.0);

                    for (size_t i = 0; i < idx.size(); i++) {
                        for (size_t j = 0; j < shape[1]; j++) {
                            new_points(i, j) =
                                PCL_filter_ghost[z](idx[i], j);
                        }
                    }
                    PCL_filter_ghost[z] = new_points;
                }
            }

            if (z + k < n_frames && filtered_PCL[z + k].get_shape()[0] > 0) {
                MultiVector<float, 2> current_points(
                    {shape[0], static_cast<size_t>(dis_dim)}, 0.0);
                MultiVector<float, 2> next_points(
                    {filtered_PCL[z + k].get_shape()[0],
                     static_cast<size_t>(dis_dim)},
                    0.0);

                // Copy relevant dimensions
                for (size_t i = 0; i < shape[0]; i++) {
                    for (int d = 0; d < dis_dim; d++) {
                        current_points(i, static_cast<size_t>(d)) =
                            PCL_filter_ghost[z](i, static_cast<size_t>(d));
                    }
                }

                for (size_t i = 0;
                     i < filtered_PCL[z + k].get_shape()[0]; i++) {
                    for (int d = 0; d < dis_dim; d++) {
                        next_points(i, static_cast<size_t>(d)) =
                            filtered_PCL[z + k](i, static_cast<size_t>(d));
                    }
                }

                std::vector<size_t> idx =
                    sel_PCL(current_points, next_points, max_moving_dis * k);

                if (!idx.empty()) {
                    MultiVector<float, 2> new_points(
                        {idx.size(), shape[1]}, 0.0);

                    for (size_t i = 0; i < idx.size(); i++) {
                        for (size_t j = 0; j < shape[1]; j++) {
                            new_points(i, j) =
                                PCL_filter_ghost[z](idx[i], j);
                        }
                    }
                    PCL_filter_ghost[z] = new_points;
                }
            }
        }
    }

    // Flatten points
    MultiVector<float, 2> PCL_tmp =
        flatten_extend(std::vector<MultiVector<float, 2>>(
            PCL_filter_ghost.end() - frames_track,
            PCL_filter_ghost.end()));

    // std::cout << "Total flattened points before height filtering: "
    //           << PCL_tmp.get_shape()[0] << std::endl;

    // Filter points based on room cali info
    if (!room_cali_info.empty()) {
        if (room_cali_info.find("height_range") != room_cali_info.end()) {
            const MultiVector<float, 2> &height_range =
                room_cali_info.at("height_range");

            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < PCL_tmp.get_shape()[0]; i++) {
                float height = PCL_tmp(i, 2);
                if (height >= height_range(0, 0) &&
                    height <= height_range(1, 0)) {
                    valid_indices.push_back(i);
                }
            }

            if (!valid_indices.empty()) {
                MultiVector<float, 2> filtered_points(
                    {valid_indices.size(), PCL_tmp.get_shape()[1]}, 0.0);

                for (size_t i = 0; i < valid_indices.size(); i++) {
                    for (size_t j = 0; j < PCL_tmp.get_shape()[1]; j++) {
                        filtered_points(i, j) =
                            PCL_tmp(valid_indices[i], j);
                    }
                }
                PCL_tmp = filtered_points;
            } else {
                PCL_tmp = MultiVector<float, 2>(
                    {0, PCL_tmp.get_shape()[1]}, 0.0);
            }
        }

        // Filter by room calibration map
        if (room_cali_info.find("cali_map") != room_cali_info.end() &&
            room_cali_info.find("cali_azi_idx") != room_cali_info.end() &&
            room_cali_info.find("cali_depth_idx") != room_cali_info.end() &&
            room_cali_info.find("grid_size") != room_cali_info.end()) {

            const MultiVector<float, 2> &cali_map =
                room_cali_info.at("cali_map");
            const MultiVector<float, 2> &cali_azi_idx =
                room_cali_info.at("cali_azi_idx");
            const MultiVector<float, 2> &cali_depth_idx =
                room_cali_info.at("cali_depth_idx");
            float grid_size =
                room_cali_info.at("grid_size")(0, 0);

            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < PCL_tmp.get_shape()[0]; i++) {
                // Calculate row and column indices
                int row_idx = static_cast<int>(
                    (PCL_tmp(i, 0) - cali_azi_idx(0, 0)) / grid_size);
                int col_idx = static_cast<int>(
                    (PCL_tmp(i, 1) - cali_depth_idx(0, 0)) / grid_size);

                // Check if indices are within bounds and point is not in calibration map
                if (row_idx >= 0 &&
                    row_idx < static_cast<int>(cali_map.get_shape()[0]) &&
                    col_idx >= 0 &&
                    col_idx < static_cast<int>(cali_map.get_shape()[1]) &&
                    cali_map(static_cast<size_t>(row_idx),
                            static_cast<size_t>(col_idx)) <= 0) {
                    valid_indices.push_back(i);
                }
            }

            if (!valid_indices.empty()) {
                MultiVector<float, 2> filtered_points(
                    {valid_indices.size(), PCL_tmp.get_shape()[1]}, 0.0);

                for (size_t i = 0; i < valid_indices.size(); i++) {
                    for (size_t j = 0; j < PCL_tmp.get_shape()[1]; j++) {
                        filtered_points(i, j) =
                            PCL_tmp(valid_indices[i], j);
                    }
                }
                PCL_tmp = filtered_points;
            } else {
                PCL_tmp = MultiVector<float, 2>(
                    {0, PCL_tmp.get_shape()[1]}, 0.0);
            }
        }
    }

    Track track;
    track.moving_list.clear();
    track.static_list.clear();
    track.track_id_max = -1;

    int n_people = 0; // Declare at function scope, before the if statement

    if (PCL_tmp.get_shape()[0] > 0) {
        // Run DBSCAN directly on MultiVector
        DBSCAN dbscan(max_dis_people,
                    static_cast<size_t>(min_samples), 2);
        std::vector<int> assignments = dbscan.fit(PCL_tmp);

        // Print debug information
        // std::cout << "\n=== Debug: DBSCAN Results ===" << std::endl;

        std::map<int, int> cluster_sizes;
        for (size_t i = 0; i < assignments.size(); i++) {
            if (assignments[i] != -1) { // Not noise
                cluster_sizes[assignments[i]]++;
            }
        }

        // Count unique clusters
        std::set<int> unique_clusters;
        for (size_t i = 0; i < assignments.size(); i++) {
            if (assignments[i] != -1) {
                unique_clusters.insert(assignments[i]);
            }
        }

        n_people = unique_clusters.size();
        // std::cout << "DBSCAN found " << n_people << " clusters" << std::endl;

        if (n_people > 0) {
            // Initialize tracks for each cluster
            for (int k = 0; k < n_people; k++) {
                std::vector<size_t> cluster_indices;
                for (size_t i = 0; i < assignments.size(); i++) {
                    if (assignments[i] == k) {
                        cluster_indices.push_back(i);
                    }
                }

                // Create new track
                track.track_id_max++;
                std::string track_id =
                    std::to_string(track.track_id_max);

                // Get points for this cluster
                MultiVector<float, 2> cluster_points(
                    {cluster_indices.size(),
                    PCL_tmp.get_shape()[1]}, 0.0);

                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < PCL_tmp.get_shape()[1]; j++) {
                        cluster_points(i, j) =
                            PCL_tmp(cluster_indices[i], j);
                    }
                }

                // Create temporary MultiVector for median location calculation
                // (first 3 columns)
                MultiVector<float, 2> loc_points(
                    {cluster_indices.size(), 3}, 0.0);

                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < 3; j++) {
                        loc_points(i, j) =
                            cluster_points(i, j);
                    }
                }

                // Initialize track info
                TrackInfo track_info;
                track_info.loc = cal_median_loc(loc_points);
                track_info.status = "moving"; // Initially all tracks are moving
                track_info.id = track.track_id_max;
                track_info.PCL_fast = cluster_points;

                // Calculate max velocity
                float max_vel = 0.0;
                for (size_t i = 0;
                    i < cluster_points.get_shape()[0]; i++) {
                    float vel = std::abs(cluster_points(i, 3));
                    max_vel = std::max(max_vel, vel);
                }
                track_info.max_vel_fast = max_vel;

                // Add track
                track.tracks[track_id] = track_info;
                track.moving_list.push_back(track_id);
            }
        }
    }

    // std::cout << "\n=== Debug: init_n_people Output ===" << std::endl;
    // std::cout << "Number of filtered frames: "
    //           << PCL_filter_ghost.size() << std::endl;
    // std::cout << "Number of people detected: "
    //           << n_people << std::endl;
    // std::cout << "Number of moving tracks: "
    //           << track.moving_list.size() << std::endl;
    // std::cout << "Number of static tracks: "
    //           << track.static_list.size() << std::endl;

    return std::make_tuple(PCL_filter_ghost, n_people, track);
}

std::tuple<float **, size_t *, int, Track>
PeopleTracker::init_n_people_c(
    void *PCL_vec,
    size_t PCL_size,
    void *PCL_shape,
    float *distance_range,
    float *azimuth_range,
    int frames_track,
    int dis_dim,
    const std::map<std::string, MultiVector<float, 2>> &room_cali_info)
{
    const float max_moving_dis = 0.2f;
    const float max_dis_people = 0.5f;
    const int min_samples = 5;

    float ***PCL = static_cast<float ***>(PCL_vec);
    size_t **PCL_shape_vec = static_cast<size_t **>(PCL_shape);
    size_t n_frames = PCL_size;

    Track track;
    track.moving_list.clear();
    track.static_list.clear();
    track.track_id_max = -1;

    if (n_frames == 0) {
        size_t *shape_result = new size_t[2]{0, 7};
        float **res =
            static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2, 0, 7));
        return std::make_tuple(res, shape_result, 0, track);
    }

    float ***filtered_PCL = new float **[n_frames];
    size_t **filtered_shape = new size_t *[n_frames];

    for (size_t z = 0; z < n_frames; z++) {
        size_t rows = PCL_shape_vec[z][0];
        size_t cols = PCL_shape_vec[z][1];
        std::vector<size_t> valid_indices;

        for (size_t i = 0; i < rows; i++) {
            float azimuth = PCL[z][i][0];
            float distance = PCL[z][i][1];

            if (azimuth >= azimuth_range[0] &&
                azimuth <= azimuth_range[1] &&
                distance >= distance_range[0] &&
                distance <= distance_range[1]) {
                valid_indices.push_back(i);
            }
        }

        filtered_shape[z] = new size_t[2];
        filtered_shape[z][0] = valid_indices.size();
        filtered_shape[z][1] = cols;
        filtered_PCL[z] = select_rows_c(PCL[z], rows, cols, valid_indices);
    }

    float ***PCL_filter_ghost = new float **[n_frames];
    size_t **ghost_shape = new size_t *[n_frames];

    for (size_t z = 0; z < n_frames; z++) {
        ghost_shape[z] = new size_t[2];
        ghost_shape[z][0] = filtered_shape[z][0];
        ghost_shape[z][1] = filtered_shape[z][1];
        PCL_filter_ghost[z] =
            copy_frame_c(filtered_PCL[z],
                         filtered_shape[z][0],
                         filtered_shape[z][1]);
    }

    for (size_t z = 0; z < n_frames; z++) {
        for (int k = 1; k < frames_track; k++) {
            int prev_idx = static_cast<int>(z) - k;
            if (prev_idx >= 0 && filtered_shape[prev_idx][0] > 0 &&
                ghost_shape[z][0] > 0) {
                std::vector<size_t> idx = sel_PCL_c(
                    PCL_filter_ghost[z],
                    ghost_shape[z][0],
                    filtered_PCL[prev_idx],
                    filtered_shape[prev_idx][0],
                    static_cast<size_t>(dis_dim),
                    max_moving_dis * k);

                if (!idx.empty()) {
                    float **new_points =
                        select_rows_c(PCL_filter_ghost[z],
                                      ghost_shape[z][0],
                                      ghost_shape[z][1],
                                      idx);
                    deallocate_array(ArrayType::FLOAT,
                                     (void *)PCL_filter_ghost[z],
                                     2,
                                     ghost_shape[z][0],
                                     ghost_shape[z][1]);
                    PCL_filter_ghost[z] = new_points;
                    ghost_shape[z][0] = idx.size();
                }
            }

            int next_idx = static_cast<int>(z) + k;
            if (next_idx < static_cast<int>(n_frames) &&
                filtered_shape[next_idx][0] > 0 &&
                ghost_shape[z][0] > 0) {
                std::vector<size_t> idx = sel_PCL_c(
                    PCL_filter_ghost[z],
                    ghost_shape[z][0],
                    filtered_PCL[next_idx],
                    filtered_shape[next_idx][0],
                    static_cast<size_t>(dis_dim),
                    max_moving_dis * k);

                if (!idx.empty()) {
                    float **new_points =
                        select_rows_c(PCL_filter_ghost[z],
                                      ghost_shape[z][0],
                                      ghost_shape[z][1],
                                      idx);
                    deallocate_array(ArrayType::FLOAT,
                                     (void *)PCL_filter_ghost[z],
                                     2,
                                     ghost_shape[z][0],
                                     ghost_shape[z][1]);
                    PCL_filter_ghost[z] = new_points;
                    ghost_shape[z][0] = idx.size();
                }
            }
        }
    }

    size_t frames_to_flatten =
        frames_track <= static_cast<int>(n_frames)
            ? static_cast<size_t>(frames_track)
            : n_frames;
    size_t start_idx = n_frames - frames_to_flatten;

    float ***tail_frames = new float **[frames_to_flatten];
    size_t **tail_shapes = new size_t *[frames_to_flatten];
    for (size_t i = 0; i < frames_to_flatten; i++) {
        size_t idx = start_idx + i;
        tail_frames[i] = PCL_filter_ghost[idx];
        tail_shapes[i] = ghost_shape[idx];
    }

    auto flatten_result =
        flatten_extend_c(tail_frames, frames_to_flatten, tail_shapes);
    float **PCL_tmp = std::get<0>(flatten_result);
    size_t *shape_tmp = std::get<1>(flatten_result);

    delete[] tail_frames;
    delete[] tail_shapes;

    if (!room_cali_info.empty()) {
        if (room_cali_info.find("height_range") != room_cali_info.end()) {
            const MultiVector<float, 2> &height_range =
                room_cali_info.at("height_range");

            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < shape_tmp[0]; i++) {
                float height = PCL_tmp[i][2];
                if (height >= height_range(0, 0) &&
                    height <= height_range(1, 0)) {
                    valid_indices.push_back(i);
                }
            }

            float **filtered_points =
                select_rows_c(PCL_tmp, shape_tmp[0], shape_tmp[1],
                              valid_indices);
            deallocate_array(ArrayType::FLOAT, (void *)PCL_tmp,
                             2, shape_tmp[0], shape_tmp[1]);
            PCL_tmp = filtered_points;
            shape_tmp[0] = valid_indices.size();
        }

        if (room_cali_info.find("cali_map") != room_cali_info.end() &&
            room_cali_info.find("cali_azi_idx") != room_cali_info.end() &&
            room_cali_info.find("cali_depth_idx") != room_cali_info.end() &&
            room_cali_info.find("grid_size") != room_cali_info.end()) {

            const MultiVector<float, 2> &cali_map =
                room_cali_info.at("cali_map");
            const MultiVector<float, 2> &cali_azi_idx =
                room_cali_info.at("cali_azi_idx");
            const MultiVector<float, 2> &cali_depth_idx =
                room_cali_info.at("cali_depth_idx");
            float grid_size = room_cali_info.at("grid_size")(0, 0);

            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < shape_tmp[0]; i++) {
                int row_idx = static_cast<int>(
                    (PCL_tmp[i][0] - cali_azi_idx(0, 0)) / grid_size);
                int col_idx = static_cast<int>(
                    (PCL_tmp[i][1] - cali_depth_idx(0, 0)) / grid_size);

                if (row_idx >= 0 &&
                    row_idx < static_cast<int>(cali_map.get_shape()[0]) &&
                    col_idx >= 0 &&
                    col_idx < static_cast<int>(cali_map.get_shape()[1]) &&
                    cali_map(static_cast<size_t>(row_idx),
                             static_cast<size_t>(col_idx)) <= 0) {
                    valid_indices.push_back(i);
                }
            }

            float **filtered_points =
                select_rows_c(PCL_tmp, shape_tmp[0], shape_tmp[1],
                              valid_indices);
            deallocate_array(ArrayType::FLOAT, (void *)PCL_tmp,
                             2, shape_tmp[0], shape_tmp[1]);
            PCL_tmp = filtered_points;
            shape_tmp[0] = valid_indices.size();
        }
    }

    int n_people = 0;
    if (shape_tmp[0] > 0) {
        DBSCAN dbscan(max_dis_people,
                      static_cast<size_t>(min_samples), 2);
        std::vector<int> assignments = dbscan.fit_c(PCL_tmp, shape_tmp);

        std::set<int> unique_clusters;
        for (size_t i = 0; i < assignments.size(); i++) {
            if (assignments[i] != -1) {
                unique_clusters.insert(assignments[i]);
            }
        }

        n_people = unique_clusters.size();

        if (n_people > 0) {
            for (int k = 0; k < n_people; k++) {
                std::vector<size_t> cluster_indices;
                for (size_t i = 0; i < assignments.size(); i++) {
                    if (assignments[i] == k) {
                        cluster_indices.push_back(i);
                    }
                }

                track.track_id_max++;
                std::string track_id =
                    std::to_string(track.track_id_max);

                MultiVector<float, 2> cluster_points(
                    {cluster_indices.size(),
                     shape_tmp[1]}, 0.0);

                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < shape_tmp[1]; j++) {
                        cluster_points(i, j) =
                            PCL_tmp[cluster_indices[i]][j];
                    }
                }

                MultiVector<float, 2> loc_points(
                    {cluster_indices.size(), 3}, 0.0);

                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < 3; j++) {
                        loc_points(i, j) =
                            cluster_points(i, j);
                    }
                }

                TrackInfo track_info;
                track_info.loc = cal_median_loc(loc_points);
                track_info.status = "moving";
                track_info.id = track.track_id_max;
                track_info.PCL_fast = cluster_points;

                float max_vel = 0.0;
                for (size_t i = 0;
                    i < cluster_points.get_shape()[0]; i++) {
                    float vel = std::abs(cluster_points(i, 3));
                    max_vel = std::max(max_vel, vel);
                }
                track_info.max_vel_fast = max_vel;

                track.tracks[track_id] = track_info;
                track.moving_list.push_back(track_id);
            }
        }
    }

    for (size_t z = 0; z < n_frames; z++) {
        deallocate_array(ArrayType::FLOAT,
                         (void *)filtered_PCL[z],
                         2,
                         filtered_shape[z][0],
                         filtered_shape[z][1]);
        delete[] filtered_shape[z];

        deallocate_array(ArrayType::FLOAT,
                         (void *)PCL_filter_ghost[z],
                         2,
                         ghost_shape[z][0],
                         ghost_shape[z][1]);
        delete[] ghost_shape[z];
    }
    delete[] filtered_PCL;
    delete[] filtered_shape;
    delete[] PCL_filter_ghost;
    delete[] ghost_shape;

    return std::make_tuple(PCL_tmp, shape_tmp, n_people, track);
}

std::vector<size_t> PeopleTracker::sel_PCL(
    const MultiVector<float, 2> &PCL,
    const MultiVector<float, 2> &anchor,
    float max_dis,
    const std::vector<size_t> &label)
{
    std::vector<size_t> selected_indices;

    if (PCL.get_shape()[0] == 0 || anchor.get_shape()[0] == 0) {
        return selected_indices;
    }

    // Calculate pairwise distances
    MultiVector<float, 2> distances(
        {PCL.get_shape()[0], anchor.get_shape()[0]}, 0.0);

    for (size_t i = 0; i < PCL.get_shape()[0]; ++i) {
        for (size_t j = 0; j < anchor.get_shape()[0]; ++j) {
            float sum = 0.0;
            for (size_t k = 0; k < PCL.get_shape()[1]; ++k) {
                float diff = PCL(i, k) - anchor(j, k);
                sum += diff * diff;
            }
            distances(i, j) = std::sqrt(sum);
        }
    }

    // Find points within max dis
    for (size_t i = 0; i < PCL.get_shape()[0]; ++i) {
        bool within_max_dis = false;
        for (size_t j = 0; j < anchor.get_shape()[0]; ++j) {
            if (distances(i, j) <= max_dis) {
                within_max_dis = true;
                break;
            }
        }

        if (within_max_dis) {
            selected_indices.push_back(i);
        }
    }

    return selected_indices;
}

MultiVector<float, 2> PeopleTracker::cal_median_loc(
    const MultiVector<float, 2> &cluster_points) const
{
    if (cluster_points.get_shape()[0] == 0 ||
        cluster_points.get_shape()[1] < 3) {
        throw std::invalid_argument(
            "Cluster points must have at least 3 columns and 1 row");
    }

    MultiVector<float, 2> median_loc({1, 3}, 0.0); // Initialize 1x3 matrix

    for (size_t j = 0; j < 3; ++j) {
        std::vector<float> values;
        values.reserve(cluster_points.get_shape()[0]); // Pre-allocate memory

        for (size_t i = 0; i < cluster_points.get_shape()[0]; ++i) {
            values.push_back(cluster_points(i, j));
        }

        std::sort(values.begin(), values.end());

        // Calculate median based on whether size is even or odd
        if (values.size() % 2 == 0) {
            // Even number of samples: average of two middle values
            size_t mid = values.size() / 2;
            median_loc(0, j) =
                (values[mid - 1] + values[mid]) / 2.0;
        } else {
            // Odd number of samples: middle value
            median_loc(0, j) = values[values.size() / 2];
        }
    }

    return median_loc;
}

MultiVector<float, 2> PeopleTracker::flatten_extend(
    const std::vector<MultiVector<float, 2>> &list_raw)
{
    if (list_raw.empty()) {
        return MultiVector<float, 2>({0, 7}, 0.0);
    }

    // Calculate total number of rows
    size_t total_rows = 0;
    for (const auto &mv : list_raw) {
        total_rows += mv.get_shape()[0];
    }

    // Create result MultiVector
    MultiVector<float, 2> result({total_rows, 7}, 0.0);

    // Copy data
    size_t current_row = 0;
    for (const auto &mv : list_raw) {
        const auto &shape = mv.get_shape();
        for (size_t i = 0; i < shape[0]; ++i) {
            for (size_t j = 0; j < shape[1]; ++j) {
                result(current_row + i, j) = mv(i, j);
            }
        }
        current_row += shape[0];
    }

    return result;
}

std::tuple<float **, size_t *>
PeopleTracker::flatten_extend_c(
    float ***list_raw,
    size_t list_raw_size,
    size_t **shape)
{
    size_t *shape_result = new size_t[2];

    if (list_raw_size == 0) {
        float **res =
            static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2, 0, 7));
        shape_result[0] = 0;
        shape_result[1] = 7;
        return std::make_tuple(res, shape_result);
    }

    // Calculate total number of rows
    size_t total_rows = 0;
    for (size_t i = 0; i < list_raw_size; ++i) {
        total_rows += shape[i][0];
    }

    // Create result
    float **result =
        static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2, total_rows, 7));
    shape_result[0] = total_rows;
    shape_result[1] = 7;

    // Copy data
    size_t current_row = 0;
    for (size_t i = 0; i < list_raw_size; ++i) {
        for (size_t j = 0; j < shape[i][0]; ++j) {
            for (size_t k = 0; k < shape[i][1]; ++k) {
                result[current_row + j][k] =
                    list_raw[i][j][k];
            }
        }
        current_row += shape[i][0];
    }

    return std::make_tuple(result, shape_result);
}

void PeopleTracker::people_counting_6_c(
    void *pcl_fast_vec, size_t pcl_fast_size, void *pcl_fast_vec_shape,
    void *pcl_slow_vec, size_t pcl_slow_size, void *pcl_slow_vec_shape,
    Track &track_current,
    const std::vector<float> &distance_range,
    const std::vector<float> &azimuth_range,
    const std::map<std::string, MultiVector<float, 2>> &room_cali_info,
    int max_n_people)
{
    float ***PCL_fast_vec = static_cast<float ***>(pcl_fast_vec);
    float ***PCL_slow_vec = static_cast<float ***>(pcl_slow_vec);
    size_t **PCL_fast_vec_shape =
        static_cast<size_t **>(pcl_fast_vec_shape);
    size_t **PCL_slow_vec_shape =
        static_cast<size_t **>(pcl_slow_vec_shape);

    bool debug = false;

    // Constants from Python implementation
    const float fast_vel_prctile = 80;
    const float max_dis_people = 0.5;           // Maximum distance for forming a moving person cluster
    const float max_dis_people_static = 0.5;    // Maximum distance for forming a static person cluster
    const int min_samples_fast = 5;              // DBSCAN params for fast-time PCL
    const int min_samples_slow = 1;              // DBSCAN params for slow-time PCL
    const int min_points_enter = 20;              // Minimum points to form a new person
    const float max_moving_dis = 1.5;             // Maximum moving distance per frame
    const float max_dis_static_people = 3.0;      // Maximum distance for static person
    const float median_vel_thre = 0.2;            // Velocity threshold for static/moving
    const int num_low_vel = 5;                     // Frames needed for moving->static transition
    const int num_high_vel = 5;                    // Frames needed for static->moving transition
    const float out_ratio_thre = 0.8;              // Threshold for enter/leave detection
    const int no_PCL_count_max_static = 50;        // Max frames without PCL for static
    const int no_PCL_count_max_moving = 20;        // Max frames without PCL for moving
    const int no_fastPCL_count_max_static = 50;
    const float moving_inplace_vel_thre = 1.0;    // Velocity threshold for static/moving_inplace
    const int num_moving_inplace = 3;              // Frames needed for static->moving_inplace
    const int track_dim = 2;                       // Dimension for tracking

    // Initialize current tracking using the previous tracking
    Track track = track_current; // Makes a copy of previous tracking

    // Reset PCL data for static tracks
    for (const auto &n : track.static_list) {
        track.tracks[n].PCL_fast = MultiVector<float, 2>({0, 7}, 0.0);
        track.tracks[n].max_vel_fast = 0.0;
        track.tracks[n].median_vel_fast = 0.0;
    }

    // Reset PCL data for moving tracks
    for (const auto &n : track.moving_list) {
        track.tracks[n].PCL_slow = MultiVector<float, 2>({0, 7}, 0.0);
        track.tracks[n].PCL_fast = MultiVector<float, 2>({0, 7}, 0.0);
        track.tracks[n].max_vel_fast = 0.0;
        track.tracks[n].median_vel_fast = 0.0;
    }

    // Flatten and extend PCL data
    auto result1 =
        flatten_extend_c(PCL_fast_vec, pcl_fast_size, PCL_fast_vec_shape);
    auto result2 =
        flatten_extend_c(PCL_slow_vec, pcl_slow_size, PCL_slow_vec_shape);

    float **PCL_fast = std::get<0>(result1);
    size_t *shape1 = std::get<1>(result1);

    float **PCL_slow = std::get<0>(result2);
    size_t *shape2 = std::get<1>(result2);

    if (debug) {
        // Print first 20 rows of PCL_slow
        printf("\nPCL_slow before filtering %zu rows (total rows: %zu):\n",
               std::min<size_t>(20, shape2[0]), shape2[0]);
        for (size_t i = 0; i < std::min<size_t>(20, shape2[0]); i++) {
            printf("Row %zu: [", i);
            for (size_t j = 0; j < shape2[1]; j++) {
                printf("%.6f", PCL_slow[i][j]);
                if (j < shape2[1] - 1)
                    printf(", ");
            }
            printf("]\n");
        }

        // Print first 20 rows of PCL_fast
        printf("\nPCL_fast before filtering %zu rows (total rows: %zu):\n",
               std::min<size_t>(20, shape1[0]), shape1[0]);
        for (size_t i = 0; i < std::min<size_t>(20, shape1[0]); i++) {
            printf("Row %zu: [", i);
            for (size_t j = 0; j < shape1[1]; j++) {
                printf("%.6f", PCL_fast[i][j]);
                if (j < shape1[1] - 1)
                    printf(", ");
            }
            printf("]\n");
        }
    }

    // Filter out PCL based on the detection range
    {
        std::vector<size_t> valid_indices;
        for (size_t i = 0; i < shape1[0]; i++) {
            bool cond1 =
                (PCL_fast[i][0] <= azimuth_range[1] &&
                 PCL_fast[i][0] >= azimuth_range[0]);
            bool cond2 =
                (PCL_fast[i][1] <= distance_range[1] &&
                 PCL_fast[i][1] >= distance_range[0]);
            if (cond1 && cond2) {
                valid_indices.push_back(i);
            }
        }

        if (!valid_indices.empty()) {
            float **filtered_points =
                static_cast<float **>(allocate_array(
                    ArrayType::FLOAT, 2,
                    valid_indices.size(), shape1[1]));

            for (size_t i = 0; i < valid_indices.size(); i++) {
                for (size_t j = 0; j < shape1[1]; j++) {
                    filtered_points[i][j] =
                        PCL_fast[valid_indices[i]][j];
                }
            }

            deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                             2, shape1[0], shape1[1]);
            shape1[0] = valid_indices.size();
            PCL_fast = filtered_points;
        } else {
            deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                             2, shape1[0], shape1[1]);
            PCL_fast = static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2, 0, shape1[1]));
            shape1[0] = 0;
        }
    }

    {
        std::vector<size_t> valid_indices;
        for (size_t i = 0; i < shape2[0]; i++) {
            bool cond1 =
                (PCL_slow[i][0] <= azimuth_range[1] &&
                 PCL_slow[i][0] >= azimuth_range[0]);
            bool cond2 =
                (PCL_slow[i][1] <= distance_range[1] &&
                 PCL_slow[i][1] >= distance_range[0]);
            if (cond1 && cond2) {
                valid_indices.push_back(i);
            }
        }

        if (!valid_indices.empty()) {
            float **filtered_points =
                static_cast<float **>(allocate_array(
                    ArrayType::FLOAT, 2,
                    valid_indices.size(), shape2[1]));

            for (size_t i = 0; i < valid_indices.size(); i++) {
                for (size_t j = 0; j < shape2[1]; j++) {
                    filtered_points[i][j] =
                        PCL_slow[valid_indices[i]][j];
                }
            }

            deallocate_array(ArrayType::FLOAT, (void *)PCL_slow,
                             2, shape2[0], shape2[1]);
            shape2[0] = valid_indices.size();
            PCL_slow = filtered_points;
        } else {
            deallocate_array(ArrayType::FLOAT, (void *)PCL_slow,
                             2, shape2[0], shape2[1]);
            PCL_slow = static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2, 0, shape2[1]));
            shape2[0] = 0;
        }
    }

    // Filter out based on height
    if (!room_cali_info.empty() &&
        room_cali_info.find("height_range") != room_cali_info.end()) {

        const MultiVector<float, 2> &height_range =
            room_cali_info.at("height_range");

        // Filter PCL_fast based on height
        {
            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < shape1[0]; i++) {
                if (PCL_fast[i][2] <= height_range(1, 0) &&
                    PCL_fast[i][2] >= height_range(0, 0)) {
                    valid_indices.push_back(i);
                }
            }

            if (!valid_indices.empty()) {
                float **filtered_points =
                    static_cast<float **>(allocate_array(
                        ArrayType::FLOAT, 2,
                        valid_indices.size(), shape1[1]));

                for (size_t i = 0; i < valid_indices.size(); i++) {
                    for (size_t j = 0; j < shape1[1]; j++) {
                        filtered_points[i][j] =
                            PCL_fast[valid_indices[i]][j];
                    }
                }

                deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                                 2, shape1[0], shape1[1]);
                shape1[0] = valid_indices.size();
                PCL_fast = filtered_points;
            } else {
                deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                                 2, shape1[0], shape1[1]);
                PCL_fast = static_cast<float **>(
                    allocate_array(ArrayType::FLOAT, 2, 0, shape1[1]));
                shape1[0] = 0;
            }
        }

            // Filter out PCL in detection range and ghost range
    if (!room_cali_info.empty()) {
        const MultiVector<float, 2> &cali_map = room_cali_info.at("cali_map");
        const MultiVector<float, 2> &cali_azi_idx =
            room_cali_info.at("cali_azi_idx");
        const MultiVector<float, 2> &cali_depth_idx =
            room_cali_info.at("cali_depth_idx");
        float grid_size = room_cali_info.at("grid_size")({0, 0});

        // Filter PCL_slow
        {
            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < shape2[0]; i++) {
                int row_idx = static_cast<int>(
                    (PCL_slow[i][0] - cali_azi_idx({0, 0})) / grid_size);
                int col_idx = static_cast<int>(
                    (PCL_slow[i][1] - cali_depth_idx({0, 0})) / grid_size);

                if (row_idx >= 0 &&
                    row_idx < static_cast<int>(cali_map.get_shape()[0]) &&
                    col_idx >= 0 &&
                    col_idx < static_cast<int>(cali_map.get_shape()[1]) &&
                    cali_map({static_cast<size_t>(row_idx),
                              static_cast<size_t>(col_idx)}) != 1 &&
                    cali_map({static_cast<size_t>(row_idx),
                              static_cast<size_t>(col_idx)}) != 2) {
                    valid_indices.push_back(i);
                }
            }

            if (!valid_indices.empty()) {
                float **filtered_points =
                    static_cast<float **>(allocate_array(
                        ArrayType::FLOAT, 2,
                        valid_indices.size(), shape2[1]));

                for (size_t i = 0; i < valid_indices.size(); i++) {
                    for (size_t j = 0; j < shape2[1]; j++) {
                        filtered_points[i][j] =
                            PCL_slow[valid_indices[i]][j];
                    }
                }

                deallocate_array(ArrayType::FLOAT, (void *)PCL_slow,
                                 2, shape2[0], shape2[1]);
                shape2[0] = valid_indices.size();
                PCL_slow = filtered_points;
            } else {
                deallocate_array(ArrayType::FLOAT, (void *)PCL_slow,
                                 2, shape2[0], shape2[1]);
                PCL_slow = static_cast<float **>(
                    allocate_array(ArrayType::FLOAT, 2, 0, shape2[1]));
                shape2[0] = 0;
            }
        }

        // Filter PCL_fast (only ghost range)
        {
            std::vector<size_t> valid_indices;
            for (size_t i = 0; i < shape1[0]; i++) {
                int row_idx = static_cast<int>(
                    (PCL_fast[i][0] - cali_azi_idx({0, 0})) / grid_size);
                int col_idx = static_cast<int>(
                    (PCL_fast[i][1] - cali_depth_idx({0, 0})) / grid_size);

                if (row_idx >= 0 &&
                    row_idx < static_cast<int>(cali_map.get_shape()[0]) &&
                    col_idx >= 0 &&
                    col_idx < static_cast<int>(cali_map.get_shape()[1]) &&
                    cali_map({static_cast<size_t>(row_idx),
                              static_cast<size_t>(col_idx)}) != 2) {
                    valid_indices.push_back(i);
                }
            }

            if (!valid_indices.empty()) {
                float **filtered_points =
                    static_cast<float **>(allocate_array(
                        ArrayType::FLOAT, 2,
                        valid_indices.size(), shape1[1]));

                for (size_t i = 0; i < valid_indices.size(); i++) {
                    for (size_t j = 0; j < shape1[1]; j++) {
                        filtered_points[i][j] =
                            PCL_fast[valid_indices[i]][j];
                    }
                }

                deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                                 2, shape1[0], shape1[1]);
                shape1[0] = valid_indices.size();
                PCL_fast = filtered_points;
            } else {
                deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                                 2, shape1[0], shape1[1]);
                PCL_fast = static_cast<float **>(
                    allocate_array(ArrayType::FLOAT, 2, 0, shape1[1]));
                shape1[0] = 0;
            }
        }
    }

    // Take the point cloud of previous frame
    MultiVector<float, 2> PCL_slow_prev_static({0, 7}, 0.0);
    MultiVector<float, 2> PCL_fast_prev_static({0, 7}, 0.0);
    MultiVector<float, 2> PCL_slow_prev_moving({0, 7}, 0.0);
    MultiVector<float, 2> PCL_fast_prev_moving({0, 7}, 0.0);

    std::vector<int> PCL_slow_prev_static_label;
    std::vector<int> PCL_fast_prev_static_label;
    std::vector<int> PCL_slow_prev_moving_label;
    std::vector<int> PCL_fast_prev_moving_label;

    // For moving list
    for (const auto &n : track_current.moving_list) {

        // Concatenate PCL_fast
        if (track_current.tracks[n].PCL_fast.get_shape()[0] > 0) {
            size_t current_size =
                PCL_fast_prev_moving.get_shape()[0];
            size_t new_rows =
                track_current.tracks[n].PCL_fast.get_shape()[0];

            MultiVector<float, 2> new_PCL_fast_prev_moving(
                {current_size + new_rows, 7}, 0.0);

            for (size_t i = 0; i < current_size; i++) {
                for (size_t j = 0; j < 7; j++) {
                    new_PCL_fast_prev_moving(i, j) =
                        PCL_fast_prev_moving(i, j);
                }
            }

            for (size_t i = 0; i < new_rows; i++) {
                for (size_t j = 0; j < 7; j++) {
                    new_PCL_fast_prev_moving(current_size + i, j) =
                        track_current.tracks[n].PCL_fast(i, j);
                }
            }

            PCL_fast_prev_moving = new_PCL_fast_prev_moving;

            int label = std::stoi(n);
            PCL_fast_prev_moving_label.insert(
                PCL_fast_prev_moving_label.end(),
                new_rows, label);
        }

        // Concatenate PCL_slow
        if (track_current.tracks[n].PCL_slow.get_shape()[0] > 0) {
            size_t current_size =
                PCL_slow_prev_moving.get_shape()[0];
            size_t new_rows =
                track_current.tracks[n].PCL_slow.get_shape()[0];

            MultiVector<float, 2> new_PCL_slow_prev_moving(
                {current_size + new_rows, 7}, 0.0);

            for (size_t i = 0; i < current_size; i++) {
                for (size_t j = 0; j < 7; j++) {
                    new_PCL_slow_prev_moving(i, j) =
                        PCL_slow_prev_moving(i, j);
                }
            }

            for (size_t i = 0; i < new_rows; i++) {
                for (size_t j = 0; j < 7; j++) {
                    new_PCL_slow_prev_moving(current_size + i, j) =
                        track_current.tracks[n].PCL_slow(i, j);
                }
            }

            PCL_slow_prev_moving = new_PCL_slow_prev_moving;

            int label = std::stoi(n);
            PCL_slow_prev_moving_label.insert(
                PCL_slow_prev_moving_label.end(),
                new_rows, label);
        }
    }

    // DBSCAN clustering on fast-time and slow-time PCL
    std::vector<int> PCL_fast_cluster;
    std::vector<int> PCL_fast_cluster_raw;
    MultiVector<float, 2> PCL_fast_noise({0, 7}, 0.0);
    MultiVector<float, 2> PCL_fast_cluster_loc({0, 3}, 0.0);
    int PCL_fast_cluster_unique_max = -1;

    if (shape1[0] > 0) {
        DBSCAN dbscan(max_dis_people,
                      static_cast<size_t>(min_samples_fast), 3);
        PCL_fast_cluster = dbscan.fit_c(PCL_fast, shape1);

        PCL_fast_cluster_raw = PCL_fast_cluster;

        std::vector<size_t> valid_indices;
        std::vector<size_t> noise_indices;
        for (size_t i = 0; i < PCL_fast_cluster.size(); i++) {
            if (PCL_fast_cluster[i] == -1) {
                noise_indices.push_back(i);
            } else {
                valid_indices.push_back(i);
            }
        }

        PCL_fast_noise =
            MultiVector<float, 2>({noise_indices.size(), shape1[1]}, 0.0);
        for (size_t i = 0; i < noise_indices.size(); i++) {
            for (size_t j = 0; j < shape1[1]; j++) {
                PCL_fast_noise(i, j) =
                    PCL_fast[noise_indices[i]][j];
            }
        }

        if (!valid_indices.empty()) {
            float **filtered_PCL_fast =
                static_cast<float **>(allocate_array(
                    ArrayType::FLOAT, 2,
                    valid_indices.size(), shape1[1]));
            std::vector<int> filtered_cluster;

            for (size_t i = 0; i < valid_indices.size(); i++) {
                for (size_t j = 0; j < shape1[1]; j++) {
                    filtered_PCL_fast[i][j] =
                        PCL_fast[valid_indices[i]][j];
                }
                filtered_cluster.push_back(
                    PCL_fast_cluster[valid_indices[i]]);
            }

            deallocate_array(ArrayType::FLOAT, (void *)PCL_fast,
                             2, shape1[0], shape1[1]);

            PCL_fast = filtered_PCL_fast;
            shape1[0] = valid_indices.size();
            PCL_fast_cluster = filtered_cluster;

            std::set<int> unique_clusters(
                PCL_fast_cluster.begin(),
                PCL_fast_cluster.end());

            PCL_fast_cluster_unique_max =
                *std::max_element(unique_clusters.begin(),
                                unique_clusters.end());

                MultiVector<float, 2> PCL_fast_cluster_loc(
            {unique_clusters.size(), 3}, 0.0);

            for (int l : unique_clusters) {
                std::vector<size_t> cluster_indices;
                for (size_t i = 0; i < PCL_fast_cluster.size(); i++) {
                    if (PCL_fast_cluster[i] == l) {
                        cluster_indices.push_back(i);
                    }
                }

                // Create matrix of cluster points
                MultiVector<float, 2> cluster_points(
                    {cluster_indices.size(), 3}, 0.0);
                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < 3; j++) {
                        cluster_points(i, j) =
                            PCL_fast[cluster_indices[i]][j];
                    }
                }

                // Calculate median location directly with MultiVector
                MultiVector<float, 2> median_loc =
                    cal_median_loc(cluster_points);

                // Store result in PCL_fast_cluster_loc
                for (size_t j = 0; j < 3; j++) {
                    PCL_fast_cluster_loc(
                        {static_cast<size_t>(l), j}) = median_loc(0, j);
                }
            }
        }
    }

    // Similar process for PCL_slow
    std::vector<int> PCL_slow_cluster;
    std::vector<int> PCL_slow_cluster_raw;
    MultiVector<float, 2> PCL_slow_noise({0, shape2[1]}, 0.0);
    MultiVector<float, 2> PCL_slow_cluster_loc({0, 3}, 0.0);
    int PCL_slow_cluster_unique_max = -1;

    if (shape2[0] > 0) {
        DBSCAN dbscan(max_dis_people_static,
                      static_cast<size_t>(min_samples_slow), 3);

        std::vector<int> assignments =
            dbscan.fit_c(PCL_slow, shape2);

        PCL_slow_cluster = assignments;
        PCL_slow_cluster_raw = PCL_slow_cluster;

        // Remove noisy points
        std::vector<size_t> valid_indices;
        std::vector<size_t> noise_indices;
        for (size_t i = 0; i < PCL_slow_cluster.size(); i++) {
            if (PCL_slow_cluster[i] == -1) {
                noise_indices.push_back(i);
            } else {
                valid_indices.push_back(i);
            }
        }

        // Store noise points
        PCL_slow_noise =
            MultiVector<float, 2>({noise_indices.size(), shape2[1]}, 0.0);
        for (size_t i = 0; i < noise_indices.size(); i++) {
            for (size_t j = 0; j < shape2[1]; j++) {
                PCL_slow_noise(i, j) =
                    PCL_slow[noise_indices[i]][j];
            }
        }

        // Update PCL_slow and its cluster labels
        if (!valid_indices.empty()) {
            float **filtered_PCL_slow =
                static_cast<float **>(allocate_array(
                    ArrayType::FLOAT, 2,
                    valid_indices.size(), shape2[1]));
            std::vector<int> filtered_cluster;

            for (size_t i = 0; i < valid_indices.size(); i++) {
                for (size_t j = 0; j < shape2[1]; j++) {
                    filtered_PCL_slow[i][j] =
                        PCL_slow[valid_indices[i]][j];
                }
                filtered_cluster.push_back(
                    PCL_slow_cluster[valid_indices[i]]);
            }

            deallocate_array(ArrayType::FLOAT, (void *)PCL_slow,
                             2, shape2[0], shape2[1]);

            PCL_slow = filtered_PCL_slow;
            shape2[0] = valid_indices.size();
            PCL_slow_cluster = filtered_cluster;

            // Find unique clusters and calculate median locations
            std::set<int> unique_clusters(
                PCL_slow_cluster.begin(), PCL_slow_cluster.end());

            PCL_slow_cluster_unique_max =
                *std::max_element(unique_clusters.begin(),
                                unique_clusters.end());

            PCL_slow_cluster_loc =
                MultiVector<float, 2>({unique_clusters.size(), 3}, 0.0);

            for (int l : unique_clusters) {
                std::vector<size_t> cluster_indices;
                for (size_t i = 0; i < PCL_slow_cluster.size(); i++) {
                    if (PCL_slow_cluster[i] == l) {
                        cluster_indices.push_back(i);
                    }
                }

                MultiVector<float, 2> cluster_points(
                    {cluster_indices.size(), 3}, 0.0);
                for (size_t i = 0; i < cluster_indices.size(); i++) {
                    for (size_t j = 0; j < 3; j++) {
                        cluster_points(i, j) =
                            PCL_slow[cluster_indices[i]][j];
                    }
                }

                MultiVector<float, 2> median_loc =
                    cal_median_loc(cluster_points);

                for (size_t j = 0; j < 3; j++) {
                    PCL_slow_cluster_loc(
                        {static_cast<size_t>(l), j}) = median_loc(0, j);
                }
            }
        }
    }

    float **PCL_fast_sel =
        static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2, 0, 7));
    size_t PCL_fast_sel_shape[2] = {0, 7};

    float **PCL_slow_sel =
        static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2, 0, 7));
    size_t PCL_slow_sel_shape[2] = {0, 7};

    std::vector<int> PCL_fast_sel_label;
    std::vector<int> PCL_slow_sel_label;

    // Find fast-time point cloud for moving people
    if (shape1[0] > 0 && !track_current.moving_list.empty()) {
        std::vector<std::vector<float>> loc_arr;
        std::vector<std::string> people_arr;

        for (const auto &n : track_current.moving_list) {
            std::vector<float> loc(track_dim);
            for (size_t i = 0;
                 i < static_cast<size_t>(track_dim); i++) {
                loc[i] = track_current.tracks[n].loc(0, i);
            }
            loc_arr.push_back(loc);
            people_arr.push_back(n);
        }

        // Create location matrix for distance calculations
        float **loc_matrix =
            static_cast<float **>(allocate_array(
                ArrayType::FLOAT, 2,
                loc_arr.size(),
                static_cast<size_t>(track_dim)));

        size_t *loc_matrix_shape =
            (size_t *)malloc(2 * sizeof(size_t));
        loc_matrix_shape[0] = loc_arr.size();
        loc_matrix_shape[1] =
            static_cast<size_t>(track_dim);

        for (size_t i = 0; i < loc_arr.size(); i++) {
            for (size_t j = 0;
                 j < static_cast<size_t>(track_dim); j++) {
                loc_matrix[i][j] = loc_arr[i][j];
            }
        }

        // Calculate distance matrix between people locations
        // and cluster locations
        float **dis_matrix_fast =
            static_cast<float **>(allocate_array(
                ArrayType::FLOAT, 2,
                loc_matrix_shape[0],
                PCL_fast_cluster_loc.get_shape()[0]));

        size_t *dis_matrix_fast_shape =
            (size_t *)malloc(2 * sizeof(size_t));
        dis_matrix_fast_shape[0] = loc_matrix_shape[0];
        dis_matrix_fast_shape[1] =
            PCL_fast_cluster_loc.get_shape()[0];

        for (size_t i = 0; i < loc_matrix_shape[0]; i++) {
            for (size_t j = 0;
                 j < PCL_fast_cluster_loc.get_shape()[0]; j++) {
                float sum_squared = 0.0;
                for (size_t k = 0;
                     k < static_cast<size_t>(track_dim); k++) {
                    float diff =
                        loc_matrix[i][k] -
                        PCL_fast_cluster_loc(j, k);
                    sum_squared += diff * diff;
                }
                dis_matrix_fast[i][j] =
                    std::sqrt(sum_squared);
            }
        }

        // Find closest cluster for each person
        std::vector<int> PCL_fast_cluster_people;
        std::vector<float> moving_dis;
        std::vector<int> valid_indices;

        for (size_t i = 0; i < dis_matrix_fast_shape[0]; i++) {
            float min_dist =
                std::numeric_limits<float>::max();
            size_t min_idx = 0;

            for (size_t j = 0;
                 j < dis_matrix_fast_shape[1]; j++) {
                if (dis_matrix_fast[i][j] < min_dist) {
                    min_dist = dis_matrix_fast[i][j];
                    min_idx = j;
                }
            }

            if (min_dist <= max_moving_dis) {
                PCL_fast_cluster_people.push_back(
                    static_cast<int>(min_idx));
                moving_dis.push_back(min_dist);
                valid_indices.push_back(i);
            }
        }
        // Filter arrays based on valid indices
        if (!valid_indices.empty()) {
            std::vector<std::string> filtered_people_arr;

            // Allocate filtered location matrix
            float **filtered_loc_matrix = static_cast<float **>(
                allocate_array(
                    ArrayType::FLOAT,
                    2,
                    valid_indices.size(),
                    static_cast<size_t>(track_dim)
                )
            );

            size_t *filtered_loc_matrix_shape =
                (size_t *)(malloc(2 * sizeof(size_t)));
            filtered_loc_matrix_shape[0] = valid_indices.size();
            filtered_loc_matrix_shape[1] = static_cast<size_t>(track_dim);

            for (size_t i = 0; i < valid_indices.size(); i++) {
                filtered_people_arr.push_back(people_arr[valid_indices[i]]);

                // Copy row element by element
                for (size_t j = 0; j < static_cast<size_t>(track_dim); j++) {
                    filtered_loc_matrix[i][j] =
                        loc_matrix[static_cast<size_t>(valid_indices[i])][j];
                }
            }

            people_arr = filtered_people_arr;

            for (int i = 0; i < filtered_loc_matrix_shape[0]; i++) {
                for (int j = 0; j < filtered_loc_matrix_shape[1]; j++) {
                    loc_matrix[i][j] = filtered_loc_matrix[i][j];
                }
            }

            // Find unique clusters and their counts
            std::map<int, int> cluster_counts;
            for (int cluster : PCL_fast_cluster_people) {
                cluster_counts[cluster]++;
            }

            // Handle clusters assigned to single person
            for (size_t i = 0; i < PCL_fast_cluster_people.size(); i++) {
                int cluster_no = PCL_fast_cluster_people[i];

                if (cluster_counts[cluster_no] == 1) {
                    // Get points belonging to this cluster
                    std::vector<size_t> cluster_points_idx;
                    for (size_t j = 0; j < PCL_fast_cluster.size(); j++) {
                        if (PCL_fast_cluster[j] == cluster_no) {
                            cluster_points_idx.push_back(j);
                        }
                    }

                    // Filter points based on distance
                    float **PCL_tmp = static_cast<float **>(
                        allocate_array(
                            ArrayType::FLOAT,
                            2,
                            cluster_points_idx.size(),
                            shape1[1]
                        )
                    );

                    size_t *PCL_tmp_shape =
                        (size_t *)(malloc(2 * sizeof(size_t)));
                    PCL_tmp_shape[0] = cluster_points_idx.size();
                    PCL_tmp_shape[1] = shape1[1];

                    size_t valid_count = 0;

                    for (size_t idx : cluster_points_idx) {
                        // Calculate distance manually
                        float sum_squared = 0.0f;
                        for (size_t k = 0; k < static_cast<size_t>(track_dim); k++) {
                            float diff =
                                PCL_fast[idx][k] - loc_matrix[i][k];
                            sum_squared += diff * diff;
                        }

                        float dist = std::sqrt(sum_squared);

                        if (dist <= 1.0) {
                            for (size_t j = 0; j < shape1[1]; j++) {
                                PCL_tmp[valid_count][j] = PCL_fast[idx][j];
                            }
                            valid_count++;
                        }
                    }

                    // Create new filtered PCL_tmp
                    float **filtered_PCL_tmp = static_cast<float **>(
                        allocate_array(
                            ArrayType::FLOAT,
                            2,
                            valid_count,
                            shape1[1]
                        )
                    );

                    size_t *filtered_PCL_tmp_shape =
                        (size_t *)(malloc(2 * sizeof(size_t)));
                    filtered_PCL_tmp_shape[0] = valid_count;
                    filtered_PCL_tmp_shape[1] = shape1[1];

                    for (size_t i2 = 0; i2 < valid_count; i2++) {
                        for (size_t j = 0; j < shape1[1]; j++) {
                            filtered_PCL_tmp[i2][j] = PCL_tmp[i2][j];
                        }
                    }

                    // Copy back to PCL_tmp
                    for (size_t i2 = 0; i2 < filtered_PCL_tmp_shape[0]; i2++) {
                        for (size_t j = 0; j < filtered_PCL_tmp_shape[1]; j++) {
                            PCL_tmp[i2][j] = filtered_PCL_tmp[i2][j];
                        }
                    }

                    // Cleanup
                    deallocate_array(
                        ArrayType::FLOAT,
                        (void *)filtered_loc_matrix,
                        2,
                        filtered_loc_matrix_shape[0],
                        filtered_loc_matrix_shape[1]
                    );

                    deallocate_array(
                        ArrayType::FLOAT,
                        (void *)PCL_tmp,
                        2,
                        PCL_tmp_shape[0],
                        PCL_tmp_shape[1]
                    );

                    deallocate_array(
                        ArrayType::FLOAT,
                        (void *)filtered_PCL_tmp,
                        2,
                        filtered_PCL_tmp_shape[0],
                        filtered_PCL_tmp_shape[1]
                    );

                    free(filtered_loc_matrix_shape);
                    free(PCL_tmp_shape);
                    free(filtered_PCL_tmp_shape);
                }
            }
            // Handle clusters assigned to multiple people
            for (const auto &count_pair : cluster_counts) {
                if (count_pair.second > 1) {
                    int cluster_no = count_pair.first;

                    std::vector<size_t> cluster_points_idx;
                    for (size_t j = 0; j < PCL_fast_cluster.size(); j++) {
                        if (PCL_fast_cluster[j] == cluster_no) {
                            cluster_points_idx.push_back(j);
                        }
                    }

                    for (size_t idx : cluster_points_idx) {
                        float min_dist = std::numeric_limits<float>::max();
                        size_t closest_person_idx = 0;
                        bool found_match = false;

                        for (size_t person_idx = 0;
                            person_idx < PCL_fast_cluster_people.size();
                            person_idx++) {

                            if (PCL_fast_cluster_people[person_idx] == cluster_no) {
                                // Calculate distance manually
                                float sum_squared = 0.0f;
                                for (size_t k = 0;
                                    k < static_cast<size_t>(track_dim);
                                    k++) {
                                    float diff =
                                        PCL_fast[idx][k] -
                                        loc_matrix[person_idx][k];
                                    sum_squared += diff * diff;
                                }

                                float dist = std::sqrt(sum_squared);

                                if (dist < min_dist) {
                                    min_dist = dist;
                                    closest_person_idx = person_idx;
                                    found_match = true;
                                }
                            }
                        }

                        if (found_match && min_dist <= 1.0) {
                            size_t current_size = PCL_fast_sel_shape[0];

                            float **new_PCL_fast_sel =
                                static_cast<float **>(
                                    allocate_array(
                                        ArrayType::FLOAT,
                                        2,
                                        current_size + 1,
                                        7
                                    )
                                );

                            size_t *new_PCL_fast_sel_shape =
                                (size_t *)(malloc(2 * sizeof(size_t)));
                            new_PCL_fast_sel_shape[0] = current_size + 1;
                            new_PCL_fast_sel_shape[1] = 7;

                            // Copy existing data
                            for (size_t i = 0; i < current_size; i++) {
                                for (size_t j = 0; j < 7; j++) {
                                    new_PCL_fast_sel[i][j] =
                                        PCL_fast_sel[i][j];
                                }
                            }

                            // Add new point
                            for (size_t j = 0; j < 7; j++) {
                                new_PCL_fast_sel[current_size][j] =
                                    PCL_fast[idx][j];
                            }

                            // Replace PCL_fast_sel
                            deallocate_array(
                                ArrayType::FLOAT,
                                (void *)PCL_fast_sel,
                                2,
                                PCL_fast_sel_shape[0],
                                PCL_fast_sel_shape[1]
                            );

                            PCL_fast_sel = static_cast<float **>(
                                allocate_array(
                                    ArrayType::FLOAT,
                                    2,
                                    new_PCL_fast_sel_shape[0],
                                    new_PCL_fast_sel_shape[1]
                                )
                            );

                            PCL_fast_sel_shape[0] =
                                new_PCL_fast_sel_shape[0];
                            PCL_fast_sel_shape[1] =
                                new_PCL_fast_sel_shape[1];

                            for (size_t i = 0;
                                i < new_PCL_fast_sel_shape[0];
                                i++) {
                                for (size_t j = 0;
                                    j < new_PCL_fast_sel_shape[1];
                                    j++) {
                                    PCL_fast_sel[i][j] =
                                        new_PCL_fast_sel[i][j];
                                }
                            }

                            PCL_fast_sel_label.push_back(
                                std::stoi(
                                    people_arr[closest_person_idx]
                                )
                            );

                            deallocate_array(
                                ArrayType::FLOAT,
                                (void *)new_PCL_fast_sel,
                                2,
                                new_PCL_fast_sel_shape[0],
                                new_PCL_fast_sel_shape[1]
                            );

                            free(new_PCL_fast_sel_shape);
                        }
                    }
                }
            }
        }
        deallocate_array(
            ArrayType::FLOAT,
            (void *)loc_matrix,
            2,
            loc_matrix_shape[0],
            loc_matrix_shape[1]
        );
        deallocate_array(
            ArrayType::FLOAT,
            (void *)dis_matrix_fast,
            2,
            dis_matrix_fast_shape[0],
            dis_matrix_fast_shape[1]
        );
        free(loc_matrix_shape);
        free(dis_matrix_fast_shape);
    }

    // Find fast-time point cloud for static people
    if (shape1[0] > 0 && !track_current.static_list.empty()) {

        // Get the locations of existing static people
        std::vector<std::vector<float>> loc_arr;
        std::vector<std::string> people_arr;

        // First, add current locations
        for (const auto &n : track_current.static_list) {
            std::vector<float> loc(track_dim);
            for (size_t i = 0; i < static_cast<size_t>(track_dim); i++) {
                loc[i] = track_current.tracks[n].loc({0, i});
            }
            loc_arr.push_back(loc);
            people_arr.push_back(n);
        }

        // Then, add first locations if they exist
        for (const auto &n : track_current.static_list) {

            // Calculate norm manually
            float norm_squared = 0.0;
            for (size_t i = 0; i < static_cast<size_t>(track_dim); i++) {
                float val = track_current.tracks[n].first_loc({0, i});
                norm_squared += val * val;
            }

            if (std::sqrt(norm_squared) > 0) {
                std::vector<float> first_loc(track_dim);
                for (size_t i = 0; i < static_cast<size_t>(track_dim); i++) {
                    first_loc[i] = track_current.tracks[n].first_loc({0, i});
                }
                loc_arr.push_back(first_loc);
                people_arr.push_back(n);
            }
        }

        // Create location matrix for distance calculations
        float **loc_matrix = static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2,
                        loc_arr.size(),
                        static_cast<size_t>(track_dim)));

        size_t *loc_matrix_shape = (size_t *)(malloc(2 * sizeof(size_t)));
        loc_matrix_shape[0] = loc_arr.size();
        loc_matrix_shape[1] = static_cast<size_t>(track_dim);

        for (size_t i = 0; i < loc_arr.size(); i++) {
            for (size_t j = 0; j < static_cast<size_t>(track_dim); j++) {
                loc_matrix[i][j] = loc_arr[i][j];
            }
        }

        // Calculate distance matrix between people locations and cluster locations
        float **dis_matrix_fast = static_cast<float **>(
            allocate_array(ArrayType::FLOAT, 2,
                        loc_matrix_shape[0],
                        PCL_fast_cluster_loc.get_shape()[0]));

        size_t *dis_matrix_fast_shape = (size_t *)(malloc(2 * sizeof(size_t)));
        dis_matrix_fast_shape[0] = loc_matrix_shape[0];
        dis_matrix_fast_shape[1] = PCL_fast_cluster_loc.get_shape()[0];

        for (size_t i = 0; i < loc_matrix_shape[0]; i++) {
            for (size_t j = 0; j < PCL_fast_cluster_loc.get_shape()[0]; j++) {

                // Calculate Euclidean distance manually
                float sum_squared = 0.0;
                for (size_t k = 0; k < static_cast<size_t>(track_dim); k++) {
                    float diff = loc_matrix[i][k] -
                                PCL_fast_cluster_loc({j, k});
                    sum_squared += diff * diff;
                }
                dis_matrix_fast[i][j] = std::sqrt(sum_squared);
            }
        }

        // Find closest cluster for each person
        std::vector<int> PCL_fast_cluster_people;
        std::vector<float> moving_dis;
        std::vector<int> valid_indices;

        for (size_t i = 0; i < dis_matrix_fast_shape[0]; i++) {

            // Find minimum distance manually
            float min_dist = std::numeric_limits<float>::max();
            size_t min_idx = 0;

            for (size_t j = 0; j < dis_matrix_fast_shape[1]; j++) {
                if (dis_matrix_fast[i][j] < min_dist) {
                    min_dist = dis_matrix_fast[i][j];
                    min_idx = j;
                }
            }

            if (min_dist <= max_moving_dis) {
                PCL_fast_cluster_people.push_back(static_cast<int>(min_idx));
                moving_dis.push_back(min_dist);
                valid_indices.push_back(static_cast<int>(i));
            }
        }

        // Filter arrays based on valid indices
        if (!valid_indices.empty()) {

            std::vector<std::string> filtered_people_arr;

            float **filtered_loc_matrix = static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2,
                            valid_indices.size(),
                            static_cast<size_t>(track_dim)));

            size_t *filtered_loc_matrix_shape =
                (size_t *)(malloc(2 * sizeof(size_t)));
            filtered_loc_matrix_shape[0] = valid_indices.size();
            filtered_loc_matrix_shape[1] = static_cast<size_t>(track_dim);

            for (size_t i = 0; i < valid_indices.size(); i++) {
                filtered_people_arr.push_back(people_arr[valid_indices[i]]);
                for (size_t j = 0; j < static_cast<size_t>(track_dim); j++) {
                    filtered_loc_matrix[i][j] =
                        loc_matrix[static_cast<size_t>(valid_indices[i])][j];
                }
            }

            people_arr = filtered_people_arr;

            deallocate_array(ArrayType::FLOAT, (void *)loc_matrix, 2,
                            loc_matrix_shape[0], loc_matrix_shape[1]);

            loc_matrix = static_cast<float **>(
                allocate_array(ArrayType::FLOAT, 2,
                            filtered_loc_matrix_shape[0],
                            filtered_loc_matrix_shape[1]));

            loc_matrix_shape[0] = filtered_loc_matrix_shape[0];
            loc_matrix_shape[1] = filtered_loc_matrix_shape[1];

            for (int i = 0; i < filtered_loc_matrix_shape[0]; i++) {
                for (int j = 0; j < filtered_loc_matrix_shape[1]; j++) {
                    loc_matrix[i][j] = filtered_loc_matrix[i][j];
                }
            }
            // Find unique clusters and their counts
            std::map<int, int> cluster_counts;
            for (int cluster : PCL_fast_cluster_people) {
                cluster_counts[cluster]++;
            }

            // Handle clusters assigned to single person
            for (size_t i = 0; i < PCL_fast_cluster_people.size(); i++) {
                int cluster_no = PCL_fast_cluster_people[i];
                if (cluster_counts[cluster_no] == 1) {

                    // Get points belonging to this cluster
                    std::vector<size_t> cluster_points_idx;
                    for (size_t j = 0; j < PCL_fast_cluster.size(); j++) {
                        if (PCL_fast_cluster[j] == cluster_no) {
                            cluster_points_idx.push_back(j);
                        }
                    }

                    // Filter points based on distance
                    // MultiVector<float, 2> PCL_tmp({cluster_points_idx.size(),
                    // shape1[1]}, 0.0);
                    float **PCL_tmp = static_cast<float **>(allocate_array(
                        ArrayType::FLOAT, 2, cluster_points_idx.size(), shape1[1]));
                    size_t *PCL_tmp_shape = (size_t *)(malloc(2 * sizeof(size_t)));
                    PCL_tmp_shape[0] = cluster_points_idx.size();
                    PCL_tmp_shape[1] = shape1[1];

                    size_t valid_count = 0;
                    for (size_t idx : cluster_points_idx) {

                        // Calculate distance manually
                        float sum_squared = 0.0;
                        for (size_t k = 0; k < static_cast<size_t>(track_dim); k++) {
                            float diff = PCL_fast[idx][k] - loc_matrix[i][k];
                            sum_squared += diff * diff;
                        }
                        float dist = std::sqrt(sum_squared);

                        if (dist <= 1.0) {
                            for (size_t j = 0; j < shape1[1]; j++) {
                                PCL_tmp[valid_count][j] = PCL_fast[idx][j];
                            }
                            valid_count++;
                        }
                    }

                    deallocate_array(ArrayType::FLOAT, (void *)PCL_tmp, 2,
                                    PCL_tmp_shape[0], PCL_tmp_shape[1]);
                    free(PCL_tmp_shape);

                    // Rest of the implementation remains the same as it's already using
                    // MultiVector...
                }
            }

            // Handle clusters assigned to multiple people
            for (const auto &count_pair : cluster_counts) {
                if (count_pair.second > 1) {
                    int cluster_no = count_pair.first;

                    std::vector<size_t> cluster_points_idx;
                    for (size_t j = 0; j < PCL_fast_cluster.size(); j++) {
                        if (PCL_fast_cluster[j] == cluster_no) {
                            cluster_points_idx.push_back(j);
                        }
                    }

                    for (size_t idx : cluster_points_idx) {
                        float min_dist = std::numeric_limits<float>::max();
                        size_t closest_person_idx = 0;
                        bool found_match = false;

                        for (size_t person_idx = 0;
                            person_idx < PCL_fast_cluster_people.size();
                            person_idx++) {

                            if (PCL_fast_cluster_people[person_idx] == cluster_no) {

                                // Calculate distance manually
                                float sum_squared = 0.0;
                                for (size_t k = 0;
                                    k < static_cast<size_t>(track_dim);
                                    k++) {
                                    float diff =
                                        PCL_fast[idx][k] -
                                        loc_matrix[person_idx][k];
                                    sum_squared += diff * diff;
                                }
                                float dist = std::sqrt(sum_squared);

                                if (dist < min_dist) {
                                    min_dist = dist;
                                    closest_person_idx = person_idx;
                                    found_match = true;
                                }
                            }
                        }

                        // Rest of the implementation remains the same as it's already using
                        // MultiVector...
                    }
                }
            }
            deallocate_array(ArrayType::BOOLEAN)
        }
        ......
