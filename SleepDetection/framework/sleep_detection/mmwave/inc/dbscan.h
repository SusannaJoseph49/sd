#pragma once

#include "MultiVector.h"
#include <vector>
#include <cmath>
#include <queue>

class DBSCAN {
public:
    DBSCAN(float epsilon, size_t min_points, size_t spatial_dimensions = 3)
        : eps_(epsilon), min_pts_(min_points), spatial_dims_(spatial_dimensions) {}

    // Main clustering function
    std::vector<int> fit(const MultiVector<float, 2>& points) {
        size_t n_points = points.get_shape()[0];
        std::vector<int> labels(n_points, -1); // -1 represents unvisited points
        int current_cluster = -1; // Start at -1 so first cluster will be 0

        // Iterate through each point
        for (size_t i = 0; i < n_points; i++) {
            // Skip if point is already processed
            if (labels[i] != -1) continue;

            // Find neighbors
            std::vector<size_t> neighbors = region_query(points, i);

            // If point is not a core point, mark as noise for now
            if (neighbors.size() < min_pts_) {
                labels[i] = -1;
                continue;
            }

            // Start a new cluster
            current_cluster++; // Increment first, so first cluster is 0
            labels[i] = current_cluster;

            // Process neighbors
            std::queue<size_t> seeds;
            for (size_t neighbor : neighbors) {
                if (labels[neighbor] == -1) { // Unvisited or noise
                    seeds.push(neighbor);
                    labels[neighbor] = current_cluster;
                }
            }

            // Expand cluster
            while (!seeds.empty()) {
                size_t current_point = seeds.front();
                seeds.pop();

                std::vector<size_t> current_neighbors =
                    region_query(points, current_point);

                // If this is a core point
                if (current_neighbors.size() >= min_pts_) {
                    for (size_t neighbor : current_neighbors) {
                        if (labels[neighbor] == -1) { // Unvisited or noise
                            seeds.push(neighbor);
                            labels[neighbor] = current_cluster;
                        }
                    }
                }
            }
        }

        return labels;
    }

    std::vector<int> fit_c(void* Points, void* Shape) {
        float** points = static_cast<float**>(Points);
        size_t* shape = static_cast<size_t*>(Shape);
        size_t n_points = shape[0];
        std::vector<int> labels(n_points, -1); // -1 represents unvisited points
        int current_cluster = -1; // Start at -1 so first cluster will be 0

        // Iterate through each point
        for (size_t i = 0; i < n_points; i++) {
            // Skip if point is already processed
            if (labels[i] != -1) continue;

            // Find neighbors
            std::vector<size_t> neighbors = region_query_c(points, i, shape);

            // If point is not a core point, mark as noise for now
            if (neighbors.size() < min_pts_) {
                labels[i] = -1;
                continue;
            }

            // Start a new cluster
            current_cluster++; // Increment first, so first cluster is 0
            labels[i] = current_cluster;

            // Process neighbors
            std::queue<size_t> seeds;
            for (size_t neighbor : neighbors) {
                if (labels[neighbor] == -1) { // Unvisited or noise
                    seeds.push(neighbor);
                    labels[neighbor] = current_cluster;
                }
            }

            // Expand cluster
            while (!seeds.empty()) {
                size_t current_point = seeds.front();
                seeds.pop();

                std::vector<size_t> current_neighbors =
                    region_query_c(points, current_point, shape);

                // If this is a core point
                if (current_neighbors.size() >= min_pts_) {
                    for (size_t neighbor : current_neighbors) {
                        if (labels[neighbor] == -1) { // Unvisited or noise
                            seeds.push(neighbor);
                            labels[neighbor] = current_cluster;
                        }
                    }
                }
            }
        }

        return labels;
    }

private:
    float eps_;
    size_t min_pts_;
    size_t spatial_dims_;

    std::vector<size_t> region_query(
        const MultiVector<float, 2>& points,
        size_t point_idx
    ) {
        std::vector<size_t> neighbors;
        size_t n_points = points.get_shape()[0];

        if (spatial_dims_ > points.get_shape()[1]) {
            throw std::invalid_argument("Spatial dimensions exceed data dimensions");
        }

        for (size_t i = 0; i < n_points; i++) {
            float distance = 0.0;
            for (size_t j = 0; j < spatial_dims_; j++) {
                float diff = points({point_idx, j}) - points({i, j});
                distance += diff * diff;
            }
            distance = std::sqrt(distance);

            if (distance <= eps_) {
                neighbors.push_back(i);
            }
        }

        return neighbors;
    }

    std::vector<size_t> region_query_c(
        void* Points,
        size_t point_idx,
        void* Shape
    ) {
        float** points = static_cast<float**>(Points);
        size_t* shape = static_cast<size_t*>(Shape);
        std::vector<size_t> neighbors;
        size_t n_points = shape[0];

        printf("%d %d\n", shape[0], shape[1]);

        if (spatial_dims_ > shape[1]) {
            throw std::invalid_argument("Spatial dimensions exceed data dimensions");
        }

        for (size_t i = 0; i < n_points; i++) {
            float distance = 0.0;
            for (size_t j = 0; j < spatial_dims_; j++) {
                float d1 = points[i][j];
                float d2 = points[point_idx][j];
                float diff = points[point_idx][j] - points[i][j];
                distance += diff * diff;
            }
            distance = std::sqrt(distance);

            if (distance <= eps_) {
                neighbors.push_back(i);
            }
        }

        return neighbors;
    }
};