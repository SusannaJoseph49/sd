#pragma once

// CXX standard libraries
#include <vector>
#include <stdexcept>
#include <complex>
#include <numeric>
#include "common.h"

// Primary template
template<typename T, size_t N>
class MultiVector {
public:
    // Changed everything to public
    std::vector<T> data;            // Changed to public
    std::vector<size_t> shape;      // Changed to public

    size_t flatten_index(const std::vector<size_t>& indices) const; // Moved to public

    // Add default constructor
    MultiVector() : shape(N, 0), data(0) {}

    // Constructor with shape and initial value
    MultiVector(const std::vector<size_t>& dimensions, T initial_value = T());

    // Access element using initializer list
    T& operator()(std::initializer_list<size_t> indices);
    const T& operator()(std::initializer_list<size_t> indices) const;

    // Get shape of the MultiVector
    const std::vector<size_t>& get_shape() const;

    // Methods to access the raw data
    T* begin();
    const T* begin() const;
    T* end();
    const T* end() const;

    // Add concatenate method declaration
    static MultiVector<T, N> concatenate(const MultiVector<T, N>& a, const MultiVector<T, N>& b);

    // Add abs() method for complex numbers
    MultiVector<float, N> abs() const;

    void print(std::vector<float>& v) {
        SD_LOGD("Shape: ");
        for (size_t dim : shape) {
            SD_LOGD("%zu ", dim);
        }
        SD_LOGD("\n");
        SD_LOGD("Data: ");
        for (const float value : v) {
            SD_LOGD("%f ", value);
        }
        SD_LOGD("\n");
    }

    void print(std::vector<std::complex<float>>& v) {
        SD_LOGD("Shape: ");
        for (size_t dim : shape) {
            SD_LOGD("%zu ", dim);
        }
        SD_LOGD("\n");
        SD_LOGD("Data: ");
        for (const std::complex<float>& value : v) {
            SD_LOGD("(%f, %f) ", value.real(), value.imag());
        }
        SD_LOGD("\n");
    }
};

// Specialization for bool
template<size_t N>
class MultiVector<bool, N> {
public:
    std::vector<bool> data;
    std::vector<size_t> shape;

    size_t flatten_index(const std::vector<size_t>& indices) const {
        if (indices.size() != N) {
            throw std::invalid_argument("Invalid number of indices");
        }

        size_t idx = 0;
        size_t stride = 1;

        for (int i = N - 1; i >= 0; --i) {
            if (indices[i] >= shape[i]) {
                throw std::out_of_range("Index out of bounds");
            }
            idx += indices[i] * stride;
            stride *= shape[i];
        }

        return idx;
    }

    MultiVector(const std::vector<size_t>& dimensions, bool initial_value = false) {
        if (dimensions.size() != N) {
            throw std::invalid_argument("Dimensions must match template parameter N");
        }

        shape = dimensions;
        size_t total_size = 1;
        for (size_t dim : dimensions) {
            total_size *= dim;
        }
        data.resize(total_size, initial_value);
    }

    std::vector<bool>::reference operator()(std::initializer_list<size_t> indices) {
        return data[flatten_index(std::vector<size_t>(indices))];
    }

    bool operator()(std::initializer_list<size_t> indices) const {
        return data[flatten_index(std::vector<size_t>(indices))];
    }

    const std::vector<size_t>& get_shape() const {
        return shape;
    }

    // Note: begin() and end() are not provided for bool specialization
    // as std::vector<bool> doesn't provide direct memory access

    static MultiVector<bool, N> concatenate(const MultiVector<bool, N>& a, const MultiVector<bool, N>& b) {
        const auto& shape_a = a.get_shape();
        const auto& shape_b = b.get_shape();

        if (shape_a[0] != shape_b[0]) {
            throw std::invalid_argument("First dimensions must match for concatenation");
        }

        std::vector<size_t> new_shape = shape_a;
        new_shape[1] = shape_a[1] + shape_b[1];
        MultiVector<bool, N> result(new_shape, false);

        for (size_t i = 0; i < shape_a[0]; ++i) {
            for (size_t j = 0; j < shape_a[1]; ++j) {
                result({i, j}) = a({i, j});
            }
        }

        for (size_t i = 0; i < shape_b[0]; ++i) {
            for (size_t j = 0; j < shape_b[1]; ++j) {
                result({i, shape_a[1] + j}) = b({i, j});
            }
        }

        return result;
    }
};