// Custom libraries
#include "MultiVector.h"

// CXX standard libraries
#include <complex>

template<typename T, size_t N>
size_t MultiVector<T, N>::flatten_index(const std::vector<size_t>& indices) const
{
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

template<typename T, size_t N>
MultiVector<T, N>::MultiVector(const std::vector<size_t>& dimensions,
                               T initial_value)
{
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

template<typename T, size_t N>
T& MultiVector<T, N>::operator()(std::initializer_list<size_t> indices)
{
    return data[flatten_index(std::vector<size_t>(indices))];
}

template<typename T, size_t N>
const T& MultiVector<T, N>::operator()(std::initializer_list<size_t> indices) const
{
    return data[flatten_index(std::vector<size_t>(indices))];
}

template<typename T, size_t N>
const std::vector<size_t>& MultiVector<T, N>::get_shape() const
{
    return shape;
}

template<typename T, size_t N>
T* MultiVector<T, N>::begin()
{
    return data.data();
}

template<typename T, size_t N>
const T* MultiVector<T, N>::begin() const
{
    return data.data();
}

template<typename T, size_t N>
T* MultiVector<T, N>::end()
{
    return data.data() + data.size();
}

template<typename T, size_t N>
const T* MultiVector<T, N>::end() const
{
    return data.data() + data.size();
}

template<typename T, size_t N>
MultiVector<T, N> MultiVector<T, N>::concatenate(
    const MultiVector<T, N>& a,
    const MultiVector<T, N>& b)
{
    const auto& shape_a = a.get_shape();
    const auto& shape_b = b.get_shape();

    // Check if shapes match except for concatenation axis
    if (shape_a[0] != shape_b[0]) {
        throw std::invalid_argument(
            "First dimensions must match for concatenation");
    }

    // Create new MultiVector with combined size
    std::vector<size_t> new_shape = shape_a;
    new_shape[1] = shape_a[1] + shape_b[1];
    MultiVector<T, N> result(new_shape, T());

    // Copy data from first MultiVector
    for (size_t i = 0; i < shape_a[0]; ++i) {
        for (size_t j = 0; j < shape_a[1]; ++j) {
            result({i, j}) = a({i, j});
        }
    }

    // Copy data from second MultiVector
    for (size_t i = 0; i < shape_b[0]; ++i) {
        for (size_t j = 0; j < shape_b[1]; ++j) {
            result({i, shape_a[1] + j}) = b({i, j});
        }
    }

    return result;
}

template<typename T, size_t N>
MultiVector<float, N> MultiVector<T, N>::abs() const
{
    // Create output MultiVector with same shape
    MultiVector<float, N> result(shape, 0.0);

    // Calculate absolute value for each element
    for (size_t i = 0; i < data.size(); ++i) {
        result.data[i] = std::abs(data[i]);
    }

    return result;
}

// Base class instantiations - these will automatically instantiate all member functions
template class MultiVector<float, 2>;
template class MultiVector<float, 3>;
template class MultiVector<float, 4>;
template class MultiVector<bool, 2>;
template class MultiVector<std::complex<float>, 2>;
template class MultiVector<std::complex<float>, 3>;
template class MultiVector<std::complex<float>, 4>;

// Only need to explicitly instantiate abs() since it returns a different type
// template MultiVector<float, 4> MultiVector<std::complex<float>, 4>::abs() const;