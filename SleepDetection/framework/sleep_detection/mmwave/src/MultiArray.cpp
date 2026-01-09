#include "MultiArray.h"

#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <stdio.h>
#include <utility>
#include <complex>

c_complex multiplyComplex(const c_complex& z1, const c_complex& z2)
{
    c_complex result;
    result.real = z1.real * z2.real - z1.imag * z2.imag;
    result.imag = z1.real * z2.imag + z1.imag * z2.real;
    return result;
}

float atan_approx(float x)
{
    if (x < -1.0) return -1 * HALF_SD_PI - atan_approx(1.0 / x);
    if (x > 1.0)  return HALF_SD_PI - atan_approx(1.0 / x);
    float x2 = x * x;
    return x * (1 - x2 / 3 + x2 * x2 / 5 - x2 * x2 * x2 / 7);
}

float atan2_approx(float y, float x)
{
    if (x > 0) return atan_approx(y / x);
    if (x < 0 && y >= 0) return atan_approx(y / x) + SD_PI;
    if (x < 0 && y < 0)  return atan_approx(y / x) - SD_PI;
    if (x == 0 && y > 0) return HALF_SD_PI;
    if (x == 0 && y < 0) return -1 * HALF_SD_PI;
    return 0;
}

float fast_pow(float base, int exp)
{
    float res = 1.0;
    int negative = exp < 0;
    if (negative) exp = -exp;

    while (exp) {
        if (exp & 1) res = res * base;
        base *= base;
        exp >>= 1;
    }

    return negative ? 1.0 / res : res;
}

c_complex conj(const c_complex& z)
{
    c_complex result;
    result.real = z.real;
    result.imag = -z.imag;
    return result;
}

void* allocate_recursive(ArrayType type, size_t dim,
                         size_t* args, int index)
{
    size_t size = args[index];

    if (dim == 1) {
        switch (type) {
        case ArrayType::COMPLEX:
            return new c_complex[size]();
        case ArrayType::FLOAT:
            return new float[size]();
        case ArrayType::BOOLEAN:
            return new bool[size]();
        case ArrayType::INT:
            return new int[size]();
        case ArrayType::SIZE_T:
            return new size_t[size]();
        case ArrayType::PAIR_INT:
            return new std::pair<int, int>[size]();
        case ArrayType::CPP_COMPLEX:
            return new std::complex<float>[size]();
        default:
            return nullptr; // Can return error from here later
        }
    }

    void** array = new void*[size];
    for (size_t i = 0; i < size; ++i) {
        array[i] = allocate_recursive(type, dim - 1, args, index + 1);
    }
    return array;
}

void* allocate_array(ArrayType type, size_t count, ...)
{
    size_t* argList = new size_t[count];

    va_list args;
    va_start(args, count);
    for (int i = 0; i < count; i++) {
        int arg = va_arg(args, int);
        argList[i] = arg;
    }
    va_end(args);

    void* result = allocate_recursive(type, count, argList, 0);
    delete[] argList;
    return result;
}

void deallocate_recursive(ArrayType type, void* ptr,
                           size_t dim, size_t* args, int index)
{
    if (dim == 1) {
        switch (type) {
        case ArrayType::COMPLEX:
            delete[] static_cast<c_complex*>(ptr);
            return;
        case ArrayType::FLOAT:
            delete[] static_cast<float*>(ptr);
            return;
        case ArrayType::BOOLEAN:
            delete[] static_cast<bool*>(ptr);
            return;
        case ArrayType::INT:
            delete[] static_cast<int*>(ptr);
            return;
        case ArrayType::SIZE_T:
            delete[] static_cast<size_t*>(ptr);
            return;
        case ArrayType::PAIR_INT:
            delete[] static_cast<std::pair<int, int>*>(ptr);
            return;
        case ArrayType::CPP_COMPLEX:
            delete[] static_cast<std::complex<float>*>(ptr);
            return;
        default:
            return; // Can return error from here later
        }
    }

    size_t size = args[index];
    void** array = static_cast<void**>(ptr);
    for (size_t i = 0; i < size; ++i) {
        deallocate_recursive(type, array[i],
                             dim - 1, args, index + 1);
    }
    delete[] array;
}

void deallocate_array(ArrayType type, void* array, size_t count, ...)
{
    size_t* argList = new size_t[count];

    va_list args;
    va_start(args, count);
    for (int i = 0; i < count; i++) {
        int arg = va_arg(args, int);
        argList[i] = arg;
    }
    va_end(args);

    deallocate_recursive(type, array, count, argList, 0);
    delete[] argList;
}

array_t* array_create(size_t ndim, size_t dims[], ArrayType type)
{
    array_t* arr = new array_t;
    arr->ndim = ndim;
    arr->dims = new size_t[ndim];
    memcpy(arr->dims, dims, ndim * sizeof(size_t));
    arr->type = type;
    arr->data = allocate_recursive(type, ndim, dims, 0);
    return arr;
}

void array_destroy(array_t* arr)
{
    deallocate_recursive(arr->type, arr->data,
                          arr->ndim, arr->dims, 0);
    delete[] arr->dims;
    delete arr;
    arr = nullptr;
}