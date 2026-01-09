#ifndef MULTI_DIM_ARRAY_H
#define MULTI_DIM_ARRAY_H

#include <cstdarg>
#include <cstddef>
#include "common.h"

#define SD_PI 3.141592653589793f
#define HALF_SD_PI (SD_PI/2)

typedef struct {
    float real;
    float imag;
} c_complex;

c_complex multiplyComplex(const c_complex z1, const c_complex z2);

enum class ArrayType {
    COMPLEX,
    FLOAT,
    BOOLEAN,
    INT,
    SIZE_T,
    PAIR_INT,
    CPP_COMPLEX
};

typedef struct {
    void* data;
    size_t* dims;
    size_t ndim;
    ArrayType type;
} array_t;

void* allocate_array(ArrayType type, size_t count, ...);
void deallocate_array(ArrayType type, void* array, size_t count, ...);
array_t array_create(size_t ndim, size_t dims[], ArrayType type);

// Custom implementation of std::arg
float atan_approx(float x);
float atan2_approx(float y, float x);
float fast_pow(float base, int exp);

#endif // MULTI_DIM_ARRAY_H