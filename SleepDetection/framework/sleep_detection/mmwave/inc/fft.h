#pragma once

#include <cmath>
#include <complex>
#include <vector>

#include "MultiVector.h"
#include "MultiArray.h"
#include "common.h"

#ifndef __LINUX__
#include "cmsis_dsp/include/transform_functions.h"
#include "cmsis_dsp/include/support_functions.h"
#endif

constexpr float PI2 = 3.14159265358979323846;
constexpr float TWO_PI = 2.0 * PI2;

#define MULTIPLY_COMPLEX(z1, z2) (c_complex{ \
    (z1).real * (z2).real - (z1).imag * (z2).imag, \
    (z1).real * (z2).imag + (z1).imag * (z2).real  \
})

class FFT {
public:
    // Helper function to check if number is power of 2
    static bool isPowerOfTwo(size_t n) { return n && !(n & (n - 1)); }

    // Main FFT function
    static std::vector<std::complex<float>> fft(
        const std::vector<std::complex<float>>& input
    ) {
        size_t n = input.size();

        if (isPowerOfTwo(n)) {
            return fftPowerOfTwo(input);
        } else {
            return dft(input); // Use direct DFT for non-power-of-2 sizes
        }
    }

    static void fft_c(void* input, size_t n) {
        if (isPowerOfTwo(n)) {
            return fftPowerOfTwo_c(input, n);
        } else {
            return dft_c(input, n); // Use direct DFT for non-power-of-2 sizes
        }
    }

    static inline c_complex polar(float rho, float theta) {
        c_complex z;
        z.real = rho * cos(theta);
        z.imag = rho * sin(theta);
        return z;
    }

private:
    // Direct DFT calculation for non-power-of-2 sizes
    static std::vector<std::complex<float>> dft(
        const std::vector<std::complex<float>>& input
    ) {
        SD_LOGD("[TEMP]==========calling dft with size: %d==========\n",
                input.size());

        size_t n = input.size();
        std::vector<std::complex<float>> output(n);

        for (size_t k = 0; k < n; k++) {
            std::complex<float> sum(0.0, 0.0);
            for (size_t t = 0; t < n; t++) {
                float angle = -TWO_PI *
                              static_cast<float>(t * k) /
                              static_cast<float>(n);
                std::complex<float> w = std::polar(1.0f, angle);
                sum += input[t] * w;
            }
            output[k] = sum;
        }

        return output;
    }

    // FFT implementation for power of 2 sized input
    static std::vector<std::complex<float>> fftPowerOfTwo(
        const std::vector<std::complex<float>>& input
    ) {
        size_t n = input.size();
        size_t log2n = static_cast<size_t>(std::log2(n));

        std::vector<std::complex<float>> output(n);
        for (size_t i = 0; i < n; i++) {
            output[bitReverse(i, log2n)] = input[i];
        }

        for (size_t s = 1; s <= log2n; s++) {
            size_t m = 1 << s;
            size_t m2 = m >> 1;
            std::complex<float> w(1, 0);

            float theta = -TWO_PI / static_cast<float>(m);
            std::complex<float> wm = std::polar(1.0f, theta);

            for (size_t j = 0; j < m2; j++) {
                for (size_t k = j; k < n; k += m) {
                    std::complex<float> t = w * output[k + m2];
                    std::complex<float> u = output[k];
                    output[k] = u + t;
                    output[k + m2] = u - t;
                }
                w *= wm;
            }
        }

        return output;
    }

#ifndef __LINUX__

    static void* fftPowerOfTwo_c(void* input, size_t n) {
        size_t log2n = static_cast<size_t>(std::log2(n));
        c_complex* input_c = static_cast<c_complex*>(input);
        c_complex* output = new c_complex[n];

        float* fft_buffer = new float[n * 2];
        for (size_t i = 0; i < n; i++) {
            fft_buffer[2 * i] = input_c[i].real;
            fft_buffer[2 * i + 1] = input_c[i].imag;
        }

        arm_cfft_instance_f32 fft_instance;
        arm_cfft_init_f32(&fft_instance, n);

        // Perform in-place FFT
        arm_cfft_f32(&fft_instance, fft_buffer, 0, 1);

        // Convert back to complex struct format
        for (uint32_t i = 0; i < n; i++) {
            output[i].real = fft_buffer[2 * i];
            output[i].imag = fft_buffer[2 * i + 1];
        }

        delete[] fft_buffer;
        return output;
    }

#else

    static void* fftPowerOfTwo_c(void* input, size_t n) {
        size_t log2n = static_cast<size_t>(std::log2(n));
        c_complex* input_c = static_cast<c_complex*>(input);
        c_complex* output = new c_complex[n];

        for (size_t i = 0; i < n; i++) {
            output[bitReverse(i, log2n)] = input_c[i];
        }

        for (size_t s = 1; s <= log2n; s++) {
            size_t m = 1 << s;
            size_t m2 = m >> 1;
            c_complex w = {1, 0};

            float theta = -TWO_PI / static_cast<float>(m);
            c_complex wm = polar(1.0, theta);

            for (size_t j = 0; j < m2; j++) {
                for (size_t k = j; k < n; k += m) {
                    c_complex t =
                        MULTIPLY_COMPLEX(w, output[k + m2]);
                    c_complex u = output[k];
                    output[k] = {u.real + t.real, u.imag + t.imag};
                    output[k + m2] =
                        {u.real - t.real, u.imag - t.imag};
                }
                w = MULTIPLY_COMPLEX(w, wm);
            }
        }

        return output;
    }

#endif

    static void* dft_c(void* input, size_t n) {
        // SD_LOGD("[TEMP]==========calling dft_c with size: %d==========\n", n);

        c_complex* input_c = static_cast<c_complex*>(input);
        c_complex* output = new c_complex[n];

        for (size_t k = 0; k < n; k++) {
            c_complex sum = {0.0, 0.0};
            for (size_t t = 0; t < n; t++) {
                float angle = -TWO_PI *
                              static_cast<float>(t * k) /
                              static_cast<float>(n);
                auto res = std::polar(1.0f, angle);
                c_complex w = {res.real(), res.imag()};
                c_complex product =
                    multiplyComplex(input_c[t], w);
                sum = {sum.real + product.real,
                       sum.imag + product.imag};
            }
            output[k] = sum;
        }

        return output;
    }

    // Bit reversal for FFT
    static inline size_t bitReverse(size_t x, size_t log2n) {
        size_t n = 0;
        for (size_t i = 0; i < log2n; i++) {
            n <<= 1;
            n |= (x & 1);
            x >>= 1;
        }
        return n;
    }
};