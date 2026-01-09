#ifndef UTILS_RTDP_H
#define UTILS_RTDP_H

// Custom libraries
#include "MultiVector.h"

// CXX standard libraries
#include <string>

MultiVector<float, 3> normalization(
    const MultiVector<float, 3>& data_win,
    const std::string& method,
    int time_axis = 1,
    int freq_axis = 2
);

#endif // UTILS_RTDP_H