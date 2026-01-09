#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int sd_init(void);
int sd_start(void);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <cstdint>
#include <vector>
#include <mutex>
#include <cstddef>

struct FrameData {
    uint16_t frame_id;
    uint8_t expected_cube_id;
    std::vector<uint8_t> cube_data[6];
    bool cube_received[6] = {false};
};

const size_t FRAME_SIZE_BYTES = 98304;
const size_t NUM_SAMPLES = FRAME_SIZE_BYTES / sizeof(int16_t); // 49152
const size_t MIN_CUBE_ID = 1;
const size_t MAX_CUBE_ID = 6;

#endif