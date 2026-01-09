/*************************************************************/

#pragma once

#include <stdio.h>
#include <string.h>

#define CONFIG_SD_LOGD
// #define CONFIG_SD_LOGM
#define CONFIG_SD_LOGE

// #define MMWAV_DATA_DUMP

static const char *file_name = 0;

#define TAG_SD "[SLEEP_DETECTION]"
#define TAG_MM "[MMWAVE_DRIVER]"

#define _FILE_NAME \
    file_name ? file_name : \
    (file_name = strrchr(__FILE__, '/') ? \
        (char *)(strrchr(__FILE__, '/') + 1) : \
        __FILE__)

#define PRINT_LOG(color, tag, ...)                          \
    do {                                                     \
        printf(color tag "[%s]::%s():%d: ",                 \
               _FILE_NAME, __func__, __LINE__);              \
        printf(__VA_ARGS__);                                 \
        printf("\033[m\n");                                  \
    } while (0)

#ifdef CONFIG_SD_LOGE
#define SD_LOGE(...) PRINT_LOG("\033[31m", TAG_SD, __VA_ARGS__)
#else
#define SD_LOGE(...)
#endif

#ifdef CONFIG_SD_LOGD
#define SD_LOGD(...) PRINT_LOG("\033[33m", TAG_SD, __VA_ARGS__)
#else
#define SD_LOGD(...)
#endif

#ifdef CONFIG_SD_LOGM
#define SD_LOGM(...) PRINT_LOG("\033[34m", TAG_MM, __VA_ARGS__)
#else
#define SD_LOGM(...)
#endif

// #define USING_MULTI_THREAD
// #define USE_CPP_CODE

/////////// ENABLE ANY ONE ///////////
// #define MMWAVE_DATA_FROM_PC
// #define MMWAVE_DATA_FROM_SENSOR
// #define MMWAVE_DATA_FROM_FILE
#define MMWAVE_DATA_FROM_SDC