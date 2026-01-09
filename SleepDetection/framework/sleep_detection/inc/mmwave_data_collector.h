#ifndef MMWAVE_DATA_COLLECTOR_H
#define MMWAVE_DATA_COLLECTOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;
    size_t bytes;
    uint16_t frame_id;
    uint8_t cube_number;
} mmwave_callback_data;

// pointer to function that takes mmwave_callback_data as argument
typedef void (*mmwave_cb)(const mmwave_callback_data *callback_data);

// function that takes pointer of type mmwave_cb
void mmwave_register_callback(mmwave_cb cb);

int mmwave_prepare(void);
int mmwave_start(void);
int mmwave_stop(void);
int mmwave_show(void);
int mmwave_fw_version(void);
int mmwave_update_fw(const char *path);

#ifdef __cplusplus
}
#endif

#endif