#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>
#include <string>
#include <cstring>
#include <cstdio>
#include <fstream>

#define BUFFER_SIZE 98304
#define PORT 8693
#define SERVER_ADDRESS "10.0.0.2"

typedef void (*collectData)(float* buffer, uint16_t size);

class DataReceiver {
public:
    DataReceiver();
    ~DataReceiver();

    void start(collectData dc, uint16_t size); // Function to start the data receiver
    void stop();                               // Function to stop the data receiver

private:
};