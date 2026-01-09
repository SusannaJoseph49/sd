#pragma once

#include <pthread.h>
#include <semaphore.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <vector>
#include <mutex>

#include "aifw/AIModelService.h"

class LowFreqPreprocessor {
public:
    LowFreqPreprocessor(aifw::AIModelService *aiservice);
    ~LowFreqPreprocessor();

    void push_data(int frame_no);
    void wait_task_done(void);
    int init(void);
    void deinit(void);

private:
    // task
    static void *runner(void *arg);
    void run(void);

    int handle_message(void);
    void wait_signal();
    void post_signal();

private:
    pthread_t m_tid;
    sem_t m_signal;
    sem_t m_task_signal;
    pthread_mutex_t m_lock;
    std::deque<int> m_queue;

    // AI
    aifw::AIModelService *m_aiservice;
};