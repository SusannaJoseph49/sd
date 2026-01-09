#include "low_frequency_preprocessor.h"
#include "common.h"
#include "profile_tool.h"

#define LOCKQ               \
    do {                    \
        pthread_mutex_lock(&m_lock); \
    } while (0)

#define UNLOCKQ             \
    do {                    \
        pthread_mutex_unlock(&m_lock); \
    } while (0)

extern ProfileTool g_profile_tool;

LowFreqPreprocessor::LowFreqPreprocessor(aifw::AIModelService *aiservice)
{
    m_aiservice = aiservice;
}

LowFreqPreprocessor::~LowFreqPreprocessor()
{
#ifdef USING_MULTI_THREAD
    printf("wait low freq runner termination\n");
    pthread_join(m_tid, NULL);
#endif
    sem_destroy(&m_signal);
    sem_destroy(&m_task_signal);
    pthread_mutex_destroy(&m_lock);
}

int LowFreqPreprocessor::init(void)
{
    // TODO: free allocated resource

    int res = sem_init(&m_signal, 0, 0);
    printf("low signal init %d\n", res);
    if (res != 0) {
        return -1;
    }

    res = sem_init(&m_task_signal, 0, 0);
    printf("low task signal init %d\n", res);
    if (res != 0) {
        return -1;
    }

    res = pthread_mutex_init(&m_lock, NULL);
    printf("low lock result %d\n", res);
    if (res != 0) {
        return -1;
    }

#ifdef USING_MULTI_THREAD
#ifndef __LINUX__
    pthread_attr_t attr;
    printf("low thread set stack size\n");
    if (pthread_attr_init(&attr) != 0) {
        printf("Failed pthread_attr_init");
        return -1;
    }

    attr.affinity = 1 << 1;
    pthread_attr_setstacksize(&attr, 17 * 1024);

    if (pthread_create(&m_tid, &attr,
                       &LowFreqPreprocessor::runner, this) != 0) {
        printf("low thread_create error");
        return -1;
    }

    pthread_setname_np(m_tid, "LF_Processor");
    printf("low_freq: Low Frequency Processor thread created.\n");

#else
    if (pthread_create(&m_tid, NULL,
                       &LowFreqPreprocessor::runner, this) != 0) {
        printf("low thread_create error");
        return -1;
    }

    pthread_setname_np(m_tid, "LF_Processor");
    printf("low_freq: Low Frequency Processor thread created.\n");
#endif
#endif // USING_MULTI_THREAD

    return 0;
}

void LowFreqPreprocessor::deinit(void)
{
}

void *LowFreqPreprocessor::runner(void *arg)
{
    // printf("low_task: --> %s\n", __FUNCTION__);
    char thread_name[16];

#ifndef __LINUX__
    if (pthread_getname_np(pthread_self(), thread_name)) {
        strncpy((char *)thread_name, "NONE", 5);
    }
#else
    if (pthread_getname_np(pthread_self(),
                           thread_name, sizeof(thread_name))) {
        strncpy(thread_name, "NONE", 5);
    }
#endif

    printf("[%s] Thread started\n", thread_name);

    LowFreqPreprocessor *instance =
        static_cast<LowFreqPreprocessor *>(arg);

    instance->run();

    printf("[%s] Thread exiting\n", thread_name);
    return nullptr;
}

int LowFreqPreprocessor::handle_message(void)
{
    LOCKQ;
    if (m_queue.empty()) {
        UNLOCKQ;
        return 0;
    }

    int frame_no = m_queue.front();
    m_queue.pop_front();
    UNLOCKQ;

    g_profile_tool.push_profile(ProfileTool::LOW_FREQ,
                                ProfileTool::START);

    float dummy_data = frame_no;
    m_aiservice->pushData(&dummy_data, 1);

    g_profile_tool.push_profile(ProfileTool::LOW_FREQ,
                                ProfileTool::END);

    if (frame_no == 403) {
        // TODO:
        printf("low_task: handle all messages. terminate thread\n");
        g_profile_tool.print_result();
        return -1;
    }

    return 0;
}

void LowFreqPreprocessor::run(void)
{
    printf("low_task: start low freq handler\n");

    while (1) {
        wait_signal();
        int res = handle_message();
        if (res != 0) {
            printf("low_task: receive error msg %d\n", res);
            break;
        }
    }

    printf("low_task: terminate low freq handler\n");
    sem_post(&m_task_signal);
}

void LowFreqPreprocessor::post_signal()
{
    sem_post(&m_signal);
}

void LowFreqPreprocessor::wait_signal()
{
    sem_wait(&m_signal);
}

void LowFreqPreprocessor::wait_task_done(void)
{
    printf("low wait task signal\n");
#ifdef USING_MULTI_THREAD
    sem_wait(&m_task_signal);
#endif
}

void LowFreqPreprocessor::push_data(int frame_no)
{
    LOCKQ;
    m_queue.push_back(frame_no);
    UNLOCKQ;

#ifdef USING_MULTI_THREAD
    post_signal();
#else
    handle_message();
#endif
}