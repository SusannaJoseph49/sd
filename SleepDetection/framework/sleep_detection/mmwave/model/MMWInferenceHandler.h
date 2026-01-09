#pragma once

#include "aifw/aifw.h"
#include "aifw/AIModel.h"
#include "aifw/AIInferenceHandler.h"
#include "aifw/AIProcessHandler.h"

class MMWInferenceHandler : public aifw::AIInferenceHandler
{
public:
    MMWInferenceHandler(InferenceResultListener listener);
    ~MMWInferenceHandler();

    AIFW_RESULT onInferenceFinished(uint16_t idx, void *finalResult);
    AIFW_RESULT prepare(void);

private:
    std::shared_ptr<aifw::AIModel> mMMWModel;
    std::shared_ptr<aifw::AIProcessHandler> mMMWProcessHandler;
};
