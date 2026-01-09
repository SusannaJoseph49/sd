#include "MMWInferenceHandler.h"

#include "MMWProcessHandler.h"
#include "aifw/AIModel.h"
#include "aifw/aifw.h"
#include "common.h"

#ifndef __LINUX__
#define MODEL_INFO_PATH "/res/sleep_detection/sleep_detection/mmw.json"
#else
#define MODEL_INFO_PATH "apps/linux/res/mmw_linux.json"
#endif

static uint16_t gModelCount = 1;

MMWInferenceHandler::MMWInferenceHandler(InferenceResultListener listener)
    : AIInferenceHandler(gModelCount, listener) {}

MMWInferenceHandler::~MMWInferenceHandler() {}

AIFW_RESULT MMWInferenceHandler::prepare(void) {
    mMMWProcessHandler = std::make_shared<MMWProcessHandler>();
    mMMWModel = std::make_shared<aifw::AIModel>(mMMWProcessHandler);
    mMMWModel->loadModel(MODEL_INFO_PATH);
    attachModel(mMMWModel);
    return AIFW_OK;
}

AIFW_RESULT MMWInferenceHandler::onInferenceFinished(uint16_t idx, void *finalResult) {
    AIFW_RESULT res;
    res = mMMWModel->getResultData(
        (float *)finalResult,
        mMMWModel->getModelAttribute().postProcessResultCount
    );
    if (res != AIFW_OK) {
        SD_LOGD("get result data of model failed");
        return res;
    }
    return AIFW_OK;
}
