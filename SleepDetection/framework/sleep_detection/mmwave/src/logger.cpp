// Custom library
#include "logger.hpp"

// CXX standard libraries
#ifndef __LINUX__
#include <experimental/filesystem>
#else
#include <filesystem>
#endif

#include <iostream>
#include <memory>
#include <sstream>
#include <iomanip>

#ifndef __LINUX__
namespace fs = std::experimental::filesystem;
#else
namespace fs = std::filesystem;
#endif

int Logger::TeeStream::overflow(int c)
{
    if (c == EOF) return !EOF;
    sb1_->sputc(c);
    sb2_->sputc(c);
    return c;
}

Logger::Logger(bool debug_enabled, const std::string& log_dir)
    : debug_enabled_(debug_enabled),
      original_cout_buf_(nullptr),
      tee_buffer_(nullptr)
{
    if (debug_enabled_) {
        ensure_log_directory(log_dir);

        std::string filename =
            log_dir + "/processing_log_" + get_timestamp() + ".txt";

        log_file_.open(filename, std::ios::out | std::ios::app);

        if (log_file_.is_open()) {
            original_cout_buf_ = std::cout.rdbuf();
            tee_buffer_ = std::make_unique<TeeStream>(
                original_cout_buf_,
                log_file_.rdbuf());
            std::cout.rdbuf(tee_buffer_.get());
        }
    }
}

Logger::~Logger()
{
    if (debug_enabled_ && original_cout_buf_) {
        std::cout.rdbuf(original_cout_buf_);
    }

    if (log_file_.is_open()) {
        log_file_.close();
    }
}

void Logger::log(const std::string& message)
{
    if (!debug_enabled_) return;

    std::string full_msg =
        "[" + get_timestamp() + "] " + message;

    std::cout << full_msg << std::endl;
}

std::string Logger::get_timestamp()
{
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);

    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%Y%m%d_%H%M%S");
    return ss.str();
}

void Logger::ensure_log_directory(const std::string& path)
{
    fs::path dir(path);

    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }
}