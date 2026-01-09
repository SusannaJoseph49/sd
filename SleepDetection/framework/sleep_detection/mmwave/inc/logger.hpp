#pragma once

// CXX standard libraries
#include <string>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <streambuf>
#include <memory>
#include <sstream>

class Logger {
public:
    Logger(bool debug_enabled, const std::string& log_dir);
    ~Logger();

    void log(const std::string& message);
    void info(const std::string& message) { log(message); }

private:
    class TeeStream : public std::streambuf {
    public:
        TeeStream(std::streambuf* buf1, std::streambuf* buf2) : sb1_(buf1), sb2_(buf2) {}

    protected:
        virtual int overflow(int c) override;

    private:
        std::streambuf* sb1_;
        std::streambuf* sb2_;
    };

    bool debug_enabled_;
    std::ofstream log_file_;
    std::streambuf* original_cout_buf_;
    std::unique_ptr<TeeStream> tee_buffer_;

    std::string get_timestamp();
    void ensure_log_directory(const std::string& path);
};