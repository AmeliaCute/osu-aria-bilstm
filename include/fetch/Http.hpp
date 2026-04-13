#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace osubilstm::fetch
{
    struct HttpResponse
    {
        long Status = 0;
        std::string Body;
    };

    struct RetryPolicy
    {
        int Attempts = 5;
        std::chrono::seconds Delay{3};
        std::chrono::seconds Timeout{180};
    };

    class HttpClient
    {
        public:
        explicit HttpClient(std::string userAgent);
        ~HttpClient();
        HttpClient(const HttpClient&) = delete;
        HttpClient& operator=(const HttpClient&) = delete;

        HttpResponse Request(const std::string& url, const std::vector<std::string>& headers, const std::string* form, std::chrono::seconds timeout);
        std::optional<std::string> Get(const std::string& url, const std::vector<std::string>& headers, const RetryPolicy& policy);
        std::optional<std::string> Post(const std::string& url, const std::string& form, const std::vector<std::string>& headers, const RetryPolicy& policy);

        static std::string Escape(const std::string& text);

        private:
        void* handle = nullptr;
        std::string agent;

        std::optional<std::string> withRetries(const std::string& url, const std::vector<std::string>& headers, const std::string* form, const RetryPolicy& policy);
    };
}
