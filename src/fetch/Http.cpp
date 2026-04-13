#include <curl/curl.h>
#include <fetch/Http.hpp>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace osubilstm::fetch
{
    namespace
    {
        constexpr long TOO_MANY_REQUESTS = 429;
        constexpr int THROTTLE_FACTOR = 4;

        size_t appendBody(char* data, size_t size, size_t count, void* target)
        {
            static_cast<std::string*>(target)->append(data, size * count);
            return size * count;
        }

        void initializeCurl()
        {
            static std::once_flag once;
            std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
        }

        struct HeaderList
        {
            curl_slist* List = nullptr;

            explicit HeaderList(const std::vector<std::string>& headers)
            {
                for(const std::string& header : headers) List = curl_slist_append(List, header.c_str());
            }

            ~HeaderList() { curl_slist_free_all(List); }

            HeaderList(const HeaderList&) = delete;
            HeaderList& operator=(const HeaderList&) = delete;
        };

        bool retryable(long status)
        {
            return status == 0 || status == TOO_MANY_REQUESTS || status >= 500;
        }
    }

    HttpClient::HttpClient(std::string userAgent) : agent(std::move(userAgent))
    {
        initializeCurl();
        handle = curl_easy_init();

        if(!handle) throw std::runtime_error("curl_easy_init failed");
    }

    HttpClient::~HttpClient()
    {
        curl_easy_cleanup(static_cast<CURL*>(handle));
    }

    std::string HttpClient::Escape(const std::string& text)
    {
        char* escaped = curl_easy_escape(nullptr, text.c_str(), static_cast<int>(text.size()));
        std::string result = escaped ? escaped : "";
        curl_free(escaped);
        return result;
    }

    HttpResponse HttpClient::Request(const std::string& url, const std::vector<std::string>& headers, const std::string* form, std::chrono::seconds timeout)
    {
        CURL* curl = static_cast<CURL*>(handle);
        const HeaderList list(headers);
        HttpResponse response;
        curl_easy_reset(curl);
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_USERAGENT, agent.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, static_cast<long>(timeout.count()));
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list.List);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, appendBody);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response.Body);

        if(form) curl_easy_setopt(curl, CURLOPT_POSTFIELDS, form->c_str());

        if(curl_easy_perform(curl) != CURLE_OK) return {0, {}};

        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response.Status);
        return response;
    }

    std::optional<std::string> HttpClient::withRetries(const std::string& url, const std::vector<std::string>& headers, const std::string* form, const RetryPolicy& policy)
    {
        for(int attempt = 0; attempt < policy.Attempts; ++attempt)
        {
            HttpResponse response = Request(url, headers, form, policy.Timeout);

            if(response.Status == 200) return std::move(response.Body);
            if(!retryable(response.Status)) return std::nullopt;

            const int factor = response.Status == TOO_MANY_REQUESTS ? THROTTLE_FACTOR : 1;
            std::this_thread::sleep_for(policy.Delay * factor * (attempt + 1));
        }

        return std::nullopt;
    }

    std::optional<std::string> HttpClient::Get(const std::string& url, const std::vector<std::string>& headers, const RetryPolicy& policy)
    {
        return withRetries(url, headers, nullptr, policy);
    }

    std::optional<std::string> HttpClient::Post(const std::string& url, const std::string& form, const std::vector<std::string>& headers, const RetryPolicy& policy)
    {
        return withRetries(url, headers, &form, policy);
    }
}
