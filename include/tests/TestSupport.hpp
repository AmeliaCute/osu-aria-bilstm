#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace osubilstm::tests
{
    inline constexpr int SKIPPED = 77;

    class Checker
    {
        public:
        void Expect(bool condition, const std::string& what)
        {
            if(condition) return;

            std::printf("FAILED: %s\n", what.c_str());
            ++failures;
        }

        int Finish(const char* suite) const
        {
            if(failures == 0) std::printf("%s: all checks passed\n", suite);
            else std::printf("%s: %d checks failed\n", suite, failures);

            return failures == 0 ? 0 : 1;
        }

        private:
        int failures = 0;
    };

    inline std::string EnvironmentOr(const char* name, const char* fallback)
    {
        const char* value = std::getenv(name);
        return value ? value : fallback;
    }

    inline std::string RawDirectory()
    {
        return EnvironmentOr("OSUBILSTM_RAW_DIR", "/mnt/Fat SSD/Osu-LSTM/RawTech2");
    }

    inline std::string ProcessedDirectory()
    {
        return EnvironmentOr("OSUBILSTM_PROCESSED_DIR", "/mnt/Fat SSD/Osu-LSTM/ProcessedTech2");
    }

    inline std::string ScratchDirectory()
    {
        return EnvironmentOr("TMPDIR", "/tmp");
    }
}
