#include <audio/AudioDecoder.hpp>

extern "C"
{
#include <libavutil/log.h>
}

#include <mutex>

namespace osubilstm::audio
{
    void QuietLogs()
    {
        static std::once_flag once;
        std::call_once(once, []
                       { av_log_set_level(AV_LOG_FATAL); });
    }
}
