#include "model/ggml_log.h"

namespace model {

RepeatedLogFilter::Log::Log()
{
	ggml_log_get(&callback, &data);
	ggml_log_set(say, nullptr);
}

void RepeatedLogFilter::say(ggml_log_level level, const char *text, void *)
{
	if (level == GGML_LOG_LEVEL_DEBUG && last_line) {
		if (*last_line == text)
			return;
		*last_line = text;
	}
	log.callback(level, text, log.data);
}

const RepeatedLogFilter::Log RepeatedLogFilter::log;
thread_local std::string *RepeatedLogFilter::last_line = nullptr;

}  // namespace model
