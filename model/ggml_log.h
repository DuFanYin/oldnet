// ggml's one log, while a tensor is set a window at a time.
#pragma once
#include <string>

#include "ggml.h"

namespace model {

// While this lives, a line that its thread's calls have ggml log twice in a row at the debug level is logged once: ggml
// tells of a repacked tensor each time that it is given bytes of it. ggml's one log callback is set once, before main,
// so filters on several threads do not meet.
class RepeatedLogFilter {
public:
	RepeatedLogFilter() { last_line = &line_; }
	~RepeatedLogFilter() { last_line = nullptr; }
	RepeatedLogFilter(const RepeatedLogFilter &) = delete;
	RepeatedLogFilter &operator=(const RepeatedLogFilter &) = delete;

private:
	struct Log {
		ggml_log_callback callback = nullptr;
		void *data = nullptr;
		Log();
	};
	static void say(ggml_log_level level, const char *text, void *);

	static const Log log;                        // ggml's own
	static thread_local std::string *last_line;  // of the filter that lives on this thread
	std::string line_;
};

}  // namespace model
