// The two files of a requester's process: the prompt that it is given, and the tokens that it has at its end.
#pragma once
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "protocol/base/number.h"

namespace runtime {

// The prompt's tokens: whole numbers, with blanks or line ends between them. Throws if the file cannot be read, or if
// it holds anything else.
inline std::vector<int32_t> read_prompt(const std::string &path)
{
	std::ifstream file(path);
	if (!file)
		throw std::runtime_error(std::format("cannot read {}", path));
	std::vector<int32_t> tokens;
	for (std::string word; file >> word;) {
		const std::optional<int32_t> token = protocol::parse_number<int32_t>(word);
		if (!token)
			throw std::runtime_error(std::format("{}: {} is no token", path, word));
		tokens.push_back(*token);
	}
	return tokens;
}

// One line: tokens <id>... Throws if it is not written whole.
inline void write_tokens(const std::string &path, const std::vector<int32_t> &tokens)
{
	std::ofstream file(path);
	file << "tokens";
	for (const int32_t token : tokens)
		file << ' ' << token;
	file << '\n';
	file.close();
	if (!file)
		throw std::runtime_error(std::format("cannot write {}", path));
}

}  // namespace runtime
