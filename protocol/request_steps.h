// A request's steps: how its tokens are cut into steps (the KV cache depends on which tokens are computed
// alone, so the steps are part of the request and a recomputation repeats them).
// The prompt's m tokens are cut into ubatches of 512 (llama.cpp's, as one node would), each into chunks of
// at most chunk_len tokens, none of one token unless its ubatch is one token; then every generated
// token is a step of its own. What a node knows of a request's steps, learned from the request or from a node that
// knows them, is its RequestShape.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/msg.h"

namespace protocol {

// A request fits in a node's KV cache of n_ctx positions (Settings::n_ctx; 0: any): its prompt and the tokens to
// generate, but the last, which is never computed on. Its requester, its coordinator and a node that takes it judge alike.
inline bool fits(const Request &r, int n_ctx)
{
	return n_ctx <= 0 || (int64_t)r.prompt.size() + r.n_gen - 1 <= n_ctx;
}

struct RequestSteps {
	int m = 0, chunk_len = 64;
	std::vector<int> start;		// by prompt step: the position of its first token; then m

	RequestSteps() = default;
	RequestSteps(int m_, int chunk_len_);
	int M() const { return (int)start.size() - 1; }	// the prompt's steps
	int pos(int i) const { return i < M() ? start[i] : m + (i - M()); }
	int T(int i) const { return i < M() ? start[i + 1] - start[i] : 1; }
	bool final(int i) const { return i >= M() - 1; }	// the head runs: a token comes of it
};

// What the request is (RequestShape): its prompt and how many tokens it generates, cut into steps (the prompt's in
// chunks: RequestSteps), and how many steps its prompt takes and its last step (M, last). The two are part of the
// request: the same for every node and for the whole request. A node learns them once, from the request or from a node
// that knows them (in a value handed on, in a snapshot); a sender that does not know them takes nothing away, and two
// who know must agree.
class RequestShape {
public:
	bool has_request() const { return has_request_; }
	const Request &request() const { return request_; }
	const std::vector<int32_t> &prompt() const { return request_.prompt; }
	int32_t M() const { return M_; }	// the prompt's steps (-1: not known)
	int32_t last() const { return last_; }	// the last step (-1: not known)
	// step i's position and tokens, and whether the head runs in it (a token comes of it): of the request's steps,
	// known with the request
	int32_t pos(int32_t i) const { return steps.pos(i); }
	int32_t T(int32_t i) const { return steps.T(i); }
	bool final(int32_t i) const { return steps.final(i); }

	// what a shape heard (M and last) is to the one known: learned now, the same (or nothing to learn: M < 1), or
	// not the same (WRONG: said by the caller)
	enum class Fit : uint8_t { learned, same, wrong };
	Fit shape_in(int32_t M, int32_t last);
	// The request came (its requester's, a coordinator's, or a node's), to be taken if it fits in n_ctx positions (0: any).
	// The first time, its steps are cut and its shape learned (fit: of the request's own, M and last); again, only the
	// tokens its sender has are of it (Request::tokens). Those tokens are handed back (tokens): set by the caller, from
	// step M - 1 on. The request kept has none (they are the node's: ValueStore)
	struct Taken {
		bool fits = true;		// else not taken ...
		bool first_too_long = false;	// ... the first time it came too long (said then)
		Fit fit = Fit::same;
		int32_t M = -1, last = -1;	// the request's own, the first time
		std::vector<int32_t> tokens;
	};
	Taken take(Request &&r, int n_ctx);

private:
	bool has_request_ = false;
	bool too_long = false;
	Request request_;
	RequestSteps steps;
	int32_t M_ = -1, last_ = -1;
};


}	// namespace protocol
