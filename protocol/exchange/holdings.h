// Where a value is on this node for one that asks it. A name is asked of one of three holdings: the run (its memory and
// its request's header), the stored weights and tables, or the logs and headers in storage. Of the run's and the
// logs': what can be given now, and what the storage holds to be read.
#pragma once
#include <cstdint>
#include <optional>

#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/exchange/reads.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/log.h"
#include "protocol/serving/run.h"
#include "protocol/serving/values.h"
#include "protocol/transport/datagram.h"

namespace protocol {

enum class Holding : uint8_t { weights, logs, run };
constexpr size_t holdings = 3;

// ---- the run's: the lane computes the name's request
// Its bytes, shared with the pieces that wait for the link up; of a slice it does not hold, cut of the whole it holds
Values::Bytes run_gives(const Lane &lane, const Headers &headers, const Name &n);

// ---- the logs' and headers', in storage. A slice of a part or a sum a log holds whole is held as the whole is: read
// whole, the slice cut of it and kept alive by it
Values::Bytes log_gives(const Reads &reads, const Graph &graph, const Name &n, Class of);
bool log_stores(const Logs &logs, const Headers &headers, const Name &n);

// A piece of n that came is this holding's to take, if it asked for it: the weights', of no request; the headers', the
// request itself or a token its storage's headers hold not; the run's, of the lane's request, held neither by the run
// nor by its header
bool takes(Holding h, const Name &n, const Lane &lane, const Headers &headers);

// The holding a name is asked of, for an ask of this class (none: nothing of it is here, nor will be). Of no request:
// the weights, if the name is of what a storage holds. Of a request: the run, if the lane computes it and can give the
// value now; else the logs and headers, if one holds it or it is read of them already; else the run, if the lane
// computes it
std::optional<Holding> holding_of(const Name &n, const Lane &lane, const Headers &headers, const Logs &logs, const Reads &log_reads);

}	// namespace protocol
