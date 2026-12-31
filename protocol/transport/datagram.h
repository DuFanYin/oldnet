// The protocol's two kinds of datagram, their wire format and their sizes.
//
// A general datagram always carries its sender's stamp, echo and records, and may carry asks and answers. A piece
// datagram carries one piece of a value and nothing else. There are no sessions, sequence numbers or acknowledgements:
// a node asks again for a value it still lacks, and stores a value that arrives twice once.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/network.h"
#include "protocol/base/allreduce_load.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

// Asks for bytes [offset, offset + length) of a value. Length 0 asks for one window from offset on
// (Timing::window_bytes).
struct Ask {
	ValueName name;
	// length is below 2^28: on the wire its top bits carry the three fields below.
	uint32_t offset = 0, length = 0;
	// The receiver serves the ask only if it holds the value, in memory or in storage. It neither keeps the ask nor
	// produces the value for it. So a node can look for a finished copy while its other ask stays with the
	// producer.
	bool only_if_held = false;
	Priority priority = Priority::step;
	// The asker takes these bytes as lost on the way. They are sent again, however recently they left.
	bool is_for_lost_bytes = false;
	bool operator==(const Ask &) const = default;
};

// What a node says about a value it was asked for, in the datagram that answers the ask. The asker decides by it whom
// to ask next: it stays with a holder that sends pieces or whose bytes_ahead shrinks from one answer to the next.
struct Answer {
	// What the node says of the value, from the least to the most that the asker gets by it. In the last three it
	// holds the value, in memory or in storage, or produces it on demand for this ask.
	enum class Kind : uint8_t {
		not_held,  // the answer means only that the ask was heard
		ask_kept,  // it does not hold the value, keeps the ask, and will send the value once it has it
		// It keeps as many asks as it can, and nothing is kept, read or sent for this one. How many bytes are
		// ahead would not tell the asker that none of them makes way for it.
		no_place,
		// A value that is still being read from storage or produced on demand, this one or one before it,
		// leaves next. Such an answer is not compared with others.
		preparing,
		sending,  // bytes_ahead leave its uplink before the value
	};
	ValueName name;
	Kind kind = Kind::not_held;
	// Only if sending: the bytes of the ask's priority that leave its uplink first, max_bytes_ahead at most.
	uint32_t bytes_ahead = 0;
	bool is_held() const { return kind >= Kind::no_place; }
	bool is_ask_kept() const { return kind == Kind::ask_kept; }
	bool has_no_place() const { return kind == Kind::no_place; }
	bool is_preparing() const { return kind == Kind::preparing; }
	bool operator==(const Answer &) const = default;
};

// The most that Answer::bytes_ahead says: the wire uses the four values above it as codes.
constexpr uint32_t max_bytes_ahead = UINT32_MAX - 4;

// Repeats in one word all the asks that the sender left with the receiver and that the receiver confirmed keeping
// (Answer::Kind::ask_kept): their count and the xor of their names' digests (name_digest). If the receiver keeps the
// same ones for the sender, each of them counts as repeated. If not, nothing changes, and the sender repeats its asks
// one by one.
struct KeptAskRefresh {
	uint16_t count = 0;
	uint32_t digest = 0;
	bool operator==(const KeptAskRefresh &) const = default;
	struct Answer {
		// whether the count and the digest were equal
		bool matches = false;
		// the digest of the refresh being answered
		uint32_t refresh_digest = 0;
		bool operator==(const Answer &) const = default;
	};
};
uint32_t name_digest(const ValueName &name);

// Bytes [offset, offset + bytes.size()) of a value of total_bytes bytes.
//
// With parity_count n > 0 it is a parity instead: the xor of the value's n pieces from offset on. It is as long as the
// first of them, and a shorter last piece counts as padded with zeros. Any one of the n pieces is the xor of the parity
// and the others.
struct Piece {
	ValueName name;
	uint32_t offset = 0, total_bytes = 0;
	std::vector<char> bytes;
	uint8_t parity_count = 0;
	bool operator==(const Piece &) const = default;
};

// Identifies one process of an endpoint. number: a node's goes up by one at each start and is kept in its storage; a
// requester's is 0. nonce: a random number, which keeps two processes apart even if a wiped storage gives out a number
// again.
struct Incarnation {
	uint32_t number = 0, nonce = 0;
	auto operator<=>(const Incarnation &) const = default;
};

// The sender's incarnation and a reading of its clock. A device's clock may go back when the device restarts, but a
// node's stamps never do, because they are ordered by incarnation first. An echo is a time on the receiver's clock only
// if it carries the receiver's own incarnation.
struct Stamp {
	Incarnation incarnation;
	Time time;  // no_time: none
	auto operator<=>(const Stamp &) const = default;
};

// One node's entry in the roster: where the node is and what it holds, as the node itself said. Of two entries for a
// node, the one with the later (incarnation, version) wins.
struct RosterEntry {
	int32_t node = no_node;
	Incarnation incarnation;
	uint32_t version = 0;      // goes up, within an incarnation, when a field below changes
	int32_t shard = no_shard;  // the shard it is on (no_shard: none)
	StorageDiff storage_diff;  // how its storage differs from the layout
	// Shards that the node has left and still holds a request's values from, ascending: max_former_shards at most,
	// and not the shard it is on or its home shard, whose askers reach it anyway. If no other node has the values
	// from one that is left out, they are computed again.
	std::vector<int32_t> former_shards;
	bool is_later_than(const RosterEntry &other) const
	{
		return incarnation != other.incarnation ? incarnation > other.incarnation : version > other.version;
	}
	bool operator==(const RosterEntry &) const = default;
};
// an entry's size in a datagram
size_t roster_entry_bytes(const RosterEntry &entry);
// the most entries in one datagram, which counts them in one byte
constexpr size_t max_roster_entries = 255;
constexpr size_t max_former_shards = 12;
// The digest of an entry's encoded bytes. A roster's digest is the xor of its entries' digests.
uint64_t roster_entry_digest(const RosterEntry &entry);

// What the sender says of its lane: the request the lane computes (none: it computes none) and how far it is. A
// requester sends this about its own request: that it has the request, and how many tokens it has.
struct NamedLaneRecord {
	RequestId request;
	LaneRecord record;
	// Of the stage that the receiver is on, where the sender is on another and has a step of its log (nullopt: not
	// so). Whoever has a log can give it, wherever it is and however the log came: this says that it has.
	std::optional<OtherStageLog> receiver_stage_log = {};
	bool operator==(const NamedLaneRecord &) const = default;
};

constexpr uint16_t max_read_past_echo_ms = UINT16_MAX;
constexpr size_t max_request_reports = 3;  // the most requests one datagram reports on

struct Datagram {
	// As the datagram names it. A node goes by DatagramInput::sender, which the network gives.
	int32_t sender = no_node;
	Stamp stamp;
	Stamp echo;  // the receiver's stamp that the sender last heard (time no_time: none)
	// ms: the sender has also read what reached it up to this long after the datagram with that stamp did. A longer
	// time is given as max_read_past_echo_ms: it says less than is so, never more.
	uint16_t read_past_echo_ms = 0;
	NodeRecord node_record;  // set by a node only
	NamedLaneRecord lane;
	// The requests reported on, each once. A node reports on up to max_request_reports to another node, and to a
	// requester only on that requester's (RequestReporter::make_reports). A requester reports on its own.
	std::vector<RequestReport> request_reports;
	// One more than the highest request number the sender knows: the lowest number a requester may take next. It is
	// sent even if request_reports is empty. 0, to a requester: the node has not heard another node yet and cannot
	// tell.
	uint32_t lowest_free_request_number = 0;
	uint64_t roster_digest = 0;  // the digest of the sender's roster
	// entries the receiver may lack, as many as fit (Roster::entries_to_send)
	std::vector<RosterEntry> roster_entries;
	bool wants_answer = false;   // the receiver answers with at least one datagram
	bool starts_gossip = false;  // opens a gossip: the answer carries liveness_ages
	// How long ago each node was last known alive, as the sender has it when it sends: one byte per node from
	// first_age_node on, in units of age_unit, rounded up. age_unknown: not known, or longer than a byte can say.
	// The answer to a gossip carries it, and so does the reply to that answer, each in as many datagrams as it
	// takes.
	uint16_t first_age_node = 0;
	std::vector<uint8_t> liveness_ages;
	std::vector<Ask> asks;
	std::vector<Answer> answers;  // to the asks of the datagram being answered
	// repeats the asks that the receiver keeps for the sender
	std::optional<KeptAskRefresh> kept_ask_refresh;
	// the answer to the receiver's own kept_ask_refresh
	std::optional<KeptAskRefresh::Answer> kept_ask_refresh_answer;
	bool operator==(const Datagram &) const = default;
};

// Until when the datagram's sender has read what the receiver sent it, on the receiver's clock (no_time: it has heard
// nothing of this process). Of what left later, the sender cannot say whether it was lost: it is on its way, or waits
// there to be read.
inline Time read_through(const Datagram &datagram)
{
	return datagram.echo.time.is_set() ? datagram.echo.time + Duration::from_ms(datagram.read_past_echo_ms)
					   : no_time;
}

// The most bytes in a datagram: the smallest MTU minus the IP and UDP headers.
constexpr size_t max_datagram_bytes = device::min_mtu - device::ip_udp_header_bytes;
// the unit of Datagram::liveness_ages
constexpr Duration age_unit = Duration::from_ns(25'000'000);
constexpr uint8_t age_unknown = 255;
// The most nodes in one datagram's liveness_ages, and the bytes that go with them (first_age_node and its count).
constexpr size_t max_age_nodes = piece_bytes, age_header_bytes = 4;
// The largest header a datagram may have if asks follow it: a piece's worth of bytes is left for them.
constexpr size_t max_header_bytes = max_datagram_bytes - piece_bytes;
// The length of the piece at `offset` (0: past the value's end).
constexpr uint32_t piece_length(uint32_t total, uint32_t offset)
{
	return std::min(piece_bytes, total - std::min(offset, total));
}

// The group's identity: a digest of everything its nodes must agree on and of the wire format's version. Every datagram
// begins with it, or a piece with one derived from it. A node drops bytes that begin otherwise, so a node of another
// group looks failed to it.
uint32_t make_group_id(const Layout &layout, const GroupConfig &group_config, const Timing &timing);

std::vector<char> encode(const Datagram &datagram, uint32_t group_id);
// nullopt: not a general datagram of this group, or its bytes are not well-formed
std::optional<Datagram> decode(const std::vector<char> &bytes, uint32_t group_id);
// Whether what a datagram says exists in the layout: the names it asks for or answers about (Graph::is_valid_name), and
// the shards of its node record and of each roster entry. A node drops a datagram that fails this. The node numbers of
// the entries, the lane record and the request reports are not looked at.
bool has_valid_names_and_shards(const Layout &layout, const Graph &graph, const Datagram &datagram);
// as encoded
size_t datagram_bytes(const Datagram &datagram);
// The encoded sizes of a name, an ask, an answer (if there are any, their count takes one more byte), a refresh of the
// kept asks and the answer to one.
constexpr size_t name_bytes = 20;
constexpr size_t ask_bytes = name_bytes + 8;
constexpr size_t answer_bytes = name_bytes + 4;
constexpr size_t refresh_bytes = 6;
constexpr size_t refresh_answer_bytes = 5;

// The bytes that this many answers take in a datagram. The answer to a refresh takes refresh_answer_bytes more.
size_t answers_bytes(size_t answer_count);
// Adds the refresh answer and the answers to a datagram that has everything else. The last answers are dropped if they
// do not all fit.
void add_answers(
	Datagram &datagram, std::vector<Answer> &&answers, const std::optional<KeptAskRefresh::Answer> &refresh_answer);

// A piece travels in a datagram of its own, with no stamp, echo or record: a value is the same whoever sends it, and
// receiving a piece does not count as hearing from its sender.
//
// The format: the piece identity, which no general datagram begins with; the sender; the value's name; the piece's
// offset, the value's total bytes and the parity count; then the piece's bytes, to the end.
constexpr size_t piece_header_bytes = 4 + 4 + name_bytes + 9;
static_assert(piece_header_bytes + piece_bytes <= max_datagram_bytes);
std::vector<char> encode_piece(const Piece &piece, int32_t sender, uint32_t group_id);
struct ReceivedPiece {
	Piece piece;
	int32_t sender = no_node;  // as the datagram names it
};
// nullopt: not a piece datagram of this group, or the piece passes the value's end
std::optional<ReceivedPiece> decode_piece(const std::vector<char> &bytes, uint32_t group_id);
// The kind of the value a piece datagram carries (nullopt: not a piece datagram). The simulator counts traffic by it.
std::optional<ValueKind> find_piece_kind(const std::vector<char> &bytes, uint32_t group_id);

// Encoded sizes of the header's parts. min_header_bytes: what every datagram carries besides the lane record.
// lane_record_bytes: the lane record with its request. other_stage_log_bytes: what it says of one, if it does.
constexpr size_t min_header_bytes = 57, lane_record_bytes = 29, other_stage_log_bytes = 6;
// the count of the request reports with lowest_free_request_number; one report
constexpr size_t report_header_bytes = 5, request_report_bytes = 12;
// NodeRecord::storage_diff takes no bytes if the storage is as the layout has it. Otherwise it is missing_weights, the
// byte count of extra_weights, missing_tables if nonzero, and extra_weights itself.
constexpr size_t storage_diff_bytes = 4 + 1, missing_tables_bytes = 4;
size_t encoded_diff_bytes(const StorageDiff &storage_diff);

// The largest header without asks and roster entries leaves room for a piece's worth of asks, and, in a datagram
// without asks, for the most liveness ages.
constexpr size_t max_fixed_header_bytes = min_header_bytes + lane_record_bytes + other_stage_log_bytes +
	report_header_bytes + request_report_bytes * max_request_reports + storage_diff_bytes + missing_tables_bytes +
	max_shards / 8;
static_assert(max_fixed_header_bytes <= max_header_bytes &&
	max_fixed_header_bytes + age_header_bytes + max_age_nodes <= max_datagram_bytes);

}  // namespace protocol
