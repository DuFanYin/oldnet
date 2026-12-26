// What an endpoint lacks and asks for, name by name, and of that what is coming in pieces: the names wanted as they were
// last listed, each with where its ask stands (of whom, the window, when), and the pieces of each as they come, until a
// value is whole. It knows the names and the pieces, not why a name is wanted nor whom it is asked of: who owns one
// lists what it wants and says of whom each is asked.
#pragma once
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"
#include "protocol/base/names.h"
#include "protocol/transport/pieces.h"

namespace protocol {

struct Fetch;
struct Asked {
	int32_t to = -1;	// the node it asks
	uint64_t lacked_since = 0;	// when it began to lack it
	uint64_t lacked_stamp = 0;	// ... the node's last stamp then: what a node says after it heard a later one, it says after the name was lacked
	uint64_t probed_at = 0;	// ... last looked for it of other candidates, the ask waiting at a node that is to make it
	int32_t looked = -1;	// ... the last of them, of those asked in the value's turn
	int32_t from = -1;	// the node a piece of it last came of: it holds the value, whatever its record says ...
	Life from_life;		// ... in that life: started again since, it may hold nothing (its storage emptied)
	uint64_t said = 0;	// its ask waits at the node that is to make it (to): the stamp of the first datagram that named to that node every ask waiting at it, this one among them (0: none has)
	uint64_t late_at = 0;	// when it is late, waiting on what is to make it: a value made with it came, an answer's time before; a node that holds it was first seen, a poll period before (0: neither)
	uint32_t off = 0, len = 0;	// the window asked
	// What each of its candidates is to the name, as it was heard when that was made (Sources::whom): one is made anew
	// when what is heard of its node changed since (Peers::serial), all of them when what the lane is told,
	// the shard or the graph's tables did (Owner::asked_serial)
	struct Known {
		int32_t x;
		uint32_t serial;	// the node's serial then
		bool answers;		// it answers, and says of the lane (Evidence::answering_on)
		bool silent;		// it does not, and is not quiet
		std::pair<int, int32_t> gives;	// Sources::gives
		int maker;		// Sources::maker
	};
	std::vector<int32_t> xs;	// its candidates, as it was last looked at
	std::vector<Known> known;	// ... each (none: not kept, made each time)
	int32_t own = -1;		// its asker's counterpart then
	bool peer = false;		// ... and whether it was asked of its stage's nodes alone (Want::peer)
	uint64_t known_by = 0;		// the lane's asked_serial then (0: none kept)
	uint64_t at() const { return at_; }	// when last asked, or a piece last came (0: to be asked now)
	uint32_t place() const { return place_; }	// its name's place in the list of what is wanted (Fetch::listed)

private:
	friend struct Fetch;	// which keeps those asked by when, and each at its name's place
	uint64_t at_ = 0;
	uint32_t place_ = 0;
	std::list<Asked *>::iterator turn;	// its place in Fetch::by_when
};
// What it lacks: what it wants, each name asked for, and of that what is coming in pieces. What is wanted is listed
// when it is other than it was (list); a name is looked at when it is to be asked: at once, and again a while after
// it was last asked or a piece of it last came (due)
struct Fetch {
	std::map<Name, Assembly> coming;	// each of a name asked
	std::map<Name, Asked> asked;	// of each name listed (but one whose value came whole since: relist)
	std::vector<Name> listed;	// what is wanted, as it was last listed
	bool relist = true;		// a name listed is asked for no more: its value came whole. Listed again, it is asked anew
	// notes: it says of which names pieces began to come or come no more (noted), to an owner that takes the list
	// each time it settles
	explicit Fetch(bool notes = false) : notes(notes) {}
	Fetch(Fetch &&) = default;	// (by_when points into asked: moved, never copied)
	Fetch &operator=(Fetch &&) = default;
	bool notes;
	std::vector<Name> noted;
	// ... and of which names the ask began (Asked::lacked_since: Asking::ask) or is no more, whole or wanted no more
	std::vector<Name> lacked;
	void begins_lacking(Asked &a, const Name &n, uint64_t now, uint64_t stamp)
	{
		a.lacked_since = now;
		a.lacked_stamp = stamp;
		if (notes)
			lacked.push_back(n);
	}
	// What is wanted is these names: one wanted no more is asked no more, and its pieces go; one wanted anew is to be
	// asked now. Called when they are other than listed, or relist says so
	void list(std::vector<Name> names);
	// a is asked, or a piece of it came, at `at`, never earlier than any before (0: it is to be asked now)
	void asked_at(Asked &a, uint64_t at)
	{
		a.at_ = at;
		by_when.splice(at != 0 ? by_when.end() : by_when.begin(), by_when, a.turn);
	}
	// those to ask now, in the list's order: to be asked now, or last asked `again` ago or longer
	std::vector<Asked *> due(uint64_t now, uint64_t again) const;

private:
	std::list<Asked *> by_when;	// those asked: first those to be asked now, then by when each was last asked, the earliest first

public:
	Assembly &comes(const Name &n)	// the pieces of n as they come: begun if none came yet
	{
		const auto [it, first] = coming.try_emplace(n);
		if (first && notes)
			noted.push_back(n);
		return it->second;
	}
	template <class Gone> void comes_no_more(Gone &&gone)	// of the names `gone` says
	{
		std::erase_if(coming, [&](const auto &kv) {
			const bool goes = gone(kv);
			if (goes && notes)
				noted.push_back(kv.first);
			return goes;
		});
	}
	// a piece of a value it asked for, come of node `of` in that life of its: false, not one, or it came before; whole: the value, once every piece came.
	// A parity (Piece::parity) is the one piece missing of its run, as if that piece came; with none missing it is
	// nothing (false), with several it is kept (Assembly::parity). A window half come is asked on at once, the rest and
	// as much again; last_once: but not a value's last window, which has nothing past it to ask for
	// (Settings::last_window_once)
	bool take(const Piece &p, int32_t of, const Life &life, uint64_t now, std::optional<std::vector<char>> &whole, bool last_once);
	uint64_t held_bytes() const;
	std::string waits(uint64_t now) const;	// what it asks and of whom, and the pieces missing of what comes: on a line
};

}	// namespace protocol
