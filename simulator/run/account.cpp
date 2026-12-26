#include "simulator/run/account.h"

#include <algorithm>
#include <format>
#include <print>

#include "protocol/transport/datagram.h"

using namespace protocol;

namespace simulator {

// --account: where a request's time goes, on the steps that ended last on each stage (StepAccount::StepTimes; with one node
// a shard those are the steps every other waits for). A decode step is a chain: stage 0 goes on from the token of the
// step before, each stage from the stage before. Of a step on a stage, in order: from the end of what it goes on from
// to its being asked of the compute side (what the stage before hands on, or the token, known, queued, carried and
// flown); its wait for the handoff's sum; then, in the step, its waits at its own all-reduces (the head's too) and the
// rest, computing or waiting for the core (the model's own time of it said beside: the profile's). The prompt's steps
// overlap from stage to stage, so they are said one step on one stage at a time, with how often a step leaves the last
// stage
void Account::attach(SimulatedCluster &sim, const SimulateOptions &o)
{
	sim.env.step_account = &steps;
	const uint32_t group = sim.env.model.group;
	sent.node = o.account_node;
	sent.node_from = s_ns(o.account_from);
	sent.node_to = s_ns(o.account_to);
	sent.where.emplace(sim.env.graph);
	for (int32_t x = 0; x < sim.env.layout.N; x++)
		sent.on.push_back(sim.env.layout.home(x));
	sim.net.on_send = [&sent = sent, &sim = sim, group](int from, int to, const std::vector<char> &bytes) {
		const auto node = [&](int32_t x) { return sim.env.layout.is_node(x) && sim.alive(x) ? sim.nodes[(size_t)x].machine.node.get() : nullptr; };
		if (const protocol::Node *f = node(from))
			if (const int32_t q = f->role() ? -1 : f->shard(); q != sent.on[(size_t)from]) {
				sent.on[(size_t)from] = q;
				sent.where->said(from, q, {}, {});
			}
		const size_t most = (size_t)std::max(from, to) + 1;
		if (sent.of.size() < most)
			sent.of.resize(most);
		sent.to[(uint64_t)(uint32_t)from << 32 | (uint32_t)to] += bytes.size();
		protocol::Datagram d;
		if (protocol::Piece p; protocol::decode_bulk(bytes, group, p))
			d.piece = std::move(p);	// (a datagram of a piece alone: counted as one that carries it and nothing else)
		else if (!protocol::decode(bytes, group, d)) {
			sent.unread++;
			return;
		}
		Sent::Of &a = sent.of[(size_t)from], &b = sent.of[(size_t)to];
		a.datagrams++;
		b.got++;
		a.asking += d.asking;
		b.got_asking += d.asking;
		a.with_asks += !d.asks.empty();
		b.got_with_asks += !d.asks.empty();
		for (const protocol::Ask &k : d.asks) {
			a.asks[(size_t)k.name.kind % 9]++;
			b.got_asks[(size_t)k.name.kind % 9]++;
		}
		if (const uint64_t now = sim.env.queue.now; (from == sent.node || to == sent.node) && now >= sent.node_from && now < sent.node_to) {
			const bool out = from == sent.node;
			const int peer = out ? to : from;
			if (d.asking || !d.asks.empty()) {
				std::string l = std::format("{} {}{}:", out ? "to" : "from", peer, d.asking ? " asking" : "");
				for (const protocol::Ask &k : d.asks)
					l += std::format(" {}[{}+{}]", k.name.str(), k.off, k.len);
				sent.node_asks.push_back({ now, l });
			}
			if (d.piece) {
				Sent::Pieces &r = sent.node_pieces[{ out, peer, d.piece->name }];
				if (!r.n)
					r.first = now;
				r.last = now;
				r.n++;
				r.bytes += d.piece->bytes.size();
			}
		}
		if (!d.piece)
			return;
		a.with_piece++;
		const protocol::Name &n = d.piece->name;
		const protocol::Node *t = node(to);
		if (t)
			for (const int32_t q : { t->shard(), sent.where->made_for(n, t->shard()) })
				for (const int32_t x : sent.where->nodes_on(q))
					sent.where->gone(x, !node(x));
		const bool paired = t && !t->role() && t->shard() >= 0 && sent.where->counterpart(n, t->shard(), to) == from;
		using protocol::Kind;
		const Sent::Class c = n.kind == Kind::part ? (paired ? Sent::part_paired : Sent::part_other)
				      : n.kind == Kind::sum ? (n.slice < 0 ? Sent::sum_whole : paired ? Sent::slice_paired : Sent::slice_other)
				      : n.kind == Kind::handed ? (paired ? Sent::handed_paired : Sent::handed_other) : Sent::rest;
		a.bytes[(size_t)c] += d.piece->bytes.size();
	};
}

void Account::print(const SimulatedCluster &sim) const
{
	const SimulationEnvironment &w = sim.env;
	if (sent.node >= 0) {	// the one node's datagrams, in the order they began
		std::vector<std::pair<uint64_t, std::string>> lines = sent.node_asks;
		for (const auto &[k, r] : sent.node_pieces)
			lines.push_back({ r.first, std::format("{} {}: pieces of {} until {:.3f}, {} of them, {} bytes", std::get<0>(k) ? "to" : "from",
								std::get<1>(k), std::get<2>(k).str(), (double)r.last / 1e9, r.n, r.bytes) });
		std::stable_sort(lines.begin(), lines.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
		for (const auto &[t, l] : lines)
			std::println("account: {:.3f} node {} {}", (double)t / 1e9, sent.node, l);
	}
	const size_t G = (size_t)w.layout.G;
	for (const auto &[k, ref] : w.refs) {
		const Requester *q = sim.requester_of(k);
		const int32_t M = ref.steps.M();
		auto of = [&](int32_t i) -> const std::vector<StepAccount::StepTimes> * {
			const auto it = w.step_account->steps.find({ k, i });
			if (it == w.step_account->steps.end() || it->second.size() != G)
				return nullptr;
			for (const StepAccount::StepTimes &t : it->second)
				if (!t.ended)
					return nullptr;
			return &it->second;
		};
		struct Sum {
			double n = 0, between = 0, in = 0, waits = 0, n_waits = 0, rest = 0, model = 0;
			void add(const StepAccount::StepTimes &t, double from, double model_ms)
			{
				n++;
				between += ((double)t.asked - from) / 1e9;
				in += (double)t.waited_in / 1e9;
				waits += (double)t.waited / 1e9;
				n_waits += t.waits;
				rest += (double)(t.ended - t.asked - t.waited_in - t.waited) / 1e9;
				model += model_ms / 1e3;
			}
		};
		auto model_ms = [&](size_t g, int32_t i) { return w.config.model.ms_of((int)g, ref.steps.T(i)); };
		Sum d;
		double tokens = 0, period = 0, longest = 0;
		int32_t longest_at = -1;
		std::string each;
		for (int32_t i = M; i <= ref.last(); i++) {
			const std::vector<StepAccount::StepTimes> *a = of(i), *b = of(i - 1);
			if (!a || !b)
				continue;
			tokens++;
			period += (double)((*a)[G - 1].ended - (*b)[G - 1].ended) / 1e9;
			const double took = (double)((*a)[G - 1].ended - (*b)[G - 1].ended) / 1e9;
			each += std::format(" {}:{:.2f}", i, took);
			if (took > longest) {
				longest = took;
				longest_at = i;
			}
			for (size_t g = 0; g < G; g++)
				d.add((*a)[g], (double)(g ? (*a)[g - 1].ended : (*b)[G - 1].ended), model_ms(g, i));
		}
		if (tokens > 0)
			std::println("account: request {}, a decode step on average of {:.0f}: {:.3f} s from the step before's end to its own, through {} "
				     "stages; from one stage's end to the next's step asked {:.3f} s; waiting for the handoff's sum {:.3f} s; at its "
				     "own all-reduces {:.3f} s ({:.0f} of them); the rest of its steps, computing or waiting for the core, {:.3f} s "
				     "(the model's own {:.3f} s)",
				     k, tokens, period / tokens, G, d.between / tokens, d.in / tokens, d.waits / tokens, d.n_waits / tokens, d.rest / tokens,
				     d.model / tokens);
		if (tokens > 0)		// ... and each of them (step:seconds): where a pause is
			std::println("account: request {}, each decode step, s from the step before's end to its own:{}", k, each);
		if (longest_at >= 0) {	// ... and the longest of them, a stage at a time, the steps beside it too (a wait shows where it began)
			for (int32_t i = longest_at - 1; i <= longest_at + 1; i++) {
				const std::vector<StepAccount::StepTimes> *a = of(i), *b = of(i - 1);
				if (!a || !b)
					continue;
				std::string by;
				for (size_t g = 0; g < G; g++) {
					const StepAccount::StepTimes &t = (*a)[g];
					const double from = (double)(g ? (*a)[g - 1].ended : (*b)[G - 1].ended);
					by += std::format("; stage {}: asked {:.3f} s after what it goes on from, at {:.3f}, the handoff's sum {:.3f}, its all-reduces {:.3f}, "
							  "the rest {:.3f}, ended at {:.3f}",
							  g, ((double)t.asked - from) / 1e9, (double)t.asked / 1e9, (double)t.waited_in / 1e9, (double)t.waited / 1e9,
							  (double)(t.ended - t.asked - t.waited_in - t.waited) / 1e9, (double)t.ended / 1e9);
				}
				std::println("account: request {}, step {}{}{}", k, i, i == longest_at ? " (the longest)" : "", by);
			}
		}
		// the prompt's steps, and the first decode step's way to the first token
		Sum p;
		for (int32_t i = 0; i < M; i++)
			if (const std::vector<StepAccount::StepTimes> *a = of(i))
				for (size_t g = 0; g < G; g++)	// from: the later of what it goes on from, the stage before's step and its own stage's step before
					p.add((*a)[g], (double)std::max(g ? (*a)[g - 1].ended : (q ? q->started() : 0),
									i > 0 && of(i - 1) ? (*of(i - 1))[g].ended : 0), model_ms(g, i));
		const std::vector<StepAccount::StepTimes> *first = of(0), *last = of(M - 1);
		if (p.n > 0 && first && last && q)
			std::println("account: request {}, the prompt's {} steps: the first leaves the last stage {:.3f} s after the request began, the "
				     "last {:.3f} s; a step on a stage on average: asked {:.3f} s after what it goes on from (the stage before's "
				     "step, or its own stage's step before, the later); waiting for the handoff's sum {:.3f} s; at its own all-reduces "
				     "{:.3f} s ({:.1f} of them); the rest {:.3f} s (the model's own {:.3f} s)",
				     k, M, (double)((*first)[G - 1].ended - q->started()) / 1e9, (double)((*last)[G - 1].ended - q->started()) / 1e9,
				     p.between / p.n, p.in / p.n, p.waits / p.n, p.n_waits / p.n, p.rest / p.n, p.model / p.n);
		// ... each of them, when it ends on the first stage and on the last: a pipeline held up shows where
		{
			std::string each;
			for (int32_t i = 0; i < M; i++)
				if (const std::vector<StepAccount::StepTimes> *a = of(i))
					each += std::format(" {}:{:.2f}/{:.2f}", i, (double)(*a)[0].ended / 1e9, (double)(*a)[G - 1].ended / 1e9);
			if (!each.empty())
				std::println("account: request {}, each of the prompt's steps, s when it ends on the first stage / on the last:{}", k, each);
		}
		// ... a stage at a time: a pipeline goes at the pace of its slowest
		std::string stages;
		for (size_t g = 0; g < G && M > 1; g++) {
			Sum at;
			for (int32_t i = 1; i < M; i++)
				if (const std::vector<StepAccount::StepTimes> *a = of(i), *b = of(i - 1); a && b)
					at.add((*a)[g], (double)std::max(g ? (*a)[g - 1].ended : 0, (*b)[g].ended), model_ms(g, i));
			if (at.n > 0)
				stages += std::format("; {}: {:.3f} + {:.3f} + {:.3f} + {:.3f}", g, at.between / at.n, at.in / at.n, at.waits / at.n, at.rest / at.n);
		}
		if (!stages.empty())
			std::println("account: request {}, the prompt's steps after the first on each stage, s on average (asked after what it goes on "
				     "from + waiting for the handoff's sum + at its all-reduces + the rest){}", k, stages);
	}
	// the links up, a stage at a time (a node by the shard it is on at the end; those on none together): what share of the
	// run each carried what it sent
	const double run_ns = (double)std::max<uint64_t>(w.queue.now, 1);
	auto busy = [&](int x) { return (size_t)x < sim.net.up_busy.size() ? (double)sim.net.up_busy[(size_t)x] / run_ns : 0; };
	auto stage_of = [&](int x) {
		const protocol::Node *n = sim.nodes[(size_t)x].machine.node.get();
		return n && !n->role() && n->shard() >= 0 ? w.layout.stage(n->shard()) : -1;
	};
	std::string links;
	for (int g = -1; g < (int)G; g++) {
		double sum = 0, most = 0;
		int n = 0, at = -1;
		for (int x = 0; x < w.layout.N; x++)
			if (stage_of(x) == g) {
				n++;
				sum += busy(x);
				if (at < 0 || busy(x) > most) {
					most = busy(x);
					at = x;
				}
			}
		if (n > 0)
			links += std::format("; {}: {:.1f}%, node {} {:.1f}%", g < 0 ? std::string("on no shard") : std::to_string(g), 100 * sum / n, at, 100 * most);
	}
	std::println("account: the links up by stage, busy of the run on average and the busiest node's{}", links);
	// ... and the pieces sent, by what they are: a model of a step's time knows no number of nodes a shard holds while each
	// value is taken of the asker's counterpart, so that each link up carries its own pairing's alone
	const double mib = 1024.0 * 1024.0;
	{
		std::array<double, Sent::classes> all{};
		std::vector<double> off(G), every(G);
		for (int x = 0; x < w.layout.N && (size_t)x < sent.of.size(); x++)
			for (int c = 0; c < Sent::classes; c++) {
				const double b = (double)sent.of[(size_t)x].bytes[(size_t)c];
				all[(size_t)c] += b;
				if (stage_of(x) >= 0) {
					every[(size_t)stage_of(x)] += b;
					if (Sent::off_pairing(c))
						off[(size_t)stage_of(x)] += b;
				}
			}
		std::string by, stages;
		for (int c = 0; c < Sent::classes; c++)
			by += std::format("{}{} {:.0f}", c ? ", " : "", Sent::class_names[c], all[(size_t)c] / mib);
		for (size_t g = 0; g < G; g++)
			stages += std::format("; {}: {:.0f} of {:.0f}", g, off[g] / mib, every[g] / mib);
		std::println("account: the pieces the nodes sent, MiB: {} ({} datagrams not read); of another than the counterpart or a sum whole, by the "
			     "sender's stage{}", by, sent.unread, stages);
	}
	// ... the three busiest, and those on no shard (a coordinator): whom each sent to, and what
	std::vector<int> by_busy((size_t)w.layout.N);
	for (int x = 0; x < w.layout.N; x++)
		by_busy[(size_t)x] = x;
	std::stable_sort(by_busy.begin(), by_busy.end(), [&](int a, int b) { return busy(a) > busy(b); });
	std::vector<int> shown(by_busy.begin(), by_busy.begin() + (ptrdiff_t)std::min<size_t>(3, by_busy.size()));
	for (int x = 0; x < w.layout.N; x++)
		if (stage_of(x) < 0 && std::find(shown.begin(), shown.end(), x) == shown.end())
			shown.push_back(x);
	for (const int x : shown) {
		const int g = stage_of(x);
		const protocol::Node *n = sim.nodes[(size_t)x].machine.node.get();
		double all = 0, own_shard = 0, own_stage = 0, after = 0, before = 0, rest = 0;
		int to_n = 0;
		for (const auto &[key, bytes] : sent.to) {
			if ((int)(key >> 32) != x)
				continue;
			const int to = (int)(uint32_t)key, tg = w.layout.is_node(to) ? stage_of(to) : -1;
			const protocol::Node *t = w.layout.is_node(to) ? sim.nodes[(size_t)to].machine.node.get() : nullptr;
			all += (double)bytes;
			to_n++;
			(g >= 0 && tg == g && t->shard() == n->shard() ? own_shard : tg < 0 || g < 0 ? rest : tg == g ? own_stage : tg == g + 1 ? after : tg == g - 1 ? before : rest) += (double)bytes;
		}
		const Sent::Of none, &of = (size_t)x < sent.of.size() ? sent.of[(size_t)x] : none;
		std::string pieces, asks, got;
		for (int c = 0; c < Sent::classes; c++)
			if (of.bytes[(size_t)c])
				pieces += std::format("{}{} {:.1f}", pieces.empty() ? "" : ", ", Sent::class_names[c], (double)of.bytes[(size_t)c] / mib);
		for (size_t k = 1; k < 9; k++) {
			if (of.asks[k])
				asks += std::format(", {} {}", Sent::kind_names[k], of.asks[k]);
			if (of.got_asks[k])
				got += std::format(", {} {}", Sent::kind_names[k], of.got_asks[k]);
		}
		const double s = run_ns / 1e9;
		std::println("account: node {} ({}), its link up busy {:.1f}% of the run: {:.1f} MiB sent to {} others: {:.1f} to its shard's, {:.1f} to "
			     "its stage's other, {:.1f} to the stage after's, {:.1f} to the stage before's, {:.1f} to the rest; its pieces, MiB: {}; "
			     "{} datagrams sent ({:.0f} a second): {} with a piece, {} asking, {} with asks{}; {} sent to it ({:.0f} a second): {} asking, "
			     "{} with asks{}; pieces taken {}, of them not used {}; its core at the protocol's and the kernel's work {:.1f}% of the "
			     "run, {} inputs waited for it, {:.1f} ms on average, {:.1f} at the most",
			     x, g < 0 ? std::string("on no shard") : std::format("shard {} of stage {}", n->shard(), g), 100 * busy(x), all / mib, to_n,
			     own_shard / mib, own_stage / mib, after / mib, before / mib, rest / mib, pieces.empty() ? "none" : pieces, of.datagrams,
			     (double)of.datagrams / s, of.with_piece, of.asking, of.with_asks, asks, of.got, (double)of.got / s, of.got_asking, of.got_with_asks,
			     got, n ? n->counts().pieces_in : 0, n ? n->counts().pieces_unused : 0,
			     100 * (double)sim.nodes[(size_t)x].machine.core_charged / run_ns, sim.nodes[(size_t)x].machine.waited_n,
			     sim.nodes[(size_t)x].machine.waited_n ? (double)sim.nodes[(size_t)x].machine.waited_ns / (double)sim.nodes[(size_t)x].machine.waited_n / 1e6 : 0,
			     (double)sim.nodes[(size_t)x].machine.waited_most / 1e6);
	}
}

}	// namespace simulator
