// What the planning's tests share: a made-up model's data and the speeds its times are reckoned by.
#pragma once
#include "planning/model_data.h"
#include "planning/speeds.h"

// made-up data of L layers of two nodes a stage (MiB-ish numbers, some alike so that divisions tie), the PLE layer 1 (an
// all-reduce more than the rest's two, each about 3 ms on the network below), a memory that reads a byte a ms, so that a
// stage's reads weigh in its pace as its all-reduces do; a node's rows of the head, the head's mix heavy to hold and light to read; each
// layer's graphs (one shape of one count of QSA blocks), a chunk's rest growing with its layer, so that a stage's grow
// with its layers
inline planning::ModelData made_up(int L, unsigned seed)
{
	planning::ModelData c;
	c.P = 2;
	c.layer.resize(L);
	for (int il = 0; il < L; il++) {
		seed = seed * 1103515245u + 12345u;
		planning::ModelData::Item &p = c.layer[il];
		p.held = 10 + (seed >> 16) % 4 * 5;
		p.read = p.held / 2 + (seed >> 20) % 3;
		p.kv_cache = (seed >> 24) % 2;
		p.load_read = (seed >> 26) % 3;
		p.allreduces.assign(il == 1 ? 3 : 2, planning::ModelData::Allreduce{ 0, 4 });
	}
	c.tokens = 2;
	c.graph_meta = 11;
	c.head_rows.held = 4;
	c.head_rows.read = 4;
	c.head_mix.held = 22;
	c.head_mix.read = 6;
	c.ple_layers = { 1 };
	c.embd_table = 100;
	c.ple_table = 1000;
	// a chunk's (k 0) and a decode step's (1): layer il's opening graph as a stage's first, as another, its rest; the
	// last graph without and with the head (each one graph: kept, in the scratch)
	planning::GraphTable t;
	t.carry = 1;
	for (int k = 0; k < 2; k++) {
		planning::StepGraphs sg;
		sg.layer.resize(L);
		for (int il = 0; il < L; il++) {
			sg.layer[il].open_first.graph(k ? 2 : 5, k ? 1 : 3);
			sg.layer[il].open_inner.graph(k ? 1 : 4, k ? 1 : 2);
			sg.layer[il].rest.graph(k ? 3 : 6 + il, k ? 2 : 4 + il);
		}
		sg.last[0].graph(k ? 1 : 2, 1);
		sg.last[1].graph(k ? 2 : 3, 1);
		t.split[k] = { { sg } };
	}
	c.graphs = { t };
	return c;
}

// a network whose trip is 3 ms, and a memory that reads a byte a ms
inline planning::Speeds slow()
{
	planning::Speeds v;
	v.net.delay_ms = 3;
	v.gbs = 1e-6;
	return v;
}
