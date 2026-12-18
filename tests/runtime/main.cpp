// runtime-tests: the unit tests of the runtime's parts that need no model, on this host's loopback: fetching a shard
// from a shard server, the tables' rows from a node that holds them, a node's storage of checkpoints, the plan file,
// the CPU's turns, the device's core, the network and an endpoint's loop, the run's clock; and that what a node does
// as it loads a shard stops when it is asked to end (from a GGUF made here). This is their table, run in order; their
// files are under tests/, a file for each unit they test (tests/CMakeLists.txt).
//
//   runtime-tests        every test; a line per test, and "N failed" at the end (exit 1 if any)
#include "tests/runtime/harness.h"

// tests/runtime/node/fetch_test.cpp
void test_serves_what_it_holds();
void test_refuses_what_it_does_not_hold();
void test_paced();
void test_paced_together();
void test_served_in_turn();
void test_nobody_there();
void test_given_up_connecting();
void test_given_up();
void test_given_up_before_the_answer();
void test_source_dies();
void test_source_stops();
void test_shard_server_ends();
void test_load_stops();
void test_load_gathers_mapped();
// tests/runtime/node/rows_test.cpp
void test_rows_served();
void test_rows_next();
void test_rows_silent();
void test_rows_storage();
// tests/runtime/node/disk_storage_test.cpp
void test_checkpoint_read_before_written();
void test_incarnation_kept();
void test_checkpoint_dropped_or_put_again();
void test_checkpoint_bounded();
void test_checkpoint_written_before_the_end();
void test_checkpoint_at_rate();
void test_checkpoint_read_stops_at_the_end();
// tests/runtime/node/cpu_turns_test.cpp
void test_turns();
// tests/runtime/node/node_core_test.cpp
void test_core_gate();
void test_core_time();
void test_core_behind();
// tests/runtime/run_plan_test.cpp
void test_plan_pad();
void test_counts_line();
void test_plan_network();
// tests/runtime/net_test.cpp
void test_messages_in_order();
void test_port_closed();
void test_peer_starts_late();
void test_reset();
void test_budget();
void test_out_small();
void test_conns_out_capped();
void test_conns_in_capped();
void test_udp_bufs();
void test_in_budget();
// tests/runtime/endpoint_test.cpp
void test_link_paced();
void test_to_itself();
void test_wake_at();
void test_requester_address_carried();
void test_device_endpoints();
// tests/device/core_test.cpp
void test_core_timeline();
// tests/base/clock_test.cpp
void test_dilated_clock();

struct Test {
	const char *name;
	void (*f)();
};

int main()
{
	const Test tests[] = {
		{ "serves_what_it_holds", test_serves_what_it_holds },
		{ "refuses_what_it_does_not_hold", test_refuses_what_it_does_not_hold },
		{ "paced", test_paced },
		{ "paced_together", test_paced_together },
		{ "served_in_turn", test_served_in_turn },
		{ "nobody_there", test_nobody_there },
		{ "given_up_connecting", test_given_up_connecting },
		{ "given_up", test_given_up },
		{ "given_up_before_the_answer", test_given_up_before_the_answer },
		{ "source_dies", test_source_dies },
		{ "source_stops", test_source_stops },
		{ "rows_served", test_rows_served },
		{ "rows_next", test_rows_next },
		{ "rows_silent", test_rows_silent },
		{ "rows_storage", test_rows_storage },
		{ "checkpoint_read_before_written", test_checkpoint_read_before_written },
		{ "checkpoint_dropped_or_put_again", test_checkpoint_dropped_or_put_again },
		{ "incarnation_kept", test_incarnation_kept },
		{ "checkpoint_bounded", test_checkpoint_bounded },
		{ "checkpoint_written_before_the_end", test_checkpoint_written_before_the_end },
		{ "checkpoint_at_rate", test_checkpoint_at_rate },
		{ "checkpoint_read_stops_at_the_end", test_checkpoint_read_stops_at_the_end },
		{ "load_stops", test_load_stops },
		{ "load_gathers_mapped", test_load_gathers_mapped },
		{ "plan_pad", test_plan_pad },
		{ "plan_network", test_plan_network },
		{ "counts_line", test_counts_line },
				{ "turns", test_turns },
		{ "shard_server_ends", test_shard_server_ends },
		{ "messages_in_order", test_messages_in_order },
		{ "to_itself", test_to_itself },
		{ "core_timeline", test_core_timeline },
		{ "core_gate", test_core_gate },
		{ "core_time", test_core_time },
		{ "core_behind", test_core_behind },
		{ "link_paced", test_link_paced },
		{ "wake_at", test_wake_at },
		{ "dilated_clock", test_dilated_clock },
		{ "port_closed", test_port_closed },
		{ "peer_starts_late", test_peer_starts_late },
		{ "reset", test_reset },
		{ "budget", test_budget },
		{ "out_small", test_out_small },
		{ "conns_out_capped", test_conns_out_capped },
		{ "conns_in_capped", test_conns_in_capped },
		{ "udp_bufs", test_udp_bufs },
		{ "in_budget", test_in_budget },
		{ "requester_address_carried", test_requester_address_carried },
		{ "device_endpoints", test_device_endpoints },
	};
	for (const Test &t : tests) {
		const int before = failed;
		t.f();
		printf("%s %s\n", failed == before ? "ok    " : "FAILED", t.name);
	}
	printf("%d failed\n", failed);
	return failed ? 1 : 0;
}
