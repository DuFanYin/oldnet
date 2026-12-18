// protocol-tests: each rule of the protocol on given messages and records (a node's, a client's, a device's clients',
// a requester's), what the actors share (the messages, a value's roles, a request's steps, the settings, the relay),
// and the layout. What needs nodes exchanging messages is the simulation's (simulate --suite, --random). A CHECK that
// fails is said at once and the tests run on; at the end how many failed, and exit 1 if any did.
//
// The tests are under tests/protocol/ (and tests/layout/), a file for each unit they test, in the source's tree;
// this is their table, run in order.
#include <cstdio>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

int checks = 0;
int failures = 0;

// tests/layout/layout_test.cpp
void test_layout();
// tests/protocol/value_roles_test.cpp
void test_roles();
// tests/protocol/request_steps_test.cpp
void test_request_steps();
// tests/protocol/msg_test.cpp
void test_packing();
// tests/protocol/settings_test.cpp
void test_settings();
// tests/protocol/relay_test.cpp
void test_link();
void test_answer_way();
// tests/protocol/succession_test.cpp
void test_succession_order();
// tests/protocol/pieces_test.cpp
void test_pieces();
// tests/protocol/reduce_test.cpp
void test_reduce();
// tests/protocol/node/membership/directory_test.cpp
void test_directory();
void test_record_versions();
void test_storage_wiped();
void test_directory_digest();
// tests/protocol/node/membership/peer_records_test.cpp
void test_peer_moved();
// tests/protocol/node/membership/request_clients_test.cpp
void test_expiry();
void test_takes_over_at();
// tests/protocol/node/assignment/membership_test.cpp
void test_leaves_for_farther();
void test_farther_alike();
void test_load_failed();
void test_home_load_failed();
void test_cannot_compute();
// tests/protocol/node/values/value_store_test.cpp
void test_sum_kept();
void test_kept_counts();
void test_values_kept_off_shard();
void test_window_each_tick();
// tests/protocol/node/values/dead_end_test.cpp
void test_dead_end();
void test_dead_end_partly_in();
// tests/protocol/node/kv_cache/state_chain_test.cpp
void test_checkpoint_sources();
void test_quiet_giver();
void test_first_step_while_loading();
void test_old_attempt_values();
void test_checkpoint_of_dropped_state();
void test_start_with_checkpoints();
// tests/protocol/node/kv_cache/stored_checkpoints_test.cpp
void test_checkpoints_node();
void test_common_attempt();
void test_checkpoints_leave();
void test_checkpoint_steps();
// tests/protocol/node/kv_cache/state_transfer_test.cpp
void test_takes_farther_state();
void test_record_after_state();
// tests/protocol/node/step/computing_test.cpp
void test_sum_while_adding();
void test_steps_again();
void test_wrong_input_dropped();
// tests/protocol/node/step/step_computation_test.cpp
void test_slices();
void test_slices_own();
void test_slices_when();
void test_slices_two_pushers();
void test_slice_maker_gone();
// tests/protocol/node/step/head_test.cpp
void test_head_last_stage();
void test_head_token();
void test_head_other_stage();
void test_head_promised();
// tests/protocol/node/request/client_role_test.cpp
void test_takes_client_role();
void test_yields_client_role();
// tests/protocol/node/delivery/pushers_test.cpp
void test_pusher();
void test_push_by_kind();
void test_pusher_by_evidence();
void test_push_by_domain();
void test_push_one_by_one_across_domains();
// tests/protocol/node/delivery/pushing_test.cpp
void test_push_in_turn();
void test_rule_l_reach();
void test_push_across_domains();
// tests/protocol/node/delivery/pull_timing_test.cpp
void test_pulls_by_piece();
void test_parity_awaited();
void test_lost_by_order();
void test_lost_by_answer();
void test_lost_before_the_wait();
void test_made_pulled_at_once();
void test_made_by_own_pushers();
void test_mid_step_pulled_at_once();
// tests/protocol/node/delivery/pulling_test.cpp
void test_pull_grouped();
void test_questions_by_progress();
void test_slow_pusher();
void test_one_asked_for_it();
void test_silent();
// tests/protocol/node/delivery/pull_serving_test.cpp
void test_give_by_piece();
void test_promise();
void test_answer_one_relay();
void test_state_paced();
// tests/protocol/node/delivery/bulk_pulling_test.cpp
void test_checkpoint_asked();
void test_checkpoint_asked_again();
void test_state_asked_one_at_a_time();
void test_state_in_pieces();
void test_checkpoint_pieces();
// tests/protocol/node/delivery/checkpoint_replication_test.cpp
void test_push_copies_in_turn();
void test_push_choose();
void test_copy_room();
void test_push_copy_clock();
void test_push_new_pusher();
// tests/protocol/node/delivery/record_exchange_test.cpp
void test_ready_asks();
void test_over_told();
void test_heard_of();
// tests/protocol/node/delivery/own_record_test.cpp
void test_has_input();
// tests/protocol/node/delivery/transport_test.cpp
void test_relay_direct();
void test_relay_client();
void test_relay_heard();
void test_relay_heard_client();
void test_relay_middle();
// tests/protocol/node/node_test.cpp
void test_shape_learned_once();
void test_request_over();
void test_contract();
void test_start_at_zero();
// tests/protocol/node/prompt_admission_test.cpp
void test_admit();
// tests/protocol/node/node_checks_test.cpp
void test_node_checks();
// tests/protocol/coordinator/node_view_test.cpp
void test_client_polls();
void test_cut_off();
void test_quiet();
void test_backoff();
void test_probe();
void test_ask_neighbours();
void test_ready_while_there();
// tests/protocol/coordinator/decisions_test.cpp
void test_start_over();
void test_assign();
void test_assign_domains();
void test_needed();
void test_checkpoints_client();
void test_least_front();
void test_holders_told();
// tests/protocol/coordinator/client_test.cpp
void test_client_done();
void test_client_relay();
void test_client_relay_heard();
// tests/protocol/device/client_roles_test.cpp
void test_client_roles();
// tests/protocol/requester/requester_test.cpp
void test_requester();
void test_request_lost();

int main()
{
	test_layout();
	test_roles();
	test_request_steps();
	test_packing();
	test_directory();
	test_link();
	test_client_polls();
	test_start_over();
	test_assign();
	test_assign_domains();
	test_ready_while_there();
	test_ask_neighbours();
	test_needed();
	test_cut_off();
	test_shape_learned_once();
	test_leaves_for_farther();
	test_farther_alike();
	test_takes_farther_state();
	test_record_after_state();
	test_state_asked_one_at_a_time();
	test_state_in_pieces();
	test_state_paced();
	test_sum_kept();
	test_kept_counts();
	test_sum_while_adding();
	test_made_pulled_at_once();
	test_made_by_own_pushers();
	test_mid_step_pulled_at_once();
	test_checkpoints_client();
	test_least_front();
	test_holders_told();
	test_checkpoint_sources();
	test_quiet_giver();
	test_quiet();
	test_backoff();
	test_probe();
	test_checkpoints_node();
	test_checkpoint_steps();
	test_request_over();
	test_client_done();
	test_checkpoints_leave();
	test_pieces();
	test_pulls_by_piece();
	test_dead_end_partly_in();
	test_push_in_turn();
	test_pull_grouped();
	test_give_by_piece();
	test_rule_l_reach();
	test_push_by_kind();
	test_ready_asks();
	test_push_across_domains();
	test_push_by_domain();
	test_push_one_by_one_across_domains();
	test_slices();
	test_slices_own();
	test_slices_when();
	test_promise();
	test_slices_two_pushers();
	test_slice_maker_gone();
	test_lost_by_order();
	test_lost_by_answer();
	test_lost_before_the_wait();
	test_parity_awaited();
	test_questions_by_progress();
	test_slow_pusher();
	test_pusher_by_evidence();
	test_one_asked_for_it();
	test_answer_one_relay();
	test_head_last_stage();
	test_head_token();
	test_head_other_stage();
	test_head_promised();
	test_checkpoint_asked();
	test_checkpoint_asked_again();
	test_checkpoint_of_dropped_state();
	test_checkpoint_pieces();
	test_push_copies_in_turn();
	test_push_choose();
	test_copy_room();
	test_push_copy_clock();
	test_push_new_pusher();
	test_common_attempt();
	test_relay_direct();
	test_answer_way();
	test_relay_heard();
	test_relay_client();
	test_relay_heard_client();
	test_client_relay();
	test_client_relay_heard();
	test_contract();
	test_admit();
	test_settings();
	test_dead_end();
	test_first_step_while_loading();
	test_values_kept_off_shard();
	test_window_each_tick();
	test_silent();
	test_old_attempt_values();
	test_expiry();
	test_pusher();
	test_peer_moved();
	test_relay_middle();
	test_start_with_checkpoints();
	test_record_versions();
	test_storage_wiped();
	test_directory_digest();
	test_start_at_zero();
	test_wrong_input_dropped();
	test_has_input();
	test_steps_again();
	test_load_failed();
	test_home_load_failed();
	test_cannot_compute();
	test_heard_of();
	test_succession_order();
	test_takes_over_at();
	test_takes_client_role();
	test_yields_client_role();
	test_over_told();
	test_client_roles();
	test_requester();
	test_request_lost();
	test_node_checks();
	test_reduce();
	if (failures) {
		printf("protocol-tests: %d of %d checks failed\n", failures, checks);
		return 1;
	}
	printf("protocol-tests: %d checks passed\n", checks);
	return 0;
}
