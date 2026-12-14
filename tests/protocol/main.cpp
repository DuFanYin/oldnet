// Unit tests of the protocol's pure parts: a request's steps, the packing of the
// messages, and the client's two decisions (R9 assign, R10 recompute) on given records. What needs nodes
// exchanging messages is the simulation's (simulate --suite, --random). Exits 1 on the first failure.
//
// The tests are by part, a file each; this is their table, run in order.
#include <cstdio>

#include "tests/protocol/harness.h"

int checks = 0;

// layout_msg.cpp
void test_layout();
void test_request_steps();
void test_packing();
void test_settings();
// directory.cpp
void test_directory();
void test_record_versions();
void test_storage_wiped();
void test_directory_digest();
// client.cpp
void test_client_polls();
void test_start_over();
void test_assign();
void test_assign_domains();
void test_ready_while_there();
void test_ask_neighbours();
void test_needed();
void test_cut_off();
void test_client_done();
// node.cpp
void test_shape_learned_once();
void test_leaves_for_farther();
void test_farther_alike();
void test_takes_farther_state();
void test_state_asked_one_at_a_time();
void test_state_in_pieces();
void test_state_paced();
void test_sum_kept();
void test_made_pulled_at_once();
void test_request_over();
void test_admit();
void test_contract();
void test_mid_step_pulled_at_once();
void test_dead_end();
void test_silent();
void test_old_attempt_values();
void test_expiry();
void test_pusher();
void test_peer_moved();
void test_wrong_input_dropped();
void test_has_input();
void test_steps_again();
void test_start_at_zero();
void test_load_failed();
void test_home_load_failed();
void test_cannot_compute();
void test_heard_of();
// checkpoints.cpp
void test_checkpoints_client();
void test_dead_start();
void test_holders_told();
void test_checkpoint_sources();
void test_quiet_giver();
void test_quiet();
void test_backoff();
void test_probe();
void test_checkpoints_leave();
void test_common_attempt();
void test_checkpoints_node();
void test_checkpoint_steps();
void test_checkpoint_asked();
void test_checkpoint_of_dropped_state();
void test_checkpoint_pieces();
void test_push_copies_in_turn();
void test_push_choose();
void test_push_copy_clock();
void test_push_new_pusher();
void test_start_with_checkpoints();
// relay.cpp
void test_link();
void test_relay_direct();
void test_relay_client();
void test_relay_heard();
void test_client_relay();
void test_relay_heard_client();
void test_client_relay_heard();
void test_relay_middle();
// pieces.cpp
void test_pieces();
void test_pulls_by_piece();
void test_dead_end_partly_in();
void test_push_in_turn();
void test_pull_grouped();
void test_give_by_piece();
void test_rule_l_reach();
void test_push_by_kind();
void test_ready_asks();
void test_push_across_domains();
void test_push_by_domain();
void test_slices();
void test_slices_own();
void test_slices_when();
void test_promise();
void test_slices_two_pushers();
void test_slice_maker_gone();
void test_lost_by_order();
void test_lost_by_answer();
void test_parity_awaited();
void test_questions_by_progress();
void test_slow_pusher();
void test_pusher_by_evidence();
void test_one_asked_for_it();
void test_answer_one_relay();

int main()
{
	test_layout();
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
	test_state_asked_one_at_a_time();
	test_state_in_pieces();
	test_state_paced();
	test_sum_kept();
	test_made_pulled_at_once();
	test_mid_step_pulled_at_once();
	test_checkpoints_client();
	test_dead_start();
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
	test_slices();
	test_slices_own();
	test_slices_when();
	test_promise();
	test_slices_two_pushers();
	test_slice_maker_gone();
	test_lost_by_order();
	test_lost_by_answer();
	test_parity_awaited();
	test_questions_by_progress();
	test_slow_pusher();
	test_pusher_by_evidence();
	test_one_asked_for_it();
	test_answer_one_relay();
	test_checkpoint_asked();
	test_checkpoint_of_dropped_state();
	test_checkpoint_pieces();
	test_push_copies_in_turn();
	test_push_choose();
	test_push_copy_clock();
	test_push_new_pusher();
	test_common_attempt();
	test_relay_direct();
	test_relay_heard();
	test_relay_client();
	test_relay_heard_client();
	test_client_relay();
	test_client_relay_heard();
	test_contract();
	test_admit();
	test_settings();
	test_dead_end();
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
	printf("protocol-tests: %d checks passed\n", checks);
	return 0;
}
