// Unit tests of the protocol's pure parts: a request's steps, the packing of the
// messages, and the client's decision (Assign) on given records. What needs nodes exchanging messages
// is the simulation's (simulate --suite, --random). A CHECK that fails is said at once and the tests run on; at the end
// how many failed, and exit 1 if any did.
//
// The tests are by part, a file each; this is their table, run in order: all of them, or (an argument) those whose
// name holds it, each named as it starts.
#include <cstdio>
#include <cstring>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

int checks = 0;
int failures = 0;

// layout_msg.cpp
void test_layout();
void test_roles();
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
void test_assign();
void test_assign_domains();
void test_ask_neighbours();
void test_cut_off();
void test_client_done();
// node.cpp
void test_shape_learned_once();
void test_leaves_for_farther();
void test_farther_alike();
void test_takes_farther_state();
void test_record_after_state();
void test_state_asked_one_at_a_time();
void test_state_in_pieces();
void test_state_paced();
void test_sum_kept();
void test_kept_counts();
void test_sum_while_adding();
void test_made_pulled_at_once();
void test_made_by_own_pushers();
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
void test_steps_again();
void test_nothing_concluded_before_heard();
void test_no_step_while_a_shard_must_start_over();
void test_start_over_when_outputs_held_by_none();
void test_last_stage_holds_steps_before_collected();
void test_last_stage_starts_over_when_outputs_held_by_none();
void test_start_at_zero();
void test_load_failed();
void test_home_load_failed();
void test_cannot_compute();
void test_heard_of();
// checkpoints.cpp
void test_checkpoints_client();
void test_own_farther_at_step_end();
void test_quiet();
void test_backoff();
void test_probe();
void test_checkpoints_leave();
void test_checkpoints_node();
void test_checkpoint_steps();
void test_checkpoint_asked();
void test_checkpoint_asked_again();
void test_checkpoint_of_dropped_state();
void test_checkpoint_pieces();
void test_push_copies_in_turn();
void test_push_choose();
void test_copy_room();
void test_push_copy_clock();
void test_push_new_pusher();
// relay.cpp
void test_link();
void test_relay_direct();
void test_answer_way();
void test_relay_client();
void test_relay_heard();
void test_client_relay();
void test_relay_heard_client();
void test_client_relay_heard();
void test_relay_middle();
// client_role.cpp
void test_succession_order();
void test_takes_over_at();
void test_takes_client_role();
void test_yields_client_role();
void test_over_told();
void test_client_roles();
void test_requester();
void test_request_lost();
// node_checks.cpp
void test_node_checks();
// rules.cpp
void test_rules_random();
void test_rules_going_on();
void test_rules_start_over();
void test_rules_stage_before();
void test_rules_two_shards();
void test_rules_ended();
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
void test_push_one_by_one_across_domains();
void test_slices();
void test_slices_own();
void test_slices_when();
void test_promise();
void test_slices_two_pushers();
void test_slice_maker_gone();
void test_lost_by_order();
void test_lost_by_answer();
void test_lost_before_the_wait();
void test_parity_awaited();
void test_questions_by_progress();
void test_slow_pusher();
void test_pusher_by_evidence();
void test_one_asked_for_it();
void test_answer_one_relay();
void test_head_last_stage();
void test_head_token();
void test_head_other_stage();
void test_head_promised();

static const char *only = nullptr;
#define RUN(f)                                     \
	if (!only || strstr(#f, only)) {          \
		if (only)                          \
			printf("%s\n", #f);      \
		f();                               \
	}

int main(int argc, char **argv)
{
	if (argc > 1)
		only = argv[1];
	RUN(test_layout);
	RUN(test_roles);
	RUN(test_request_steps);
	RUN(test_packing);
	RUN(test_directory);
	RUN(test_link);
	RUN(test_client_polls);
	RUN(test_assign);
	RUN(test_assign_domains);
	RUN(test_ask_neighbours);
	RUN(test_cut_off);
	RUN(test_shape_learned_once);
	RUN(test_leaves_for_farther);
	RUN(test_farther_alike);
	RUN(test_takes_farther_state);
	RUN(test_record_after_state);
	RUN(test_state_asked_one_at_a_time);
	RUN(test_state_in_pieces);
	RUN(test_state_paced);
	RUN(test_sum_kept);
	RUN(test_kept_counts);
	RUN(test_sum_while_adding);
	RUN(test_made_pulled_at_once);
	RUN(test_made_by_own_pushers);
	RUN(test_mid_step_pulled_at_once);
	RUN(test_checkpoints_client);
	RUN(test_own_farther_at_step_end);
	RUN(test_quiet);
	RUN(test_backoff);
	RUN(test_probe);
	RUN(test_checkpoints_node);
	RUN(test_checkpoint_steps);
	RUN(test_request_over);
	RUN(test_client_done);
	RUN(test_checkpoints_leave);
	RUN(test_pieces);
	RUN(test_pulls_by_piece);
	RUN(test_dead_end_partly_in);
	RUN(test_push_in_turn);
	RUN(test_pull_grouped);
	RUN(test_give_by_piece);
	RUN(test_rule_l_reach);
	RUN(test_push_by_kind);
	RUN(test_ready_asks);
	RUN(test_push_across_domains);
	RUN(test_push_by_domain);
	RUN(test_push_one_by_one_across_domains);
	RUN(test_slices);
	RUN(test_slices_own);
	RUN(test_slices_when);
	RUN(test_promise);
	RUN(test_slices_two_pushers);
	RUN(test_slice_maker_gone);
	RUN(test_lost_by_order);
	RUN(test_lost_by_answer);
	RUN(test_lost_before_the_wait);
	RUN(test_parity_awaited);
	RUN(test_questions_by_progress);
	RUN(test_slow_pusher);
	RUN(test_pusher_by_evidence);
	RUN(test_one_asked_for_it);
	RUN(test_answer_one_relay);
	RUN(test_head_last_stage);
	RUN(test_head_token);
	RUN(test_head_other_stage);
	RUN(test_head_promised);
	RUN(test_checkpoint_asked);
	RUN(test_checkpoint_asked_again);
	RUN(test_checkpoint_of_dropped_state);
	RUN(test_checkpoint_pieces);
	RUN(test_push_copies_in_turn);
	RUN(test_push_choose);
	RUN(test_copy_room);
	RUN(test_push_copy_clock);
	RUN(test_push_new_pusher);
	RUN(test_relay_direct);
	RUN(test_answer_way);
	RUN(test_relay_heard);
	RUN(test_relay_client);
	RUN(test_relay_heard_client);
	RUN(test_client_relay);
	RUN(test_client_relay_heard);
	RUN(test_contract);
	RUN(test_admit);
	RUN(test_settings);
	RUN(test_dead_end);
	RUN(test_silent);
	RUN(test_old_attempt_values);
	RUN(test_expiry);
	RUN(test_pusher);
	RUN(test_peer_moved);
	RUN(test_relay_middle);
	RUN(test_record_versions);
	RUN(test_storage_wiped);
	RUN(test_directory_digest);
	RUN(test_start_at_zero);
	RUN(test_wrong_input_dropped);
	RUN(test_steps_again);
	RUN(test_nothing_concluded_before_heard);
	RUN(test_no_step_while_a_shard_must_start_over);
	RUN(test_start_over_when_outputs_held_by_none);
	RUN(test_last_stage_holds_steps_before_collected);
	RUN(test_last_stage_starts_over_when_outputs_held_by_none);
	RUN(test_load_failed);
	RUN(test_home_load_failed);
	RUN(test_cannot_compute);
	RUN(test_heard_of);
	RUN(test_succession_order);
	RUN(test_takes_over_at);
	RUN(test_takes_client_role);
	RUN(test_yields_client_role);
	RUN(test_over_told);
	RUN(test_client_roles);
	RUN(test_requester);
	RUN(test_request_lost);
	RUN(test_node_checks);
	RUN(test_rules_random);
	RUN(test_rules_going_on);
	RUN(test_rules_start_over);
	RUN(test_rules_stage_before);
	RUN(test_rules_two_shards);
	RUN(test_rules_ended);
	if (failures) {
		printf("protocol-tests: %d of %d checks failed\n", failures, checks);
		return 1;
	}
	printf("protocol-tests: %d checks passed\n", checks);
	return 0;
}
