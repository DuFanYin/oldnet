#include "protocol/serving/request_reporter.h"

namespace protocol {

void RequestReporter::update_news(uint64_t now, uint64_t refresh_interval)
{
	if (news_requester_ != no_node && now - news_since_ < refresh_interval)
		return;
	news_requester_ = no_node;
	if (!news_queue_.empty()) {
		news_requester_ = news_queue_.front();
		news_queue_.pop_front();
	}
	news_since_ = now;
}

int32_t RequestReporter::take_requester_for(
	int32_t node, bool remembers_requester, int32_t own_requester, const RequestHeaders &headers)
{
	if (news_requester_ != no_node && news_requester_ != own_requester)
		return news_requester_;
	const int32_t last = remembers_requester ? last_reported_[(size_t)node] : no_node;
	int32_t requester = headers.next_requester(last);
	if (requester == own_requester)
		requester = headers.next_requester(requester);
	if (remembers_requester)
		last_reported_[(size_t)node] = requester;
	return requester;
}

RequestReporter::Reports RequestReporter::make_reports(int32_t endpoint,
	const std::optional<PeerRequests> &peer_requests, int32_t own_requester, const RequestHeaders &headers)
{
	Reports reports;
	const auto is_reported = [&](int32_t requester) {
		return std::any_of(reports.request_reports.begin(), reports.request_reports.end(),
			[&](const RequestReport &report) { return report.request.requester == requester; });
	};
	// negative: none, or a number from a datagram that names no requester
	const auto add = [&](int32_t requester) {
		if (requester >= 0 && !is_reported(requester))
			reports.request_reports.push_back(headers.report_for(requester));
	};
	const bool is_to_requester = (size_t)endpoint >= last_reported_.size();
	if (is_to_requester) {
		add(endpoint);
		reports.lowest_free_request_number = has_heard_node_ ? headers.lowest_free_request_number() : 0;
		return reports;
	}
	reports.lowest_free_request_number = headers.lowest_free_request_number();
	add(take_requester_for(endpoint, peer_requests.has_value(), own_requester, headers));
	add(own_requester);
	if (peer_requests) {
		const bool has_more_to_say =
			peer_requests->computing_requester >= 0 && !is_reported(peer_requests->computing_requester);
		add(has_more_to_say ? peer_requests->computing_requester : peer_requests->last_reported_requester);
	}
	return reports;
}

}  // namespace protocol
