// A visitor made of one function per alternative, for std::visit: std::visit(Overloaded{ [](A &) {}, [](B &) {} }, v).
// An alternative without a function does not compile.
#pragma once

namespace protocol {

template <class... Functions> struct Overloaded : Functions... {
	using Functions::operator()...;
};
template <class... Functions> Overloaded(Functions...) -> Overloaded<Functions...>;

}  // namespace protocol
