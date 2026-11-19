#include <boost/ut.hpp>
#include <array>
#include <concepts>
#include <polygnition/poly.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace target = polygnition::target;
namespace ut = boost::ut;

namespace {
template <typename Preprocessed, typename X>
concept can_call_poly_only_preprocessed =
    poly::automatically_evaluatable<Preprocessed, X>;

using preprocessed = poly::knuth_eve_preprocessed_t<double, 5>;

static_assert(std::same_as<poly::selected_algorithm_t<preprocessed, double>,
                           poly::algorithm::knuth_eve_t>);
static_assert(std::same_as<typename poly::selected_batch_t_for<
                               target::profile::generic, preprocessed,
                               double>::algorithm_type,
                           poly::algorithm::knuth_eve_t>);
static_assert(poly::detail::selectable_batch_output<target::profile::generic,
                                                    preprocessed, double,
                                                    double>);
static_assert(can_call_poly_only_preprocessed<preprocessed, double>);
} // namespace

int main() {
  ut::test("poly header exposes knuth_eve scheme and subject traits") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
    static_assert(poly::evaluate(poly::automatic, pre, 0.25) ==
                  poly::evaluate(poly::knuth_eve, pre, 0.25));
  };
}
