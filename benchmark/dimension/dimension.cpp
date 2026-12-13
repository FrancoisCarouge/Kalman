/* Kalman Filter
Version 0.7.0
https://github.com/FrancoisCarouge/Kalman

SPDX-License-Identifier: Unlicense

This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <https://unlicense.org> */

#include "fcarouge/kalman.hpp"
#include "fcarouge/linalg.hpp"
#include "fcarouge/realtime.hpp"

#include <nanobench.h>

#include <cstddef>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#ifdef KALMAN_QUANTITY
#include "fcarouge/mp_units.hpp"
#endif

namespace fcarouge::benchmark {
namespace {
//! @brief Benchmark measuring and printing is not real-time safe by design.
const not_realtime opt_out;

//! @brief The state dimension of the driver, defined by its build.
constexpr std::size_t state_size{KALMAN_STATE_SIZE};

//! @brief The swept output and input dimensions, defined by the build.
using sizes = std::index_sequence<KALMAN_SIZES>;

#ifdef KALMAN_QUANTITY
//! @brief The element of the vectors, a length quantity with mp-units.
using element = mp_units::quantity<mp_units::si::metre, double>;

template <typename Tuple> struct column_vector_of;

template <typename... Types> struct column_vector_of<std::tuple<Types...>> {
  using type = column_vector<double, Types...>;
};

template <std::size_t Size>
using vector = typename column_vector_of<kf::tuple_n_type<element, Size>>::type;
#else
template <std::size_t Size> using vector = column_vector<double, Size>;
#endif

//! @brief The covariance type of two vectors, as the filter deduces it.
template <typename Lhs, typename Rhs>
using covariance = kf::evaluate<kf::product<Lhs, kf::transpose<Rhs>>>;

//! @brief The model type of two vectors, as the filter deduces it.
template <typename Lhs, typename Rhs>
using model = kf::evaluate<kf::quotient<Lhs, Rhs>>;

//! @brief A prediction or update argument, a time step.
constexpr double step{0.25};

//! @brief Measures and prints the call, repeated on a copy of the filter.
//!
//! @details Prints the method, form, state and swept dimensions, median
//! nanoseconds, error percentage, and instructions, or `-` without counters.
constexpr auto measure{[](std::string_view method, std::string_view form,
                          std::size_t size, auto filter,
                          const auto &call) -> void {
  using metric = ankerl::nanobench::Result::Measure;

  //! @brief Nanoseconds in a second, nanobench measuring elapsed time in
  //! seconds.
  constexpr double nanoseconds_per_second{1e9};

  //! @brief Percent in a ratio, nanobench reporting its median absolute
  //! percentage error as a ratio.
  constexpr double percent_per_ratio{100.};

  ankerl::nanobench::Bench runner;
  runner.output(nullptr).run(std::string{method}, [&filter, &call] -> void {
    call(filter);
    ankerl::nanobench::doNotOptimizeAway(filter);
  });

  const auto &result{runner.results().front()};
  std::println("{} {} {} {} {:.2f} {:.2f} {}", method, form, state_size, size,
               result.median(metric::elapsed) * nanoseconds_per_second,
               result.medianAbsolutePercentError(metric::elapsed) *
                   percent_per_ratio,
               result.has(metric::instructions)
                   ? std::format("{:.0f}", result.median(metric::instructions))
                   : std::string{"-"});
}};

//! @brief Measures the prediction and update of the filter, with an output and
//! an input of the given dimension, where it has one.
constexpr auto bench{[](std::string_view form, std::size_t size,
                        const auto &filter, const auto &predict,
                        const auto &update) -> void {
  measure("predict", form, size, filter, predict);
  measure("update", form, size, filter, update);
}};

//! @brief The linear filter with an input, `x_z_u_p_q_r_h_f_g`.
constexpr auto linear{[]<std::size_t Size>(
                          std::integral_constant<std::size_t, Size>) -> void {
  using state_type = vector<state_size>;
  using output_type = vector<Size>;
  using input_type = vector<Size>;

  kalman filter{state{state_type{kf::make_zero<state_type>()}},
                output<output_type>, input<input_type>};
  using filter_type = decltype(filter);
  filter.q(kf::make_one<typename filter_type::process_uncertainty>());
  filter.r(kf::make_one<typename filter_type::output_uncertainty>());
  const output_type measurement{kf::make_one<output_type>()};
  const input_type control{kf::make_one<input_type>()};

  bench(
      "kf", Size, filter,
      [&control](filter_type &measured) -> void { measured.predict(control); },
      [&measurement](filter_type &measured) -> void {
        measured.update(measurement);
      });
}};

//! @brief The extended filter of callable process uncertainty and models,
//! `x_z_p_qq_r_hh_ff_tt_oo`.
//!
//! @details The process uncertainty is callable: an Eigen matrix is invocable
//! with a vector, its indexed view, so a matrix one deduces this filter too.
constexpr auto extended{[]<std::size_t Size>(
                            std::integral_constant<std::size_t, Size>) -> void {
  using state_type = vector<state_size>;
  using output_type = vector<Size>;
  using estimate_uncertainty_type = covariance<state_type, state_type>;
  using output_uncertainty_type = covariance<output_type, output_type>;
  using output_model_type = model<output_type, state_type>;
  using state_transition_type = model<state_type, state_type>;

  kalman filter{
      state{state_type{kf::make_zero<state_type>()}},
      output<output_type>,
      estimate_uncertainty{
          estimate_uncertainty_type{kf::make_one<estimate_uncertainty_type>()}},
      process_uncertainty{[](const state_type &) -> estimate_uncertainty_type {
        return kf::make_one<estimate_uncertainty_type>();
      }},
      output_uncertainty{
          output_uncertainty_type{kf::make_one<output_uncertainty_type>()}},
      output_model{[](const state_type &) -> output_model_type {
        return kf::make_one<output_model_type>();
      }},
      state_transition{[](const state_type &) -> state_transition_type {
        return kf::make_one<state_transition_type>();
      }},
      transition{[](const state_type &value) -> state_type { return value; }},
      observation{[](const state_type &value) -> output_type {
        return output_type{kf::make_one<output_model_type>() * value};
      }}};
  using filter_type = decltype(filter);
  const output_type measurement{kf::make_one<output_type>()};

  bench(
      "ekf", Size, filter,
      [](filter_type &measured) -> void { measured.predict(); },
      [&measurement](filter_type &measured) -> void {
        measured.update(measurement);
      });
}};

//! @brief The linear filter with an input, and a time step argument to its
//! prediction and update, `x_z_u_p_q_r_h_f_g_us_ps`.
constexpr auto arguments{
    []<std::size_t Size>(std::integral_constant<std::size_t, Size>) -> void {
      using state_type = vector<state_size>;
      using output_type = vector<Size>;
      using input_type = vector<Size>;

      kalman filter{state{state_type{kf::make_zero<state_type>()}},
                    output<output_type>, input<input_type>,
                    update_types<double>, prediction_types<double>};
      using filter_type = decltype(filter);
      filter.q(kf::make_one<typename filter_type::process_uncertainty>());
      filter.r(kf::make_one<typename filter_type::output_uncertainty>());
      const output_type measurement{kf::make_one<output_type>()};
      const input_type control{kf::make_one<input_type>()};

      bench(
          "kf_arguments", Size, filter,
          [&control](filter_type &measured) -> void {
            measured.predict(step, control);
          },
          [&measurement](filter_type &measured) -> void {
            measured.update(step, measurement);
          });
    }};

//! @brief The linear filter with an input, of callable process uncertainty,
//! state transition, and input control, `x_z_u_p_qq_r_ff_gg`.
constexpr auto callables{[]<std::size_t Size>(
                             std::integral_constant<std::size_t, Size>)
                             -> void {
  using state_type = vector<state_size>;
  using output_type = vector<Size>;
  using input_type = vector<Size>;
  using process_uncertainty_type = covariance<state_type, state_type>;
  using output_uncertainty_type = covariance<output_type, output_type>;
  using state_transition_type = model<state_type, state_type>;
  using input_control_type = model<state_type, input_type>;

  kalman filter{
      state{state_type{kf::make_zero<state_type>()}},
      output<output_type>,
      input<input_type>,
      estimate_uncertainty{
          process_uncertainty_type{kf::make_one<process_uncertainty_type>()}},
      process_uncertainty{[](const state_type &) -> process_uncertainty_type {
        return kf::make_one<process_uncertainty_type>();
      }},
      output_uncertainty{
          output_uncertainty_type{kf::make_one<output_uncertainty_type>()}},
      state_transition{[](const input_type &) -> state_transition_type {
        return kf::make_one<state_transition_type>();
      }},
      input_control{[]() -> input_control_type {
        return kf::make_one<input_control_type>();
      }}};
  using filter_type = decltype(filter);
  const output_type measurement{kf::make_one<output_type>()};
  const input_type control{kf::make_one<input_type>()};

  bench(
      "kf_callables", Size, filter,
      [&control](filter_type &measured) -> void { measured.predict(control); },
      [&measurement](filter_type &measured) -> void {
        measured.update(measurement);
      });
}};

//! @brief The forms of filter, indexed by the build.
constexpr std::tuple forms{linear, extended, arguments, callables};

//! @benchmark Measures the prediction and update times of a form of filter of
//! the driver's state dimension over the swept output and input dimensions.
[[maybe_unused]] const auto benchmark{[] -> int {
  [&form = std::get<KALMAN_FORM>(forms)]<std::size_t... Size>(
      std::index_sequence<Size...>) -> void {
    (form(std::integral_constant<std::size_t, Size>{}), ...);
  }(sizes{});

  return 0;
}()};
} // namespace
} // namespace fcarouge::benchmark
