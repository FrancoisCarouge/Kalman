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
#include <type_traits>
#include <utility>

namespace fcarouge::benchmark {
namespace {
//! @brief Benchmark measuring and printing is not real-time safe by design.
const not_realtime opt_out;

//! @brief The state dimension of the driver, defined by its build.
constexpr std::size_t state_size{KALMAN_STATE_SIZE};

//! @brief The swept input and output dimensions, defined by the build.
using sizes = std::index_sequence<KALMAN_SIZES>;

template <std::size_t Size> using vector = column_vector<double, Size>;

//! @brief Measures and prints the call, repeated on a copy of the filter.
//!
//! @details Prints the method, state and swept dimensions, median nanoseconds,
//! error percentage, and instructions, or `-` without counters.
const auto measure{[](std::string_view method, std::size_t size, auto filter,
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
  std::println("{} {} {} {:.2f} {:.2f} {}", method, state_size, size,
               result.median(metric::elapsed) * nanoseconds_per_second,
               result.medianAbsolutePercentError(metric::elapsed) *
                   percent_per_ratio,
               result.has(metric::instructions)
                   ? std::format("{:.0f}", result.median(metric::instructions))
                   : std::string{"-"});
}};

//! @brief Measures the prediction of a state of the driver's dimension, with a
//! control input of the given dimension, and a single output.
const auto predict{[]<std::size_t InputSize>(
                       std::integral_constant<std::size_t, InputSize>) -> void {
  kalman filter{state{vector<state_size>{kf::make_zero<vector<state_size>>()}},
                output<vector<1>>, input<vector<InputSize>>};
  using filter_type = decltype(filter);
  filter.q(kf::make_one<typename filter_type::process_uncertainty>());
  const vector<InputSize> u{kf::make_one<vector<InputSize>>()};

  measure("predict", InputSize, filter,
          [&u](filter_type &measured) -> void { measured.predict(u); });
}};

//! @brief Measures the update of a state of the driver's dimension, with an
//! output of the given dimension, and no control input.
const auto update{[]<std::size_t OutputSize>(
                      std::integral_constant<std::size_t, OutputSize>) -> void {
  kalman filter{state{vector<state_size>{kf::make_zero<vector<state_size>>()}},
                output<vector<OutputSize>>};
  using filter_type = decltype(filter);
  filter.r(kf::make_one<typename filter_type::output_uncertainty>());
  const vector<OutputSize> z{kf::make_one<vector<OutputSize>>()};

  measure("update", OutputSize, filter,
          [&z](filter_type &measured) -> void { measured.update(z); });
}};

//! @benchmark Measures the prediction and update times of the driver's state
//! dimension over the swept input and output dimensions.
[[maybe_unused]] const auto benchmark{[] -> int {
  []<std::size_t... Size>(std::index_sequence<Size...>) -> void {
    (predict(std::integral_constant<std::size_t, Size>{}), ...);
    (update(std::integral_constant<std::size_t, Size>{}), ...);
  }(sizes{});

  return 0;
}()};
} // namespace
} // namespace fcarouge::benchmark
