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

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace fcarouge::test {
namespace {
using literals::operator""_o;

template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
using covariance =
    typed_sparse_matrix<double, sparse::pattern{
                                    sparse::shape<3, 3>,
                                    {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}}}>;
using noise_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;
using observation_matrix =
    typed_sparse_matrix<double,
                        sparse::pattern{sparse::shape<2, 3>, {{0, 0}, {1, 1}}}>;
using transition_matrix =
    typed_sparse_matrix<double,
                        sparse::pattern{sparse::shape<3, 3>,
                                        {{0, 0}, {0, 1}, {1, 1}, {2, 2}}}>;

//! @test Verifies the update forms of a filter of structural zeros agree with
//! the default Joseph form through updates and predictions, and keep them.
[[maybe_unused]] const auto test{[] -> int {
  const auto near{[](const double &value, const double &expected) -> bool {
    return std::abs(value - expected) < 1e-9;
  }};
  const auto declare{[](const auto &...policies) -> auto {
    return kalman{state{vector<3>{0., 0., 0.}},
                  output<vector<2>>,
                  estimate_uncertainty{covariance{covariance::matrix{
                      {2., 0.5, 0_o}, {0.5, 3., 0_o}, {0_o, 0_o, 4.}}}},
                  process_uncertainty{covariance{covariance::matrix{
                      {0.25, 0., 0_o}, {0., 0.25, 0_o}, {0_o, 0_o, 0.25}}}},
                  output_uncertainty{
                      noise_matrix{noise_matrix::matrix{{1., 0_o}, {0_o, 2.}}}},
                  output_model{observation_matrix{observation_matrix::matrix{
                      {1., 0_o, 0_o}, {0_o, 1., 0_o}}}},
                  state_transition{transition_matrix{transition_matrix::matrix{
                      {1., 1., 0_o}, {0_o, 1., 0_o}, {0_o, 0_o, 1.}}}},
                  policies...};
  }};

  auto joseph{declare()};
  auto simple{declare(simple_form)};
  auto symmetric{declare(symmetric_form)};
  auto information{declare(information_form)};

  static_assert(
      std::same_as<decltype(joseph)::estimate_uncertainty, covariance>);
  static_assert(
      std::same_as<decltype(simple)::estimate_uncertainty, covariance>);
  static_assert(
      std::same_as<decltype(symmetric)::estimate_uncertainty, covariance>);
  static_assert(
      std::same_as<decltype(information)::estimate_uncertainty, covariance>);

  for (int step{0}; step < 3; ++step) {
    joseph.update(1., 2.);
    simple.update(1., 2.);
    symmetric.update(1., 2.);
    information.update(1., 2.);
    joseph.predict();
    simple.predict();
    symmetric.predict();
    information.predict();
  }

  for (std::size_t row{0}; row < 3; ++row) {
    assert(near(simple.x()[row], joseph.x()[row]));
    assert(near(symmetric.x()[row], joseph.x()[row]));
    assert(near(information.x()[row], joseph.x()[row]));

    for (std::size_t column{0}; column < 3; ++column) {
      assert(near(simple.p()(row, column), joseph.p()(row, column)));
      assert(near(symmetric.p()(row, column), joseph.p()(row, column)));
      assert(near(information.p()(row, column), joseph.p()(row, column)));
    }
  }

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
