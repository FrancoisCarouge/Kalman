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

namespace fcarouge::test {
namespace {
using literals::operator""_o;

template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
using diagonal_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;
using observation_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<1, 2>, {{0, 0}}}>;
using gain_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<2, 1>, {{0, 0}}}>;

//! @test Verifies the extended filter keeps the types its callable models
//! return, and its update against its equations, for an output model observing
//! the first state.
[[maybe_unused]] const auto test{[] -> int {
  const auto near{[](const double &value, const double &expected) -> bool {
    return std::abs(value - expected) < 1e-12;
  }};

  kalman filter{
      state{vector<2>{2., 1.}},
      output<double>,
      estimate_uncertainty{
          diagonal_matrix{diagonal_matrix::matrix{{1., 0_o}, {0_o, 2.}}}},
      process_uncertainty{
          diagonal_matrix{diagonal_matrix::matrix{{1., 0_o}, {0_o, 1.}}}},
      output_uncertainty{4.},
      output_model{[](const vector<2> &x) -> observation_matrix {
        return observation_matrix{observation_matrix::matrix{2. * x[0], 0_o}};
      }},
      state_transition{[] -> diagonal_matrix {
        return diagonal_matrix{diagonal_matrix::matrix{{1., 0_o}, {0_o, 1.}}};
      }},
      observation{[](const vector<2> &x) -> double { return x[0] * x[0]; }}};

  static_assert(
      std::same_as<decltype(filter)::output_model, observation_matrix>);
  static_assert(
      std::same_as<decltype(filter)::state_transition, diagonal_matrix>);
  static_assert(std::same_as<decltype(filter)::gain, gain_matrix>);

  filter.update(9.);

  assert(near(filter.s(), 20.));
  assert(near(filter.y(), 5.));
  assert(near(filter.k()[0], 0.2));
  assert(near(filter.x()[0], 3.) && near(filter.x()[1], 1.));
  assert(near(filter.p()(0, 0), 0.2) && near(filter.p()(1, 1), 2.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
