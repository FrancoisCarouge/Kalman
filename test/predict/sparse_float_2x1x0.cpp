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
#include <concepts>

namespace fcarouge::test {
namespace {
using literals::operator""_o;

template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
template <auto Row, auto Column>
using matrix = typed_sparse_matrix<double, sparse::dense<Row, Column>>;
using diagonal_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;
using observation_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<1, 2>, {{0, 0}}}>;
using transition_matrix =
    typed_sparse_matrix<float, sparse::upper_triangular<2>>;

//! @test Verifies the state transition of another precision than the state is
//! converted to the deduced type, and the prediction against its equations.
[[maybe_unused]] const auto test{[] -> int {
  kalman filter{
      state{vector<2>{1., 2.}},
      output<double>,
      estimate_uncertainty{matrix<2, 2>{{1., 0.}, {0., 1.}}},
      process_uncertainty{
          diagonal_matrix{diagonal_matrix::matrix{{1., 0_o}, {0_o, 1.}}}},
      output_uncertainty{1.},
      output_model{observation_matrix{observation_matrix::matrix{1., 0_o}}},
      state_transition{transition_matrix{
          transition_matrix::matrix{{1.F, 0.5F}, {0_o, 1.F}}}}};

  static_assert(std::same_as<decltype(filter)::state_transition, matrix<2, 2>>);

  filter.predict();

  assert((filter.x() == vector<2>{2., 2.}));
  assert((filter.p() == matrix<2, 2>{{2.25, 0.5}, {0.5, 2.}}));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
