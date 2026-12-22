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

namespace fcarouge::test {
namespace {
using literals::operator""_o;

template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
template <auto Row, auto Column>
using matrix = typed_sparse_matrix<double, sparse::dense<Row, Column>>;
using transition_matrix =
    typed_sparse_matrix<double, sparse::upper_triangular<2>>;
using observation_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<1, 2>, {{0}}}>;
using control_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<2, 1>, {{1}}}>;

//! @test Verifies the prediction of a filter of sparse models against its
//! equations, X = F.X + G.U and P = F.P.Fᵀ + Q, and its models set from values
//! of their types.
[[maybe_unused]] const auto test{[] -> int {
  kalman filter{
      state{vector<2>{1., 2.}},
      output<double>,
      input<double>,
      estimate_uncertainty{{2., 1.}, {1., 3.}},
      process_uncertainty{{1., 0.}, {0., 1.}},
      output_uncertainty{1.},
      output_model{observation_matrix{observation_matrix::matrix{1., 0_o}}},
      state_transition{
          transition_matrix{transition_matrix::matrix{{1., 1.}, {0_o, 1.}}}},
      input_control{control_matrix{control_matrix::matrix{0_o, 1.}}}};

  filter.predict(2.);

  assert((filter.x() == vector<2>{3., 4.}));
  assert((filter.p() == matrix<2, 2>{{8., 4.}, {4., 4.}}));

  filter.f(transition_matrix{transition_matrix::matrix{{1., 0.5}, {0_o, 1.}}});
  filter.g(control_matrix{control_matrix::matrix{0_o, 2.}});
  filter.predict(1.);

  assert((filter.f() ==
          transition_matrix{transition_matrix::matrix{{1., 0.5}, {0_o, 1.}}}));
  assert((filter.g() == control_matrix{control_matrix::matrix{0_o, 2.}}));
  assert((filter.x() == vector<2>{5., 6.}));
  assert((filter.p() == matrix<2, 2>{{14., 6.}, {6., 5.}}));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
