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

template <auto Row, auto Column>
using matrix = typed_sparse_matrix<double, sparse::dense<Row, Column>>;
template <auto Size> using vector = matrix<Size, 1>;
using transition_jacobian =
    typed_sparse_matrix<double, sparse::upper_triangular<2>>;
using output_jacobian = typed_sparse_matrix<double, sparse::banded<1, 2, 0, 0>>;

//! @test Verifies the multi-dimension extended filter keeps the declared types
//! of its callable state transition and output model, here of sparsity
//! patterns, rather than the dense quotients of its state and output, and
//! predicts as with dense ones: F = ∂f/∂X is computed at the state estimate
//! before the prediction, X = f(X, arguments), and P = F.P.Fᵀ + Q.
[[maybe_unused]] const auto test{[] -> int {
  kalman filter{
      state{vector<2>{1., 2.}},
      output<double>,
      estimate_uncertainty{{4., 0.}, {0., 1.}},
      process_uncertainty{{0., 0.}, {0., 0.}},
      output_uncertainty{1.},
      output_model{[]([[maybe_unused]] const vector<2> &x) -> output_jacobian {
        return output_jacobian{output_jacobian::matrix{{1., 0_o}}};
      }},
      state_transition{
          [](const vector<2> &x, const double &step) -> transition_jacobian {
            return transition_jacobian{
                transition_jacobian::matrix{{1., step}, {0_o, x(1)}}};
          }},
      transition{[](const vector<2> &x, const double &step) -> vector<2> {
        return vector<2>{x(0) + (step * x(1)), x(1) * x(1) / 2.};
      }},
      observation{[](const vector<2> &x) -> double { return x(0); }},
      prediction_types<double>,
      state_transition_type<transition_jacobian>,
      output_model_type<output_jacobian>};

  static_assert(
      std::same_as<decltype(filter)::state_transition, transition_jacobian>);
  static_assert(std::same_as<decltype(filter)::output_model, output_jacobian>);

  filter.predict(0.5);

  assert((filter.f() == transition_jacobian{transition_jacobian::matrix{
                            {1., 0.5}, {0_o, 2.}}}));
  assert((filter.x() == vector<2>{2., 2.}));
  assert((filter.p() == matrix<2, 2>{{4.25, 1.}, {1., 4.}}));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
