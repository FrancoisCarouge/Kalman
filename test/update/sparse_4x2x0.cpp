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
#include <cstddef>

namespace fcarouge::test {
namespace {
using literals::operator""_o;

template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
template <auto Row, auto Column>
using matrix = typed_sparse_matrix<double, sparse::dense<Row, Column>>;
using block_matrix = typed_sparse_matrix<
    double,
    sparse::pattern{
        sparse::shape<4, 4>,
        {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}, {2, 3}, {3, 2}, {3, 3}}}>;
using noise_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;
using observation_matrix =
    typed_sparse_matrix<double,
                        sparse::pattern{sparse::shape<2, 4>, {{0, 0}, {1, 2}}}>;
using transition_matrix = typed_sparse_matrix<
    double, sparse::pattern{sparse::shape<4, 4>,
                            {{0, 0}, {0, 1}, {1, 1}, {2, 2}, {2, 3}, {3, 3}}}>;

//! @test Verifies the update of a filter of two independent axes of position
//! and velocity against its equations, each axis updated by its own output.
[[maybe_unused]] const auto test{[] -> int {
  const auto near{[](const double &value, const double &expected) -> bool {
    return std::abs(value - expected) < 1e-12;
  }};

  kalman filter{state{vector<4>{1., 2., 3., 4.}},
                output<vector<2>>,
                estimate_uncertainty{
                    block_matrix{block_matrix::matrix{{1., 0., 0_o, 0_o},
                                                      {0., 1., 0_o, 0_o},
                                                      {0_o, 0_o, 3., 0.},
                                                      {0_o, 0_o, 0., 1.}}}},
                process_uncertainty{
                    block_matrix{block_matrix::matrix{{1., 0., 0_o, 0_o},
                                                      {0., 1., 0_o, 0_o},
                                                      {0_o, 0_o, 1., 0.},
                                                      {0_o, 0_o, 0., 1.}}}},
                output_uncertainty{
                    noise_matrix{noise_matrix::matrix{{1., 0_o}, {0_o, 5.}}}},
                output_model{observation_matrix{observation_matrix::matrix{
                    {1., 0_o, 0_o, 0_o}, {0_o, 0_o, 1., 0_o}}}},
                state_transition{transition_matrix{
                    transition_matrix::matrix{{1., 1., 0_o, 0_o},
                                              {0_o, 1., 0_o, 0_o},
                                              {0_o, 0_o, 1., 1.},
                                              {0_o, 0_o, 0_o, 1.}}}}};

  filter.predict();
  filter.update(7., 17.);

  const vector<4> estimate{6., 3., 12., 5.};
  const matrix<4, 2> gain{{0.75, 0.}, {0.25, 0.}, {0., 0.5}, {0., 0.1}};
  const matrix<4, 4> uncertainty{{0.75, 0.25, 0., 0.},
                                 {0.25, 1.75, 0., 0.},
                                 {0., 0., 2.5, 0.5},
                                 {0., 0., 0.5, 1.9}};

  assert(near(filter.s()(0, 0), 4.));
  assert(near(filter.s()(1, 1), 10.));

  for (std::size_t row{0}; row < 4; ++row) {
    assert(near(filter.x()[row], estimate[row]));

    for (std::size_t column{0}; column < 2; ++column) {
      assert(near(filter.k()(row, column), gain(row, column)));
    }

    for (std::size_t column{0}; column < 4; ++column) {
      assert(near(filter.p()(row, column), uncertainty(row, column)));
    }
  }

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
