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

#include <tuple>

#include <mp-units/systems/si.h>

namespace fcarouge::test {
namespace {
using literals::operator""_o;
using mp_units::one;
using mp_units::quantity;
using mp_units::si::unit_symbols::m;
using mp_units::si::unit_symbols::s;

using position = quantity<m>;
using velocity = quantity<m / s>;
using motion =
    typed_sparse_column_vector<double, sparse::dense<2, 1>, position, velocity>;
using covariance =
    typed_sparse_matrix<double, sparse::dense<2, 2>, motion::row_indexes,
                        motion::row_indexes>;
using observation =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<1, 2>, {{0}}},
                        std::tuple<position>,
                        std::tuple<quantity<one / m>, quantity<s / m>>>;
using control =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<2, 1>, {{1}}},
                        motion::row_indexes, std::tuple<quantity<s / m>>>;

// Intended: std::tuple<quantity<one / m>, quantity<s / m>>>;
using transition =
    typed_sparse_matrix<double, sparse::upper_triangular<2>,
                        motion::row_indexes,
                        std::tuple<quantity<one / m>, quantity<one / m>>>;

//! @test Verifies a structured state transition of other units than those of
//! the quotient of the state by the state is rejected.
[[maybe_unused]] const kalman filter{state{motion{0. * m, 0. * m / s}},
                                     output<position>,
                                     input<velocity>,
                                     estimate_uncertainty{covariance{}},
                                     process_uncertainty{covariance{}},
                                     output_uncertainty{1. * m * m},
                                     output_model{observation{}},
                                     state_transition{transition{}},
                                     input_control{control{}}};
} // namespace
} // namespace fcarouge::test
