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

#include <concepts>

namespace fcarouge::test {
namespace {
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

template <typename OutputModel, typename StateTransition, typename InputControl>
using filter =
    decltype(kalman{state{vector<2>{0., 0.}}, output<double>, input<double>,
                    estimate_uncertainty{{1., 0.}, {0., 1.}},
                    process_uncertainty{{1., 0.}, {0., 1.}},
                    output_uncertainty{1.}, output_model{OutputModel{}},
                    state_transition{StateTransition{}},
                    input_control{InputControl{}}});

//! @test Verifies the filter keeps the types of its models with structural
//! zeros, and only theirs: the other characteristics are of the deduced types.
static_assert(
    std::same_as<filter<observation_matrix, transition_matrix, control_matrix>,
                 kalman<kf::x_z_u_p_q_r_h_f_g<
                     vector<2>, double, double, kf::policies<>,
                     observation_matrix, transition_matrix, control_matrix>>>);
static_assert(std::same_as<filter<observation_matrix, transition_matrix,
                                  control_matrix>::estimate_uncertainty,
                           matrix<2, 2>>);
static_assert(std::same_as<filter<observation_matrix, transition_matrix,
                                  control_matrix>::gain,
                           vector<2>>);

//! @test Verifies the models without structural zeros are of the deduced types.
static_assert(
    std::same_as<filter<matrix<1, 2>, matrix<2, 2>, vector<2>>,
                 kalman<kf::x_z_u_p_q_r_h_f_g<vector<2>, double, double>>>);
} // namespace
} // namespace fcarouge::test
