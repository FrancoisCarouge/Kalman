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
using covariance = typed_sparse_matrix<double, sparse::diagonal<3>>;
using process_noise =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<3, 3>, {{2, 2}}}>;
using output_noise =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<2, 2>, {{0, 0}}}>;
using transition_matrix =
    typed_sparse_matrix<double, sparse::upper_triangular<3>>;
using control_matrix =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<3, 1>, {{2, 0}}}>;
using innovation_covariance = typed_sparse_matrix<double, sparse::dense<2, 2>>;
using gain_matrix = typed_sparse_matrix<double, sparse::dense<3, 2>>;

//! @brief A process uncertainty function of the state and the prediction
//! arguments.
struct noise {
  [[nodiscard]] static auto operator()(const vector<3> &x, const double &step,
                                       const int &mode) -> process_noise {
    static_cast<void>(x);
    static_cast<void>(step);
    static_cast<void>(mode);

    return process_noise{};
  }
};

//! @brief A state transition function of the input and the prediction
//! arguments.
struct jacobian {
  [[nodiscard]] static auto operator()(const vector<1> &u, const double &step,
                                       const int &mode) -> transition_matrix {
    static_cast<void>(u);
    static_cast<void>(step);
    static_cast<void>(mode);

    return transition_matrix{};
  }
};

//! @brief An input control function of the prediction arguments.
struct control {
  [[nodiscard]] static auto operator()(const double &step, const int &mode)
      -> control_matrix {
    static_cast<void>(step);
    static_cast<void>(mode);

    return control_matrix{};
  }
};

using filter = decltype(kalman{
    state{vector<3>{}}, output<vector<2>>, input<vector<1>>,
    estimate_uncertainty{covariance{}}, process_uncertainty{noise{}},
    output_uncertainty{output_noise{}}, state_transition{jacobian{}},
    input_control{control{}}, prediction_types<double, int>});

//! @test Verifies the filter keeps the structural zeros of each matrix it
//! declares or a callable returns, and its innovation uncertainty and its gain
//! store the elements their equations compute only.
static_assert(std::same_as<filter::estimate_uncertainty, covariance>);
static_assert(std::same_as<filter::process_uncertainty, process_noise>);
static_assert(std::same_as<filter::output_uncertainty, output_noise>);
static_assert(std::same_as<filter::state_transition, transition_matrix>);
static_assert(std::same_as<filter::input_control, control_matrix>);
static_assert(
    std::same_as<filter::innovation_uncertainty, innovation_covariance>);
static_assert(std::same_as<filter::gain, gain_matrix>);
} // namespace
} // namespace fcarouge::test
