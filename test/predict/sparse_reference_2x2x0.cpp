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
using diagonal_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;

//! @brief A process uncertainty function returning a reference to its value.
class noise {
public:
  [[nodiscard]] auto operator()(const vector<2> &x) const
      -> const diagonal_matrix & {
    static_cast<void>(x);

    return value;
  }

private:
  diagonal_matrix value{diagonal_matrix::matrix{{1., 0_o}, {0_o, 2.}}};
};

//! @test Verifies the filter stores the value of a process uncertainty its
//! callable returns by reference, of its structural zeros.
[[maybe_unused]] const auto test{[] -> int {
  const diagonal_matrix ones{diagonal_matrix::matrix{{1., 0_o}, {0_o, 1.}}};
  kalman filter{state{vector<2>{1., 2.}},
                output<vector<2>>,
                estimate_uncertainty{ones},
                process_uncertainty{noise{}},
                output_uncertainty{[](const vector<2> &x,
                                      const vector<2> &z) -> diagonal_matrix {
                  static_cast<void>(x);
                  static_cast<void>(z);

                  return diagonal_matrix{};
                }},
                state_transition{ones}};

  static_assert(
      std::same_as<decltype(filter)::process_uncertainty, diagonal_matrix>);

  filter.predict();

  assert(filter.q()(0, 0) == 1. && filter.q()(1, 1) == 2.);
  assert(filter.p()(0, 0) == 2. && filter.p()(1, 1) == 3.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
