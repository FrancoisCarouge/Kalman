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

namespace fcarouge::test {
namespace {
template <auto Size> using vector = column_vector<double, Size>;
template <auto Row, auto Column> using matrix = matrix<double, Row, Column>;

//! @test Verifies the gain of an update whose innovation uncertainty has a
//! larger element below its first pivot: a solver eliminating without pivoting
//! loses precision there, and one pivoting permutes the rows.
[[maybe_unused]] const auto test{[] -> int {
  const auto near{[](const double &value, const double &expected) -> bool {
    return std::abs(value - expected) < 1e-12;
  }};

  kalman filter{state{vector<3>{0., 0., 0.}}, output<vector<2>>};

  filter.h(matrix<2, 3>{{1., 0., 0.}, {3., 1., 0.}});
  filter.r(kf::make_one<matrix<2, 2>>());
  filter.update(vector<2>{0., 0.});

  assert(near(filter.s()(0, 0), 2.) && near(filter.s()(0, 1), 3.));
  assert(near(filter.s()(1, 0), 3.) && near(filter.s()(1, 1), 11.));
  assert(near(filter.k()(0, 0), 2. / 13.) && near(filter.k()(0, 1), 3. / 13.));
  assert(near(filter.k()(1, 0), -3. / 13.) && near(filter.k()(1, 1), 2. / 13.));

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
