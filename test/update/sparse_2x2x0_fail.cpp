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

namespace fcarouge::test {
namespace {
template <auto Size>
using vector = typed_sparse_matrix<double, sparse::dense<Size, 1>>;
using diagonal_matrix = typed_sparse_matrix<double, sparse::diagonal<2>>;
using observation_matrix =
    typed_sparse_matrix<double, sparse::upper_triangular<2>>;

//! @test Verifies an estimate uncertainty which does not store the elements its
//! update fills, which would be lost, cannot be updated.
[[maybe_unused]] const auto test{[] -> int {
  // Intended: an estimate uncertainty of the `sparse::dense<2, 2>` pattern.
  kalman filter{state{vector<2>{0., 0.}},
                output<vector<2>>,
                estimate_uncertainty{diagonal_matrix{}},
                process_uncertainty{diagonal_matrix{}},
                output_uncertainty{diagonal_matrix{}},
                output_model{observation_matrix{}},
                state_transition{diagonal_matrix{}}};

  filter.update(0., 0.);

  return 0;
}()};
} // namespace
} // namespace fcarouge::test
