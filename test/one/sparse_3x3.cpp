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

#include "fcarouge/kalman_filter/internal/utility.hpp"
#include "fcarouge/linalg.hpp"

#include <concepts>
#include <type_traits>

namespace fcarouge::test {
namespace {
template <auto Pattern>
using one_matrix =
    std::remove_cvref_t<decltype(kalman_filter::internal::make_one<
                                 typed_sparse_matrix<double, Pattern>>())>;

//! @test Verifies the one matrix stores its diagonal only, whatever the pattern
//! of the matrix, even without its diagonal, and for a rectangular matrix.
static_assert(std::same_as<one_matrix<sparse::dense<3, 3>>,
                           typed_sparse_matrix<double, sparse::diagonal<3>>>);
static_assert(
    std::same_as<
        one_matrix<sparse::pattern{sparse::shape<3, 3>, {{0, 1}, {2, 1}}}>,
        typed_sparse_matrix<double, sparse::diagonal<3>>>);
static_assert(
    std::same_as<one_matrix<sparse::dense<2, 3>>,
                 typed_sparse_matrix<double, sparse::banded<2, 3, 0, 0>>>);
} // namespace
} // namespace fcarouge::test
