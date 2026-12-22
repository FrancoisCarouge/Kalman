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

#ifndef FCAROUGE_LINALG_HPP
#define FCAROUGE_LINALG_HPP

//! @file
//!
//! @brief Indexed-based linear algebra with mp-units with a compile-time
//! sparsity pattern implementation.
//!
//! @details There is no `matrix` nor vector alias without a sparsity pattern,
//! which would store every element: name the pattern of each matrix and vector,
//! `sparse::dense` included.

#include "fcarouge/sparse.hpp"
#include "fcarouge/typed_linear_algebra.hpp"

#include "fcarouge/kalman_mp_units.hpp"
#include "fcarouge/kalman_sparse.hpp"
#include "fcarouge/kalman_typed_linear_algebra.hpp"
#include "fcarouge/mp_units.hpp"

#include <mp-units/framework/customization_points.h>

// The fcarouge::typed_matrix does not expose the `value_type`/`element_type`
// names the library detects automatically, so map its underlying type
// explicitly.
template <typename Type, auto Pattern, typename RowIndexes,
          typename ColumnIndexes>
struct mp_units::representation_underlying_type<fcarouge::typed_matrix<
    fcarouge::sparse_matrix<Type, Pattern>, RowIndexes, ColumnIndexes>> {
  using type = Type;
};

#endif // FCAROUGE_LINALG_HPP
