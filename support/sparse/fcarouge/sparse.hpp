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

#ifndef FCAROUGE_SPARSE_HPP
#define FCAROUGE_SPARSE_HPP

//! @file
//!
//! @brief Typed matrices over the compile-time sparsity pattern storage of the
//! Sparse Linear Algebra library.
//!
//! @details The storage, its patterns, and its operations are those of
//! <https://github.com/FrancoisCarouge/SparseLinearAlgebra>. This plug-in only
//! names the typed matrices over it. It includes the storage before the core,
//! so that the core's qualified calls find the storage's dot product and norms.

#include "fcarouge/kalman_filter/internal/utility.hpp"
#include "fcarouge/sparse_linear_algebra.hpp"

#include <tuple>

#include "fcarouge/typed_linear_algebra.hpp"

namespace fcarouge {
//! @name Types
//! @{

//! @brief Typed matrix of a compile-time sparsity pattern.
//!
//! @tparam Representation The stored element representation type.
//! @tparam Pattern The sparsity pattern, of the indexes' shape.
//! @tparam RowIndexes The row indexes, by default of the representation type.
//! @tparam ColumnIndexes The column indexes, by default of the representation
//! type.
template <
    typename Representation, sparsity_pattern auto Pattern,
    typename RowIndexes =
        kalman_filter::internal::tuple_n_type<Representation, Pattern.rows>,
    typename ColumnIndexes =
        kalman_filter::internal::tuple_n_type<Representation, Pattern.columns>>
  requires(Pattern.rows == std::tuple_size_v<RowIndexes> and
           Pattern.columns == std::tuple_size_v<ColumnIndexes>)
using typed_sparse_matrix = typed_matrix<sparse_matrix<Representation, Pattern>,
                                         RowIndexes, ColumnIndexes>;

//! @brief Typed column vector of a compile-time sparsity pattern.
template <typename Representation, sparsity_pattern auto Pattern,
          typename... Types>
  requires(Pattern.rows == sizeof...(Types) and Pattern.columns == 1)
using typed_sparse_column_vector =
    typed_column_vector<sparse_matrix<Representation, Pattern>, Types...>;

//! @brief Typed row vector of a compile-time sparsity pattern.
template <typename Representation, sparsity_pattern auto Pattern,
          typename... Types>
  requires(Pattern.rows == 1 and Pattern.columns == sizeof...(Types))
using typed_sparse_row_vector =
    typed_row_vector<sparse_matrix<Representation, Pattern>, Types...>;

//! @}
} // namespace fcarouge

#endif // FCAROUGE_SPARSE_HPP
