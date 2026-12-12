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

#ifndef FCAROUGE_KALMAN_ARMADILLO_HPP
#define FCAROUGE_KALMAN_ARMADILLO_HPP

//! @file
//! @brief Kalman filter adaptation of the Armadillo linear algebra facade.
//!
//! @details Specializes the filter's linear algebra customization points for
//! the compile-time sized Armadillo types: their identity and zero, and the
//! evaluation, transpose, and division type of the typed matrices over
//! Armadillo expressions.

#include "fcarouge/armadillo.hpp"
#include "fcarouge/kalman_filter/internal/utility.hpp"
#include "fcarouge/kalman_typed_linear_algebra.hpp"
#include "fcarouge/typed_linear_algebra.hpp"

#include <tuple>

#include <armadillo>

namespace fcarouge::kalman_filter::internal {
//! @brief Specialization of the transpose of a typed matrix over an Armadillo
//! matrix or expression, compile-time sized from its indexes.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
  requires armadillo::is_armadillo<Matrix>
struct transposes<typed_matrix<Matrix, RowIndexes, ColumnIndexes>> {
  [[nodiscard]] static auto
  operator()(const typed_matrix<Matrix, RowIndexes, ColumnIndexes> &value) {
    return typed_matrix<armadillo::matrix<typename Matrix::elem_type,
                                          std::tuple_size_v<ColumnIndexes>,
                                          std::tuple_size_v<RowIndexes>>,
                        ColumnIndexes, RowIndexes>{value.data().t()};
  }
};

//! @brief Specialization of the identity.
template <armadillo::statically_sized Type> struct ones<Type> {
  [[nodiscard]] static auto operator()() -> Type {
    return Type{arma::fill::eye};
  }
};

//! @brief Specialization of the zero.
template <armadillo::statically_sized Type> struct zeros<Type> {
  [[nodiscard]] static auto operator()() -> Type {
    return Type{arma::fill::zeros};
  }
};

//! @brief Specialization of the evaluation type of a typed matrix over an
//! Armadillo expression.
//!
//! @details Armadillo's expressions, and the run-time sized matrices they
//! evaluate to, do not carry the compile-time size of their result: the typed
//! matrix indexes do.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
  requires armadillo::is_armadillo<Matrix>
struct evaluates<typed_matrix<Matrix, RowIndexes, ColumnIndexes>> {
  [[nodiscard]] static auto operator()()
      -> typed_matrix<armadillo::matrix<typename Matrix::elem_type,
                                        std::tuple_size_v<RowIndexes>,
                                        std::tuple_size_v<ColumnIndexes>>,
                      RowIndexes, ColumnIndexes>;
};
//! @brief Specialization of the division type, of a vector denominator too.
//!
//! @details The filter deduces the gain type `quotient<state, innovation>` from
//! a column vector denominator, where the backend only divides by a square
//! matrix: the quotient of `lhs * transposed(rhs)` by the square
//! `rhs * transposed(rhs)` is of the same type.
template <typename Lhs, typename Matrix, typename RowIndexes,
          typename ColumnIndexes>
  requires armadillo::is_armadillo<Matrix>
struct divides<Lhs, typed_matrix<Matrix, RowIndexes, ColumnIndexes>> {
  [[nodiscard]] static auto
  operator()(const Lhs &lhs,
             const typed_matrix<Matrix, RowIndexes, ColumnIndexes> &rhs)
      -> decltype(lhs * t(rhs) / (rhs * t(rhs)));
};
} // namespace fcarouge::kalman_filter::internal

#endif // FCAROUGE_KALMAN_ARMADILLO_HPP
