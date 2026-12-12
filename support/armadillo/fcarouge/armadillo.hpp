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

#ifndef FCAROUGE_ARMADILLO_HPP
#define FCAROUGE_ARMADILLO_HPP

//! @file
//! @brief Linear algebra facade for the Armadillo third party implementation.
//!
//! @details Supporting compile-time sized matrices and vectors.
//!
//! @note The Armadillo linear algebra is not constexpr-compatible.

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <system_error>
#include <tuple>
#include <type_traits>

#include <armadillo>

namespace fcarouge::armadillo {
//! @name Concepts
//! @{

//! @brief An Armadillo algebraic concept.
//!
//! @details Relies on Armadillo's own `is_arma_type` trait: the CRTP base of a
//! nested `Mat<eT>::fixed<R, C>` is `Mat<eT>`, not the `fixed` type itself, so
//! a `std::derived_from<Type, arma::Base<..., Type>>` check would reject every
//! `fixed` matrix.
template <typename Type>
concept is_armadillo = arma::is_arma_type<std::remove_cvref_t<Type>>::value;

//! @brief An Armadillo type with compile-time known dimensions, that is, a
//! `fixed` matrix or vector.
template <typename Type>
concept statically_sized =
    arma::is_Mat_fixed<std::remove_cvref_t<Type>>::value && requires {
      { std::remove_cvref_t<Type>::n_rows } -> std::convertible_to<arma::uword>;
      { std::remove_cvref_t<Type>::n_cols } -> std::convertible_to<arma::uword>;
    };

//! @}

//! @name Types
//! @{

//! @brief Compile-time sized Armadillo matrix.
//!
//! @details Facade for Armadillo implementation compatibility.
//!
//! @tparam Type The matrix element type.
//! @tparam Row The number of rows of the matrix.
//! @tparam Column The number of columns of the matrix.
template <typename Type = double, arma::uword Row = 1, arma::uword Column = 1>
using matrix = typename arma::Mat<Type>::template fixed<Row, Column>;

//! @brief Compile-time sized Armadillo row vector.
template <typename Type = double, arma::uword Column = 1>
using row_vector = typename arma::Mat<Type>::template fixed<1, Column>;

//! @brief Compile-time sized Armadillo column vector.
template <typename Type = double, arma::uword Row = 1>
using column_vector = typename arma::Mat<Type>::template fixed<Row, 1>;

//! @}

//! @name Algorithms
//! @{

//! @brief Solves the square system `coefficients * X = solution` in place, by
//! Gaussian elimination with partial pivoting: `solution` becomes `X`.
//!
//! @details Armadillo's `solve()` needs LAPACK, which the facade does not use.
//! The elimination works in the storage of its operands, and so does not
//! allocate for compile-time sized operands.
//!
//! @warning The coefficients must be invertible: a singular matrix divides by a
//! zero pivot.
template <typename Coefficients, typename Solution>
inline void solve_transposed(Coefficients &coefficients, Solution &solution) {
  using element = typename Coefficients::elem_type;
  const arma::uword size{coefficients.n_rows};
  const arma::uword count{solution.n_cols};

  for (arma::uword pivot{0}; pivot < size; ++pivot) {
    arma::uword largest{pivot};
    for (arma::uword row{pivot + 1}; row < size; ++row) {
      if (std::abs(coefficients.at(row, pivot)) >
          std::abs(coefficients.at(largest, pivot))) {
        largest = row;
      }
    }

    if (largest != pivot) {
      coefficients.swap_rows(largest, pivot);
      solution.swap_rows(largest, pivot);
    }

    for (arma::uword row{pivot + 1}; row < size; ++row) {
      const element factor{coefficients.at(row, pivot) /
                           coefficients.at(pivot, pivot)};
      for (arma::uword column{pivot + 1}; column < size; ++column) {
        coefficients.at(row, column) -= factor * coefficients.at(pivot, column);
      }
      for (arma::uword column{0}; column < count; ++column) {
        solution.at(row, column) -= factor * solution.at(pivot, column);
      }
    }
  }

  for (arma::uword rank{0}; rank < size; ++rank) {
    const arma::uword row{size - 1 - rank};
    for (arma::uword column{0}; column < count; ++column) {
      element sum{solution.at(row, column)};
      for (arma::uword known{row + 1}; known < size; ++known) {
        sum -= coefficients.at(row, known) * solution.at(known, column);
      }
      solution.at(row, column) = sum / coefficients.at(row, row);
    }
  }
}

//! @}

} // namespace fcarouge::armadillo

namespace arma {
//! @brief Whole-matrix equality for compile-time sized Armadillo types.
//!
//! @details Armadillo's own `operator==` yields an element-wise `umat`-like
//! expression; this facade mirrors Eigen, whose `operator==` returns a plain
//! `bool`, so the typed matrix equality assertions and the raw backend behave
//! alike. More constrained than Armadillo's operator, so it wins overload
//! resolution for `fixed` operands.
template <typename Lhs, typename Rhs>
  requires fcarouge::armadillo::statically_sized<Lhs> &&
           fcarouge::armadillo::statically_sized<Rhs>
[[nodiscard]] inline auto operator==(const Lhs &lhs, const Rhs &rhs) -> bool {
  static_assert(Lhs::n_rows == Rhs::n_rows && Lhs::n_cols == Rhs::n_cols,
                "Equality requires matrices of the same shape.");

  for (arma::uword k{0}; k < Lhs::n_rows * Lhs::n_cols; ++k) {
    if (lhs[k] != rhs[k]) {
      return false;
    }
  }

  return true;
}

template <typename Lhs, typename Rhs>
  requires fcarouge::armadillo::statically_sized<Lhs> &&
           fcarouge::armadillo::statically_sized<Rhs>
[[nodiscard]] inline auto operator!=(const Lhs &lhs, const Rhs &rhs) -> bool {
  return not(lhs == rhs);
}

//! @brief Right division of Armadillo types: the solution `X` of
//! `X * rhs = lhs`.
//!
//! @details Armadillo's own `operator/` divides element-wise; this facade
//! mirrors Eigen, whose facade `operator/` is the matrix division, so the
//! typed matrix division and the raw backend behave alike. More constrained
//! than Armadillo's operator, so it wins overload resolution. The quotient of
//! compile-time sized operands is compile-time sized, and is computed without
//! allocation. An expression operand, as the typed matrices evaluate, is of
//! run-time size, and so is its quotient.
//!
//! @warning The denominator must be square and invertible.
template <typename Lhs, typename Rhs>
  requires fcarouge::armadillo::is_armadillo<Lhs> &&
           fcarouge::armadillo::is_armadillo<Rhs>
[[nodiscard]] inline auto operator/(const Lhs &lhs, const Rhs &rhs) {
  using element = typename Rhs::elem_type;

  if constexpr (fcarouge::armadillo::statically_sized<Lhs> &&
                fcarouge::armadillo::statically_sized<Rhs>) {
    static_assert(Rhs::n_rows == Rhs::n_cols,
                  "Matrix division requires a square denominator.");
    static_assert(Lhs::n_cols == Rhs::n_cols,
                  "Matrix division requires compatible sizes.");

    fcarouge::armadillo::matrix<element, Rhs::n_rows, Rhs::n_rows> coefficients{
        rhs.t()};
    fcarouge::armadillo::matrix<element, Rhs::n_rows, Lhs::n_rows> solution{
        lhs.t()};

    fcarouge::armadillo::solve_transposed(coefficients, solution);

    return fcarouge::armadillo::matrix<element, Lhs::n_rows, Rhs::n_rows>{
        solution.t()};
  } else {
    arma::Mat<element> coefficients{rhs.t()};
    arma::Mat<element> solution{lhs.t()};

    fcarouge::armadillo::solve_transposed(coefficients, solution);

    return arma::Mat<element>{solution.t()};
  }
}

//! @brief Get function argument-dependent lookup overload of Armadillo types
//! for structured bindings.
//!
//! @details Row-major linearization, matching the Eigen facade.
//!
//! @todo How should structured bindings be done over a matrix with more than
//! one dimension?
template <std::size_t Index, typename Type>
  requires fcarouge::armadillo::is_armadillo<Type> &&
           fcarouge::armadillo::statically_sized<Type>
[[nodiscard]] constexpr auto get(Type &value) -> typename Type::elem_type & {
  return value.at(Index / Type::n_cols, Index % Type::n_cols);
}

//! @brief Get function argument-dependent lookup overload of Armadillo types
//! for structured bindings.
template <std::size_t Index, typename Type>
  requires fcarouge::armadillo::is_armadillo<Type> &&
           fcarouge::armadillo::statically_sized<Type>
[[nodiscard]] constexpr auto get(const Type &value) ->
    typename Type::elem_type {
  return value.at(Index / Type::n_cols, Index % Type::n_cols);
}
} // namespace arma

//! @brief Opt Armadillo matrices out of the standard range formatter.
//!
//! @details Armadillo matrices are iterable ranges, so without this the
//! library's range formatter and the bracketed matrix formatter below are
//! ambiguous partial specializations of `std::formatter`. Disabling the range
//! interpretation leaves the matrix formatter unambiguously selected. Only
//! relevant, and only available, where the standard library ships the range
//! formatter itself; without it there is no competing specialization and
//! `std::format_kind` does not exist.
//!
//! @note Detected through `_MSC_VER` in addition to the standard
//! `__cpp_lib_format_ranges` feature test macro: MSVC ships an unconditional
//! `std::formatter<Rng, Char>` for any range in `<format>` without yet
//! defining the macro that is supposed to announce it, so relying on the
//! macro alone leaves the opt-out compiled out and the two specializations
//! ambiguous on that standard library.
#if defined(__cpp_lib_format_ranges) || defined(_MSC_VER)
namespace std {
template <typename Type>
  requires fcarouge::armadillo::is_armadillo<Type>
constexpr range_format format_kind<Type>{range_format::disabled};
} // namespace std
#endif

//! @brief Specialization of the standard formatter for the Armadillo matrix.
//!
//! @details Mirrors the bracketed layout of the Eigen facade formatter and of
//! the generic typed matrix formatter: `[[a, b], [c, d]]` for a matrix, `[a,
//! b, c]` for a row vector, and the bare value for a singleton.
//!
//! @note Constrained on the concepts rather than pattern-matched on the alias
//! template, whose `Type`/`Row`/`Column` parameters are not deducible through
//! Armadillo's nested `Mat<eT>::fixed<R, C>` type.
template <typename Type, typename Char>
  requires fcarouge::armadillo::is_armadillo<Type> &&
           fcarouge::armadillo::statically_sized<Type>
struct std::formatter<Type, Char> {
  static constexpr auto
  parse(std::basic_format_parse_context<Char> &parse_context) {
    return parse_context.begin();
  }

  template <typename OutputIterator>
  constexpr auto
  format(const Type &value,
         std::basic_format_context<OutputIterator, Char> &format_context) const
      -> OutputIterator {
    auto output{format_context.out()};

    //! @details Elements are written through `std::to_chars` directly,
    //! rather than through a nested, compile-time-checked
    //! `std::format_to("{}", ...)` call: MSVC's `<format>` immediate function
    //! evaluation for compile-time format string checking has trouble with a
    //! user-defined formatter's own `format()` issuing further checked
    //! format strings. `to_chars`'s default numeric conversion is specified
    //! to produce the same shortest round-trip text as `std::format`, so the
    //! rendered output is unaffected.
    auto write{[&output](const typename Type::elem_type &element) {
      std::array<char, 64> buffer{};
      const auto [end, error]{
          std::to_chars(buffer.data(), buffer.data() + buffer.size(), element)};
      if (error != std::errc{}) {
        throw std::format_error{"Failed to convert the element to text."};
      }
      output = std::copy(buffer.data(), end, output);
    }};

    if constexpr (Type::n_rows == 1 && Type::n_cols == 1) {
      write(value.at(0, 0));
      return output;
    } else if constexpr (Type::n_rows == 1) {
      *output++ = '[';
      for (arma::uword j{0}; j < Type::n_cols; ++j) {
        if (j != 0) {
          *output++ = ',';
          *output++ = ' ';
        }
        write(value.at(0, j));
      }
      *output++ = ']';
      return output;
    } else {
      *output++ = '[';
      for (arma::uword i{0}; i < Type::n_rows; ++i) {
        if (i != 0) {
          *output++ = ',';
          *output++ = ' ';
        }
        *output++ = '[';
        for (arma::uword j{0}; j < Type::n_cols; ++j) {
          if (j != 0) {
            *output++ = ',';
            *output++ = ' ';
          }
          write(value.at(i, j));
        }
        *output++ = ']';
      }
      *output++ = ']';
      return output;
    }
  }
};

//! @brief Tuple size specialization of Armadillo types for structured
//! bindings.
template <typename Type>
  requires fcarouge::armadillo::is_armadillo<Type> &&
           fcarouge::armadillo::statically_sized<Type>
struct std::tuple_size<Type>
    : std::integral_constant<std::size_t, Type::n_rows * Type::n_cols> {};

//! @brief Tuple element specialization of Armadillo types for structured
//! bindings.
template <std::size_t Index, typename Type>
  requires fcarouge::armadillo::is_armadillo<Type> &&
           fcarouge::armadillo::statically_sized<Type> &&
           (Index < std::tuple_size_v<Type>)
struct std::tuple_element<Index, Type> {
  using type = typename Type::elem_type;
};

#endif // FCAROUGE_ARMADILLO_HPP
