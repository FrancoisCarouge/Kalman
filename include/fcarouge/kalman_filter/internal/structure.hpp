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

#ifndef FCAROUGE_KALMAN_FILTER_INTERNAL_STRUCTURE_HPP
#define FCAROUGE_KALMAN_FILTER_INTERNAL_STRUCTURE_HPP

#include "utility.hpp"

#include <concepts>
#include <type_traits>

namespace fcarouge::kalman_filter::internal {
// A matrix or a vector, as opposed to a scalar. Its elements are read as
// constants: a structural zero has no reference.
template <typename Type>
concept composite =
    indexable<const Type> || not std::same_as<element<Type, 0>, void>;

// The offered matrix stores less than the deduced one, which it converts to but
// not from, such as a matrix with structural zeros. Two types converting both
// ways hold the same elements, whatever their storage order. The equations
// convert no matrix: one of another precision, or unit, does not add to the
// deduced one, and is converted to it instead. A scalar has no structure: a
// quantity of an integer differs by its representation only.
template <typename Offered, typename Deduced>
concept refines =
    not std::same_as<Offered, Deduced> && composite<Offered> &&
    composite<Deduced> && std::is_convertible_v<Offered, Deduced> &&
    not std::is_convertible_v<Deduced, Offered> &&
    requires(const Offered &offered, Deduced &deduced) { deduced += offered; };

// The type of a characteristic: the type of its value, or of its equation, when
// it refines the type deduced from the state, output, and input, which holds
// any value of the characteristic. Otherwise the deduced type. The factory
// refines the declared types before it names the filter: the ways to write the
// same matrix declare the same filter type.
template <typename Offered, typename Deduced>
using refined = std::conditional_t<refines<evaluate<Offered>, Deduced>,
                                   evaluate<Offered>, Deduced>;

template <typename Deduced, typename Callable, typename... Arguments>
struct returned_deduction : std::type_identity<Deduced> {};

template <typename Deduced, typename Callable, typename... Arguments>
  requires std::invocable<Callable &, Arguments...>
struct returned_deduction<Deduced, Callable, Arguments...>
    : std::type_identity<refined<
          std::remove_cvref_t<std::invoke_result_t<Callable &, Arguments...>>,
          Deduced>> {};

// The type of a characteristic returned by a callable of the arguments, by
// value or by reference.
template <typename Deduced, typename Callable, typename... Arguments>
using returned = returned_deduction<Deduced, Callable, Arguments...>::type;

// The estimate uncertainty stores every element its prediction fills. One of
// the deduced type holds any value.
template <typename Filter>
[[nodiscard]] consteval auto stores_prediction() -> bool {
  using state = Filter::state;
  using estimate_uncertainty = Filter::estimate_uncertainty;

  if constexpr (std::same_as<estimate_uncertainty, ᴀʙᵀ<state, state>>) {
    return true;
  } else if constexpr (not has_state_transition_member<Filter>) {
    return requires(Filter filter) {
      estimate_uncertainty{filter.p + filter.q};
    };
  } else if constexpr (not has_process_uncertainty_member<Filter>) {
    return requires(Filter filter) {
      estimate_uncertainty{filter.f * filter.p * t(filter.f)};
    };
  } else {
    return requires(Filter filter) {
      estimate_uncertainty{filter.f * filter.p * t(filter.f) + filter.q};
    };
  }
}

// The estimate uncertainty stores every element its update fills, those of
// P - K.S.Kᵀ whatever the update form, though the inverses of the information
// form may fill more. One of the deduced type holds any value.
template <typename Filter>
[[nodiscard]] consteval auto stores_update() -> bool {
  using state = Filter::state;
  using estimate_uncertainty = Filter::estimate_uncertainty;

  if constexpr (std::same_as<estimate_uncertainty, ᴀʙᵀ<state, state>>) {
    return true;
  } else {
    return requires(Filter filter) {
      estimate_uncertainty{filter.p - filter.k * filter.s * t(filter.k)};
    };
  }
}
} // namespace fcarouge::kalman_filter::internal

#endif // FCAROUGE_KALMAN_FILTER_INTERNAL_STRUCTURE_HPP
