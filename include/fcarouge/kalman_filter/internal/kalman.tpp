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

#ifndef FCAROUGE_KALMAN_FILTER_INTERNAL_KALMAN_TPP
#define FCAROUGE_KALMAN_FILTER_INTERNAL_KALMAN_TPP

#include <cstddef>
#include <tuple>

namespace fcarouge {
template <typename Filter>
template <typename... Arguments>
  requires kf::declares<Filter, Arguments...>
constexpr kalman<Filter>::kalman(Arguments... arguments)
    : filter{kf::deducer<Filter>(arguments...)} {}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::x(this auto &&self,
                                           const auto &...values)
  requires(
      kf::has_state<Filter> &&
      kf::sets<decltype(self), typename Filter::state, decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.x = typename Filter::state{values...};
  }
  //! @todo A conditional no_discard would be nice here.
  return kf::read<decltype(self)>(self.filter.x);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::z(this auto &&self,
                                           const auto &...values)
  requires(
      kf::has_output<Filter> &&
      kf::sets<decltype(self), typename Filter::output, decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.z = typename Filter::output{values...};
  }
  return kf::read<decltype(self)>(self.filter.z);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::u(this auto &&self,
                                           const auto &...values)
  requires(
      kf::has_input<Filter> &&
      kf::sets<decltype(self), typename Filter::input, decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.u = typename Filter::input{values...};
  }
  return kf::read<decltype(self)>(self.filter.u);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::p(this auto &&self,
                                           const auto &...values)
  requires(kf::has_estimate_uncertainty<Filter> &&
           kf::sets<decltype(self), typename Filter::estimate_uncertainty,
                    decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.p = typename Filter::estimate_uncertainty{values...};
  }
  return kf::read<decltype(self)>(self.filter.p);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::q(this auto &&self,
                                           const auto &...values)
  requires(kf::has_process_uncertainty<Filter> &&
           (sizeof...(values) == 0 ||
            kf::sets_value<decltype(self), typename Filter::process_uncertainty,
                           decltype(values)...> ||
            kf::replaces<decltype(self), decltype(Filter::noise_process_q),
                         decltype(values)...>))
{
  if constexpr (sizeof...(values)) {
    if constexpr (kf::initializes<typename Filter::process_uncertainty,
                                  decltype(values)...>) {
      self.filter.q = typename Filter::process_uncertainty{values...};
    } else {
      kf::assign(self.filter.noise_process_q, values...);
    }
  }
  return kf::read<decltype(self)>(self.filter.q);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::r(this auto &&self,
                                           const auto &...values)
  requires(kf::has_output_uncertainty<Filter> &&
           (sizeof...(values) == 0 ||
            kf::sets_value<decltype(self), typename Filter::output_uncertainty,
                           decltype(values)...> ||
            kf::replaces<decltype(self), decltype(Filter::noise_observation_r),
                         decltype(values)...>))
{
  if constexpr (sizeof...(values)) {
    if constexpr (kf::initializes<typename Filter::output_uncertainty,
                                  decltype(values)...>) {
      self.filter.r = typename Filter::output_uncertainty{values...};
    } else {
      kf::assign(self.filter.noise_observation_r, values...);
    }
  }
  return kf::read<decltype(self)>(self.filter.r);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::f(this auto &&self,
                                           const auto &...values)
  requires(kf::has_state_transition<Filter> &&
           (sizeof...(values) == 0 ||
            kf::sets_value<decltype(self), typename Filter::state_transition,
                           decltype(values)...> ||
            kf::replaces<decltype(self), decltype(Filter::transition_state_f),
                         decltype(values)...>))
{
  if constexpr (sizeof...(values)) {
    if constexpr (kf::initializes<typename Filter::state_transition,
                                  decltype(values)...>) {
      self.filter.f = typename Filter::state_transition{values...};
    } else {
      kf::assign(self.filter.transition_state_f, values...);
    }
  }
  return kf::read<decltype(self)>(self.filter.f);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::h(this auto &&self,
                                           const auto &...values)
  requires(kf::has_output_model<Filter> &&
           (sizeof...(values) == 0 ||
            kf::sets_value<decltype(self), typename Filter::output_model,
                           decltype(values)...> ||
            kf::replaces<decltype(self), decltype(Filter::observation_state_h),
                         decltype(values)...>))
{
  if constexpr (sizeof...(values)) {
    if constexpr (kf::initializes<typename Filter::output_model,
                                  decltype(values)...>) {
      self.filter.h = typename Filter::output_model{values...};
    } else {
      kf::assign(self.filter.observation_state_h, values...);
    }
  }
  return kf::read<decltype(self)>(self.filter.h);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::g(this auto &&self,
                                           const auto &...values)
  requires(kf::has_input_control<Filter> &&
           (sizeof...(values) == 0 ||
            kf::sets_value<decltype(self), typename Filter::input_control,
                           decltype(values)...> ||
            kf::replaces<decltype(self), decltype(Filter::transition_control_g),
                         decltype(values)...>))
{
  if constexpr (sizeof...(values)) {
    if constexpr (kf::initializes<typename Filter::input_control,
                                  decltype(values)...>) {
      self.filter.g = typename Filter::input_control{values...};
    } else {
      kf::assign(self.filter.transition_control_g, values...);
    }
  }
  return kf::read<decltype(self)>(self.filter.g);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::k(this auto &&self,
                                           const auto &...values)
  requires(kf::has_gain<Filter> &&
           kf::sets<decltype(self), typename Filter::gain, decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.k = typename Filter::gain{values...};
  }
  return kf::read<decltype(self)>(self.filter.k);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::y(this auto &&self,
                                           const auto &...values)
  requires(kf::has_innovation<Filter> &&
           kf::sets<decltype(self), typename Filter::innovation,
                    decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.y = typename Filter::innovation{values...};
  }
  return kf::read<decltype(self)>(self.filter.y);
}

template <typename Filter>
constexpr decltype(auto) kalman<Filter>::s(this auto &&self,
                                           const auto &...values)
  requires(kf::has_innovation_uncertainty<Filter> &&
           kf::sets<decltype(self), typename Filter::innovation_uncertainty,
                    decltype(values)...>)
{
  if constexpr (sizeof...(values)) {
    self.filter.s = typename Filter::innovation_uncertainty{values...};
  }
  return kf::read<decltype(self)>(self.filter.s);
}

template <typename Filter>
constexpr void kalman<Filter>::predict(const auto &...arguments)
  requires requires(Filter &implementation) {
    implementation.predict(arguments...);
  }
{
  static_assert(kf::stores_prediction<Filter>(),
                "The estimate uncertainty does not store every element its "
                "prediction fills, which would be lost: declare it with them.");

  if constexpr (kf::stores_prediction<Filter>()) {
    filter.predict(arguments...);
  }
}

template <typename Filter>
template <std::size_t Position>
  requires(kf::has_prediction_argument<Filter, Position>)
[[nodiscard("The returned prediction argument is unexpectedly "
            "discarded.")]] constexpr auto
kalman<Filter>::predict() const {
  return std::get<Position>(filter.prediction_arguments);
}

template <typename Filter>
constexpr void kalman<Filter>::update(const auto &...arguments)
  requires requires(Filter &implementation) {
    implementation.update(arguments...);
  }
{
  static_assert(kf::stores_update<Filter>(),
                "The estimate uncertainty does not store every element its "
                "update fills, which would be lost: declare it with them.");

  if constexpr (kf::stores_update<Filter>()) {
    filter.update(arguments...);
  }
}

template <typename Filter>
template <std::size_t Position>
  requires(kf::has_update_argument<Filter, Position>)
[[nodiscard("The returned update argument is unexpectedly "
            "discarded.")]] constexpr auto
kalman<Filter>::update() const {
  return std::get<Position>(filter.update_arguments);
}
} // namespace fcarouge

#endif // FCAROUGE_KALMAN_FILTER_INTERNAL_KALMAN_TPP
