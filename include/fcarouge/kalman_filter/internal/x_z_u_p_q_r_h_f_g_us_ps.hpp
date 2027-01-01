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

#ifndef FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_Q_R_H_F_G_US_PS_HPP
#define FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_Q_R_H_F_G_US_PS_HPP

#include "policy.hpp"
#include "structure.hpp"
#include "utility.hpp"

#include <tuple>
#include <utility>

namespace fcarouge::kalman_filter::internal {
// Helper template to support multiple pack deduction.
template <typename State, typename Output, typename Input, typename, typename,
          typename = policies<>, typename = ᴀʙᵀ<State, State>,
          typename = ᴀʙᵀ<State, State>, typename = ᴀʙᵀ<Output, Output>,
          typename = evaluate<quotient<Output, State>>,
          typename = evaluate<quotient<State, State>>,
          typename = evaluate<quotient<State, Input>>>
struct x_z_u_p_q_r_h_f_g_us_ps final {};

template <typename State, typename Output, typename Input,
          typename... UpdateTypes, typename... PredictionTypes,
          typename Policies, typename EstimateUncertainty,
          typename ProcessUncertainty, typename OutputUncertainty,
          typename OutputModel, typename StateTransition, typename InputControl>
struct x_z_u_p_q_r_h_f_g_us_ps<State, Output, Input, std::tuple<UpdateTypes...>,
                               std::tuple<PredictionTypes...>, Policies,
                               EstimateUncertainty, ProcessUncertainty,
                               OutputUncertainty, OutputModel, StateTransition,
                               InputControl> {
  using state = State;
  using output = Output;
  using input = Input;
  using estimate_uncertainty = EstimateUncertainty;
  using process_uncertainty = ProcessUncertainty;
  using output_uncertainty = OutputUncertainty;
  using state_transition = StateTransition;
  using output_model = OutputModel;
  using input_control = InputControl;
  using innovation = evaluate<difference<output, output>>;
  using update_types = std::tuple<UpdateTypes...>;
  using prediction_types = std::tuple<PredictionTypes...>;

  [[no_unique_address]] Policies policies{};
  state x{make_zero<state>()};
  estimate_uncertainty p{make_one<estimate_uncertainty>()};
  process_uncertainty q{make_zero<process_uncertainty>()};
  output_uncertainty r{make_zero<output_uncertainty>()};
  output_model h{make_one<output_model>()};
  state_transition f{make_one<state_transition>()};
  input_control g{make_one<input_control>()};
  input u{make_zero<input>()};
  using innovation_uncertainty =
      refined<decltype(h * p * t(h) + r), ᴀʙᵀ<output, output>>;
  using gain =
      refined<decltype(p * t(h) / std::declval<innovation_uncertainty &>()),
              evaluate<quotient<state, innovation>>>;
  gain k{make_zero<gain>()};
  innovation y{make_zero<innovation>()};
  innovation_uncertainty s{make_one<innovation_uncertainty>()};
  output z{make_zero<output>()};
  update_types update_arguments{};
  prediction_types prediction_arguments{};

  constexpr void update(const UpdateTypes &...update_pack, const auto &output_z,
                        const auto &...outputs_z)
    requires(
        list_initializes<output, decltype(output_z), decltype(outputs_z)...>)
  {
    const auto &i{make_one<evaluate<product<gain, output_model>>>()};

    update_arguments = {update_pack...};
    z = output{output_z, outputs_z...};
    s = h * p * t(h) + r;
    k = p * t(h) / s;
    y = z - h * x;
    x = x + k * y;
    update_estimate_uncertainty(policies, p, i, k, h, r, s);
  }

  //! @todo Add convertible requirements on input and output packs?
  constexpr void predict(const PredictionTypes &...prediction_pack,
                         const auto &input_u, const auto &...inputs_u)
    requires(list_initializes<input, decltype(input_u), decltype(inputs_u)...>)
  {
    prediction_arguments = {prediction_pack...};
    u = input{input_u, inputs_u...};
    x = f * x + g * u;
    p = f * p * t(f) + q;
    condition(policies, p);
  }
};
} // namespace fcarouge::kalman_filter::internal

#endif // FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_Q_R_H_F_G_US_PS_HPP
