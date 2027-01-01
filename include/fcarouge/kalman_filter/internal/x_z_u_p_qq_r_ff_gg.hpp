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

#ifndef FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_QQ_R_FF_GG_HPP
#define FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_QQ_R_FF_GG_HPP

#include "policy.hpp"
#include "structure.hpp"
#include "utility.hpp"

#include <tuple>
#include <utility>

namespace fcarouge::kalman_filter::internal {
template <typename State, typename Output, typename Input,
          typename NoiseProcess, typename TransitionState,
          typename TransitionControl, typename Policies = policies<>,
          typename EstimateUncertainty = ᴀʙᵀ<State, State>,
          typename OutputUncertainty = ᴀʙᵀ<Output, Output>>
struct x_z_u_p_qq_r_ff_gg {
  using state = State;
  using output = Output;
  using input = Input;
  using estimate_uncertainty = EstimateUncertainty;
  using process_uncertainty =
      returned<ᴀʙᵀ<state, state>, NoiseProcess, state &>;
  using output_uncertainty = OutputUncertainty;
  using state_transition =
      returned<evaluate<quotient<state, state>>, TransitionState, input &>;
  using output_model = evaluate<quotient<output, state>>;
  using input_control =
      returned<evaluate<quotient<state, input>>, TransitionControl>;
  using innovation = evaluate<difference<output, output>>;
  using transition_state_function = TransitionState;
  using noise_process_function = NoiseProcess;
  using transition_control_function = TransitionControl;
  using update_types = std::tuple<>;
  using prediction_types = std::tuple<>;

  [[no_unique_address]] Policies policies{};
  state x{make_zero<state>()};
  estimate_uncertainty p{make_one<estimate_uncertainty>()};
  noise_process_function noise_process_q;
  output_uncertainty r{make_zero<output_uncertainty>()};
  transition_state_function transition_state_f;
  transition_control_function transition_control_g;

  process_uncertainty q{make_zero<process_uncertainty>()};
  input u{make_zero<input>()};
  output_model h{make_one<output_model>()};
  state_transition f{make_zero<state_transition>()};
  input_control g{make_zero<input_control>()};
  using innovation_uncertainty =
      refined<decltype(h * p * t(h) + r), ᴀʙᵀ<output, output>>;
  using gain =
      refined<decltype(p * t(h) / std::declval<innovation_uncertainty &>()),
              evaluate<quotient<state, innovation>>>;
  gain k{make_zero<gain>()};
  innovation y{make_zero<innovation>()};
  innovation_uncertainty s{make_one<innovation_uncertainty>()};
  output z{make_zero<output>()};

  constexpr void update(const auto &output_z, const auto &...outputs_z)
    requires(
        list_initializes<output, decltype(output_z), decltype(outputs_z)...>)
  {
    const auto &i{make_one<evaluate<product<gain, output_model>>>()};

    z = output{output_z, outputs_z...};
    s = h * p * t(h) + r;
    k = p * t(h) / s;
    y = z - h * x;
    x = state{x + k * y};
    update_estimate_uncertainty(policies, p, i, k, h, r, s);
  }

  constexpr void predict(const auto &input_u, const auto &...inputs_u)
    requires(list_initializes<input, decltype(input_u), decltype(inputs_u)...>)
  {
    u = input{input_u, inputs_u...};
    f = transition_state_f(u);
    q = noise_process_q(x);
    g = transition_control_g();
    x = f * x + g * u;
    p = estimate_uncertainty{f * p * t(f) + q};
    condition(policies, p);
  }
};
} // namespace fcarouge::kalman_filter::internal

#endif // FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_U_P_QQ_R_FF_GG_HPP
