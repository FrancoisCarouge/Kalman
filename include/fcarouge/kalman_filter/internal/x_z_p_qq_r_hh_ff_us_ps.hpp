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

#ifndef FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_P_QQ_R_HH_FF_US_PS_HPP
#define FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_P_QQ_R_HH_FF_US_PS_HPP

#include "policy.hpp"
#include "structure.hpp"
#include "utility.hpp"

#include <tuple>
#include <utility>

namespace fcarouge::kalman_filter::internal {
// Helper template to support multiple pack deduction.
template <typename State, typename Output, typename, typename, typename,
          typename, typename, typename, typename, typename = policies<>,
          typename = ᴀʙᵀ<State, State>, typename = ᴀʙᵀ<Output, Output>>
struct x_z_p_qq_r_hh_ff_us_ps final {};

// The extended filter linearized about the state estimate entering each stage:
// the output model H is computed from the state and the update arguments, the
// state transition F and the process uncertainty Q from the state and the
// prediction arguments.
template <typename State, typename Output, typename... UpdateTypes,
          typename... PredictionTypes, typename NoiseProcess,
          typename ObservationState, typename TransitionState,
          typename Transition, typename Observation, typename Policies,
          typename EstimateUncertainty, typename OutputUncertainty>
struct x_z_p_qq_r_hh_ff_us_ps<
    State, Output, std::tuple<UpdateTypes...>, std::tuple<PredictionTypes...>,
    NoiseProcess, ObservationState, TransitionState, Transition, Observation,
    Policies, EstimateUncertainty, OutputUncertainty> {
  using state = State;
  using output = Output;
  using estimate_uncertainty = EstimateUncertainty;
  using process_uncertainty = returned<ᴀʙᵀ<state, state>, NoiseProcess, state &,
                                       const PredictionTypes &...>;
  using output_uncertainty = OutputUncertainty;
  using state_transition =
      returned<evaluate<quotient<state, state>>, TransitionState, state &,
               const PredictionTypes &...>;
  using output_model =
      returned<evaluate<quotient<output, state>>, ObservationState, state &,
               const UpdateTypes &...>;
  using innovation = output;
  using noise_process_function = NoiseProcess;
  using observation_state_function = ObservationState;
  using transition_state_function = TransitionState;
  using transition_function = Transition;
  using observation_function = Observation;
  using update_types = std::tuple<UpdateTypes...>;
  using prediction_types = std::tuple<PredictionTypes...>;

  [[no_unique_address]] Policies policies{};
  state x{make_zero<state>()};
  estimate_uncertainty p{make_one<estimate_uncertainty>()};
  noise_process_function noise_process_q;
  output_uncertainty r{make_zero<output_uncertainty>()};
  observation_state_function observation_state_h;
  transition_state_function transition_state_f;
  transition_function transition;
  observation_function observation;

  process_uncertainty q{make_zero<process_uncertainty>()};
  output_model h{make_zero<output_model>()};
  state_transition f{make_zero<state_transition>()};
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
    h = observation_state_h(x, update_pack...);
    s = innovation_uncertainty{h * p * t(h) + r};
    k = p * t(h) / s;
    y = z - observation(x, update_pack...);
    x = state{x + k * y};
    update_estimate_uncertainty(policies, p, i, k, h, r, s);
  }

  constexpr void predict(const PredictionTypes &...prediction_pack) {
    prediction_arguments = {prediction_pack...};
    // The state transition F is the Jacobian and Q the process uncertainty at
    // the state estimate before the prediction, computed ahead of the state
    // propagation.
    f = transition_state_f(x, prediction_pack...);
    q = noise_process_q(x, prediction_pack...);
    x = transition(x, prediction_pack...);
    p = estimate_uncertainty{f * p * t(f) + q};
    condition(policies, p);
  }
};
} // namespace fcarouge::kalman_filter::internal

#endif // FCAROUGE_KALMAN_FILTER_INTERNAL_X_Z_P_QQ_R_HH_FF_US_PS_HPP
