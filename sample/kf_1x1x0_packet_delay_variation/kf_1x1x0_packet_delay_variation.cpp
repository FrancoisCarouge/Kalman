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

#include "fcarouge/kalman.hpp"
#include "fcarouge/kalman_mp_units.hpp"
#include "fcarouge/realtime.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>

#include <mp-units/math.h>
#include <mp-units/systems/isq/space_and_time.h>
#include <mp-units/systems/si.h>

namespace fcarouge::sample {
namespace {
//! @brief The variation of the delay between two groups of packets: the time
//! between their arrivals, less the time between their departures.
//!
//! @details Positive when a queue grows on the path, negative when it empties.
//! A quantity kind of its own, never taken for a duration, though they share
//! their unit: they convert only explicitly.
constexpr struct delay_variation
    : mp_units::quantity_spec<mp_units::isq::time, mp_units::strict_kind> {
} delay_variation;

using mp_units::si::unit_symbols::ms;

using duration = mp_units::quantity<mp_units::isq::time[ms]>;
using variation = mp_units::quantity<delay_variation[ms]>;
using variance = mp_units::quantity<pow<2>(delay_variation[ms])>;

//! Detecting the congestion of a network from the variation of its delay.
//!
//! @par Credit
//! The arrival-time filter of the Google congestion control for real-time
//! communication, by Stefan Holmer, Henrik Lundin, Gaetano Carlucci, Luca De
//! Cicco, and Saverio Mascolo @cite holmer2016, sections 5.1 and 5.3, written
//! from its equations.
//!
//! @see https://datatracker.ietf.org/doc/html/draft-ietf-rmcat-gcc-02
//! @see @cite carlucci2016, the design and analysis of the congestion control,
//! https://doi.org/10.1145/2910017.2910605
//!
//! @details A video call sends an image every 33 ms, as a group of packets.
//! When a link of the network carries less than the call sends, the packets
//! wait in the queue of its router, each group longer than the one before. The
//! delay itself cannot be measured, because the clocks of the sender and the
//! receiver differ. Its variation can: the time between the arrivals of two
//! groups, less the time between their departures.
//!
//! @image html kf_1x1x0_packet_delay_variation_layout.svg
//!
//! The state X is the variation of the delay [ms], constant but for its process
//! uncertainty: zero on a clear path, positive when a queue grows, negative
//! when it empties. A single measurement tells little: the jitter of the
//! network moves it about as much as the queue does.
//!
//! The jitter differs from one network to another, so the filter learns its
//! variance, the output uncertainty R [ms^2], from the innovation, between the
//! prediction and the update: an average of the squared innovations, the last
//! one weighing 1% at thirty groups per second. An innovation beyond three
//! deviations counts for three: a late group does not pass for jitter. The
//! limit holds for both signs, where the IETF draft names only the positive
//! one, as the variation that follows a late group is as negative.
//!
//! In the plotted run, the path is clear for ten seconds, but for a group 30 ms
//! late, which moves the estimate by 0.5 ms until the next group. Then the
//! queue grows by 3 ms with each group, for four seconds. The estimate exceeds
//! three of its standard deviations after 0.8 s, when the queue delays the
//! packets by 72 ms. It lags the variation, reaching 2.3 ms of the 3 ms: until
//! the estimate catches up, the filter also takes the change for jitter, and
//! its gain falls. Then the queue empties, and the estimate turns negative:
//!
//! @image html kf_1x1x0_packet_delay_variation.svg
//!
//! @include{doc} kf_1x1x0_packet_delay_variation_benchmark.md
//!
//! @example kf_1x1x0_packet_delay_variation.cpp
[[maybe_unused]] const auto sample{[] -> int {
  // A 1x1x0 filter, constant system dynamic model.
  kalman filter{
      // The state X: the path is initially presumed clear.
      state{0. * delay_variation[ms]},
      // The output Z: the measured variation of the delay [ms].
      output<variation>,
      // The estimate uncertainty P: the initial value e(0) of the IETF draft.
      estimate_uncertainty{0.1 * pow<2>(delay_variation[ms])},
      // The process uncertainty Q: how much the variation changes from one
      // group to the next, the value q of the IETF draft.
      process_uncertainty{0.001 * pow<2>(delay_variation[ms])},
      // The output uncertainty R: the jitter, its minimum until learned.
      output_uncertainty{1. * pow<2>(delay_variation[ms])}};

  // The variance of the jitter, the output uncertainty R, learned from the
  // innovation: what the prediction missed is mostly jitter. The variance moves
  // toward the squared innovation by 1% at thirty groups per second, and more
  // when they are further apart. An innovation beyond three deviations counts
  // for three, and the variance never falls below 1 ms^2.
  const auto jitter{[](variance previous, variation innovation,
                       duration interval) -> variance {
    constexpr variance minimum{1. * pow<2>(delay_variation[ms])};
    constexpr duration period{1000. / 30. * ms};
    // The filter coefficient chi of the IETF draft, from its range of 0.001
    // to 0.1.
    constexpr double weight{0.01};
    const double memory{std::pow(
        1. - weight, (interval / period).numerical_value_in(mp_units::one))};
    const variance square{
        std::min<variance>(innovation * innovation, 9. * previous)};
    return std::max<variance>((memory * previous) + ((1. - memory) * square),
                              minimum);
  }};

  const auto seed{[] -> std::random_device::result_type {
    const not_realtime opt_out;
    return std::random_device{}();
  }()};
  // The jitter, a normal sequence. Plots are of the seed 1 with LLVM.
  std::minstd_rand engine{seed};
  std::normal_distribution distribution{0., 1.5};
  const auto noise{[&] -> duration { return distribution(engine) * ms; }};

  // Thirty groups per second. The congestion fills the queue for four seconds.
  constexpr duration interval{1000. / 30. * ms};
  constexpr int late_group{150};
  constexpr int congestion_begin{300};
  constexpr int congestion_end{420};
  constexpr int queue_empty{540};
  constexpr int groups{720};
  constexpr duration lateness{30. * ms};
  constexpr duration queue_change{3. * ms};
  duration queue{0. * ms};
  duration last_delay{noise()};

  for (int group{1}; group <= groups; ++group) {
    if (group > congestion_begin && group <= congestion_end) {
      queue += queue_change;
    } else if (group > congestion_end && group <= queue_empty) {
      queue -= queue_change;
    }

    // The delays are relative to that of an empty queue, which cancels out.
    duration group_delay{queue + noise()};
    if (group == late_group) {
      group_delay += lateness;
    }

    const variation measured{delay_variation(group_delay - last_delay)};
    last_delay = group_delay;

    filter.predict();
    filter.r(jitter(filter.r(), measured - filter.x(), interval));
    filter.update(measured);

    const variation estimate{filter.x()};
    const variation deviation{sqrt(filter.p())};

    if (group == late_group) {
      assert(abs(estimate) < 1. * delay_variation[ms] &&
             "A group late by 30 ms barely moves the estimate.");
    }

    if (group == congestion_begin) {
      const variation learned{sqrt(filter.r())};
      assert(1.2 * delay_variation[ms] < learned &&
             learned < 3.5 * delay_variation[ms] &&
             "The filter learns the jitter: 2.1 ms, that of two groups.");
      assert(abs(estimate) < 3. * deviation && "The path is clear.");
    }

    if (group == congestion_end) {
      assert(estimate > 3. * deviation && "The queue grows.");
    }

    if (group == queue_empty) {
      assert(estimate < 0. * delay_variation[ms] && "The queue empties.");
    }
  }

  assert(abs(filter.x()) < 0.5 * delay_variation[ms] &&
         "The path is clear again.");

  return 0;
}()};
} // namespace
} // namespace fcarouge::sample
