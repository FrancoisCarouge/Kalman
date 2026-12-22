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
#include "fcarouge/linalg.hpp"
#include "fcarouge/realtime.hpp"

#include <cassert>
#include <random>
#include <tuple>

#include <mp-units/math.h>
#include <mp-units/systems/isq/space_and_time.h>
#include <mp-units/systems/si.h>

namespace fcarouge::sample {
namespace {
//! @name The Clock Quantities
//!
//! @brief Quantity kinds of their own, so that a steering is never taken for a
//! frequency deviation, nor a time deviation for a duration, though each pair
//! shares its unit.
//!
//! @details The frequency deviation and the steering are fractional, relative
//! to the nominal frequency as in the references, so that they hold for a clock
//! of any frequency.
//! @{
constexpr struct time_deviation
    : mp_units::quantity_spec<mp_units::isq::time, mp_units::strict_kind> {
} time_deviation;
constexpr struct frequency_deviation
    : mp_units::quantity_spec<mp_units::dimensionless,
                              time_deviation / mp_units::isq::time,
                              mp_units::strict_kind> {
} frequency_deviation;
constexpr struct aging
    : mp_units::quantity_spec<frequency_deviation / mp_units::isq::time,
                              mp_units::strict_kind> {
} aging;
constexpr struct steering
    : mp_units::quantity_spec<mp_units::dimensionless,
                              time_deviation / mp_units::isq::time,
                              mp_units::strict_kind> {
} steering;
//! @}

using mp_units::one;
using mp_units::quantity;
using mp_units::si::unit_symbols::d;
using mp_units::si::unit_symbols::ns;
using mp_units::si::unit_symbols::s;
using mp_units::si::unit_symbols::s2;
using mp_units::si::unit_symbols::s3;

using duration = quantity<mp_units::isq::time[s]>;
using deviation = quantity<time_deviation[s]>;
using frequency = quantity<frequency_deviation[one]>;
using command = quantity<steering[one]>;
//! @brief The quantity common to the frequency deviation and the steering [1].
using ratio = quantity<mp_units::dimensionless[one]>;

template <typename... Types>
using vector =
    typed_sparse_column_vector<double, sparse::dense<sizeof...(Types), 1>,
                               Types...>;
//! @brief The clock's error, the state X: its time deviation [s], frequency
//! deviation [1], and aging [s^-1].
using clock_error = vector<deviation, frequency, quantity<aging[one / s]>>;
//! @brief The comparison, the output Z: the time deviation measured against the
//! pulse of the receiver [s].
using comparison = vector<deviation>;
//! @brief The reciprocals of the error elements, the column indexes of the
//! derivatives by the error, F and H.
//!
//! @details An element of a typed matrix is the product of its row and column
//! indexes: by these reciprocals, an element of F or H is the derivative of its
//! row by an error element, in its unit. They are written out because naming
//! the sparsity pattern of a matrix names its whole type, which the filter
//! would otherwise deduce.
using reciprocal_error = std::tuple<quantity<one / time_deviation[s]>,
                                    quantity<one / frequency_deviation[one]>,
                                    quantity<one / aging[one / s]>>;
//! @brief A covariance of the error: the element of a row and a column is the
//! product of the error elements they index.
template <auto Pattern>
using covariance =
    typed_sparse_matrix<double, Pattern, clock_error::row_indexes,
                        clock_error::row_indexes>;
//! @brief The covariance of independent errors, such as the initial ones.
using independent_covariance = covariance<sparse::diagonal<3>>;
//! @brief The covariance of correlated errors: each deviation integrates the
//! next one, and its error with it.
using error_covariance = covariance<sparse::dense<3, 3>>;
//! @brief The state transition F: the derivatives of the error by the error.
//! The elements below its diagonal are structural zeros: they take no memory
//! nor operation, and writing one does not compile.
using error_transition =
    typed_sparse_matrix<double, sparse::upper_triangular<3>,
                        clock_error::row_indexes, reciprocal_error>;
//! @brief The output model H: the derivatives of the comparison by the error.
using comparison_model =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<1, 3>, {{0}}},
                        comparison::row_indexes, reciprocal_error>;
//! @brief The input control G: the derivatives of the error by the steering.
using steering_control =
    typed_sparse_matrix<double, sparse::pattern{sparse::shape<3, 1>, {{0}}},
                        clock_error::row_indexes,
                        std::tuple<quantity<one / steering[one]>>>;

//! @brief Disciplining a rubidium clock to GPS, through an outage.
//!
//! @par Credit
//! The three-state clock model of Cristina Zucca and Patrizia Tavella, with
//! their white frequency noise of a rubidium clock, written from the equations
//! of their publications.
//!
//! @see Cristina Zucca, Patrizia Tavella, The Clock Model and Its Relationship
//! with the Allan and Related Variances, IEEE Transactions on Ultrasonics,
//! Ferroelectrics, and Frequency Control, 52(2), 2005, pages 289-296,
//! https://doi.org/10.1109/TUFFC.2005.1406554
//! @see Cristina Zucca, Patrizia Tavella, A Mathematical Model for the Atomic
//! Clock Error in Case of Jumps, Metrologia, 52(4), 2015, pages 514-521,
//! equations 1, 13, 15, and 24, https://doi.org/10.1088/0026-1394/52/4/514,
//! https://arxiv.org/abs/1506.01080
//! @see A. J. Van Dierendonck, J. B. McGraw, R. Grover Brown, Relationship
//! Between Allan Variances and Kalman Filter Parameters, Proceedings of the
//! 16th Annual Precise Time and Time Interval Applications and Planning
//! Meeting, 1984, https://ntrs.nasa.gov/citations/19850020926
//!
//! @details A GPS receiver gives a pulse every second, exact over days but
//! noisy from one pulse to the next. A rubidium clock is the opposite: smooth,
//! but its frequency is slightly off and slowly ages. A disciplined clock
//! combines both. Every 100 s, the filter compares the clock to the receiver
//! and estimates the clock's time deviation x [s], frequency deviation y [1],
//! and aging d [s^-1]. The frequency deviation is relative to the nominal
//! frequency, without unit: a clock with y = 1e-9 gains a nanosecond every
//! second. The estimate steers the clock's frequency by u [1], the input:
//!
//! @image html kf_3x1x1_disciplined_clock_unit_layout.svg
//!
//! Over a time step τ, each deviation integrates the next one:
//! - x ← x + y τ + d τ^2 / 2 + u τ.
//! - y ← y + d τ.
//! - d ← d.
//!
//! The steering takes the place of the constant frequency μ1 of the reference.
//! Independent white noises of densities σ1^2, σ2^2, and σ3^2 drive the three
//! equations. Their integral over the step is the process uncertainty Q, in
//! closed form. The first two densities are read from a clock's Allan variance:
//! σ1^2 / τ for the white frequency noise, and σ2^2 τ / 3 for the random walk
//! of the frequency.
//!
//! Seven of the fifteen elements of the state transition F, output model H, and
//! input control G are zeros, known before the program runs. Each matrix has a
//! compile-time sparsity pattern, and neither stores nor multiplies its zeros.
//! The estimate uncertainty P starts diagonal, and the first prediction fills
//! it: the aging's error alone reaches every element of F P F^T. The process
//! uncertainty Q is full for the same reason.
//!
//! After four days, the receiver loses GPS for two days. Without an output to
//! update with, the filter only predicts: the holdover. It keeps steering from
//! its estimated frequency deviation and aging, and its estimate uncertainty
//! tells how far the time may have drifted: 12 ns, one standard deviation. A
//! clock holding its last steering instead ignores the aging, and drifts by
//! about d t^2 / 2, 0.35 μs. When GPS returns, the gain of the time deviation
//! jumps to 0.6, from 0.0075 before the outage: the filter trusts the first
//! pulse more than its own prediction.
//!
//! @image html kf_3x1x1_disciplined_clock_unit.svg
//!
//! @include{doc} kf_3x1x1_disciplined_clock_unit_benchmark.md
//!
//! @example kf_3x1x1_disciplined_clock_unit.cpp
[[maybe_unused]] const auto sample{[] -> int {
  constexpr duration time_step{100. * s};
  // The time over which the steering removes the estimated time deviation.
  constexpr duration steering_time{1000. * s};
  // The noise of the receiver's pulse.
  constexpr deviation pulse_deviation{time_deviation(10. * ns)};
  // The densities of the noises: the white frequency noise σ1^2 of the
  // reference, the random walks of the frequency σ2^2 and of the aging σ3^2.
  constexpr auto white_frequency{5e-12 * 5e-12 * s};
  constexpr auto frequency_walk{1e-16 * 1e-16 / s};
  constexpr auto aging_walk{1e-21 * 1e-21 / s3};

  // A 3x1x1 filter, constant aging dynamic model, steered.
  kalman filter{
      // The state X: the clock is initially presumed perfect.
      state{clock_error{time_deviation(0. * s), frequency_deviation(0. * one),
                        aging(0. / s)}},
      // The output Z: the time deviation from the pulse [s].
      output<comparison>,
      // The input U: the steering of the clock's frequency [1].
      input<command>,
      // The estimate uncertainty P: 1 μs, 1e-10, and 5e-17 s^-1, squared.
      // Initially independent, the errors correlate from the first prediction.
      estimate_uncertainty{[] -> independent_covariance {
        independent_covariance value;
        value.at<0, 0>(pow<2>(time_deviation)(1e-12 * s2));
        value.at<1, 1>(pow<2>(frequency_deviation)(1e-20 * one));
        value.at<2, 2>(pow<2>(aging)(25e-34 / s2));
        return value;
      }()},
      // The process uncertainty Q: the noises integrated over the time step.
      process_uncertainty{[&] -> error_covariance {
        const auto time_frequency{(frequency_walk * pow<2>(time_step) / 2.) +
                                  (aging_walk * pow<4>(time_step) / 8.)};
        const auto time_aging{aging_walk * pow<3>(time_step) / 6.};
        const auto frequency_aging{aging_walk * pow<2>(time_step) / 2.};
        error_covariance value;
        value.at<0, 0>(
            pow<2>(time_deviation)((white_frequency * time_step) +
                                   (frequency_walk * pow<3>(time_step) / 3.) +
                                   (aging_walk * pow<5>(time_step) / 20.)));
        value.at<0, 1>((time_deviation * frequency_deviation)(time_frequency));
        value.at<0, 2>((time_deviation * aging)(time_aging));
        value.at<1, 0>((frequency_deviation * time_deviation)(time_frequency));
        value.at<1, 1>(
            pow<2>(frequency_deviation)((frequency_walk * time_step) +
                                        (aging_walk * pow<3>(time_step) / 3.)));
        value.at<1, 2>((frequency_deviation * aging)(frequency_aging));
        value.at<2, 0>((aging * time_deviation)(time_aging));
        value.at<2, 1>((aging * frequency_deviation)(frequency_aging));
        value.at<2, 2>(pow<2>(aging)(aging_walk * time_step));
        return value;
      }()},
      // The output uncertainty R [s^2]:
      output_uncertainty{pow<2>(pulse_deviation)},
      // The output model H: the pulse measures the time deviation only.
      output_model{[] -> comparison_model {
        comparison_model value;
        value.at<0>(1.);
        return value;
      }()},
      // The state transition F: each deviation integrates the next one.
      state_transition{[&] -> error_transition {
        error_transition value;
        value.at<0, 0>(1.);
        value.at<0, 1>((time_deviation / frequency_deviation)(time_step));
        value.at<0, 2>((time_deviation / aging)(pow<2>(time_step) / 2.));
        value.at<1, 1>(1.);
        value.at<1, 2>((frequency_deviation / aging)(time_step));
        value.at<2, 2>(1.);
        return value;
      }()},
      // The input control G: the steering adds to the clock's frequency.
      input_control{[&] -> steering_control {
        steering_control value;
        value.at<0>((time_deviation / steering)(time_step));
        return value;
      }()}};

  // The seed of the noises, from the system's entropy source: a blocking
  // input-output operation, out of the real-time verification.
  const auto seed{[] -> std::random_device::result_type {
    const not_realtime opt_out;
    return std::random_device{}();
  }()};
  // The noises, a standard normal sequence. The plots are of the seed 1, with
  // the LLVM C++ standard library: the sequence of a seed varies across
  // standard libraries.
  std::minstd_rand engine{seed};
  std::normal_distribution distribution{0., 1.};
  const auto noise{[&] -> double { return distribution(engine); }};

  // The true error of the clock, steered by the filter, and of the same clock
  // holding its last steering during the outage.
  clock_error steered{time_deviation(500. * ns),
                      frequency_deviation(5e-11 * one), aging(2e-12 / d)};
  clock_error held{steered};
  command held_command{steering(0. * one)};

  constexpr int steps_per_day{864};
  constexpr int outage_begin{4 * steps_per_day};
  constexpr int outage_end{6 * steps_per_day};
  constexpr int steps{7 * steps_per_day};
  auto squared_deviations{pow<2>(time_deviation)(0. * s2)};

  for (int step{1}; step <= steps; ++step) {
    // Over the next step, the steering cancels the estimated frequency
    // deviation, at the middle of the step, and removes a part of the
    // estimated time deviation.
    const clock_error estimate{filter.x()};
    const frequency frequency_error{
        estimate.at<1>() +
        frequency_deviation(estimate.at<2>() * time_step / 2.) +
        frequency_deviation(estimate.at<0>() / steering_time)};
    const command steer{steering(-ratio{frequency_error})};
    if (step <= outage_begin) {
      held_command = steer;
    }

    // The noises of the clock over the step. Their correlations, in Q, are
    // negligible over a step this short.
    const clock_error disturbance{
        time_deviation(sqrt(white_frequency * time_step) * noise()),
        frequency_deviation(sqrt(frequency_walk * time_step) * noise()),
        aging(sqrt(aging_walk * time_step) * noise())};
    steered = filter.f() * steered + filter.g() * steer + disturbance;
    held = filter.f() * held + filter.g() * held_command + disturbance;

    filter.predict(steer);

    // The receiver has no pulse to compare to during the outage.
    if (step <= outage_begin || step > outage_end) {
      filter.update(steered.at<0>() + (pulse_deviation * noise()));
    }

    if (step == outage_begin) {
      const ratio time_gain{filter.k().at<0>()};
      assert(abs(time_gain - ratio{0.0075 * one}) < ratio{0.0001 * one} &&
             "The gain of the time deviation settles to 0.0075.");
    }

    if (step == outage_end + 1) {
      const ratio time_gain{filter.k().at<0>()};
      assert(abs(time_gain - ratio{0.6 * one}) < ratio{0.01 * one} &&
             "The gain of the time deviation jumps to 0.6 when GPS returns.");
    }

    // After a day, the clock has settled.
    if (step > steps_per_day && step <= outage_begin) {
      squared_deviations += pow<2>(steered.at<0>());
    }

    if (step == outage_end) {
      const deviation uncertainty{sqrt(filter.p().at<0, 0>())};
      assert(abs(uncertainty - time_deviation(12.1 * ns)) <
                 time_deviation(0.1 * ns) &&
             "The estimate uncertainty grows to 12 ns over the outage.");
      assert(abs(steered.at<0>()) < 5. * uncertainty &&
             "The steered clock drifts within its estimate uncertainty.");
      assert(abs(held.at<0>()) > time_deviation(100. * ns) &&
             "The clock holding its last steering drifts with its aging.");
    }
  }

  const deviation disciplined{
      sqrt(squared_deviations / (outage_begin - steps_per_day))};
  assert(disciplined < 0.5 * pulse_deviation &&
         "The disciplined clock is steadier than the pulses.");
  assert(abs(steered.at<0>()) < pulse_deviation &&
         "The clock recovers from the outage.");

  return 0;
}()};
} // namespace
} // namespace fcarouge::sample
