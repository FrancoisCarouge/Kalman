#!/usr/bin/gnuplot
# Kalman Filter
# Version 0.7.0
# https://github.com/FrancoisCarouge/Kalman

# SPDX-License-Identifier: Unlicense

# This is free and unencumbered software released into the public domain.

# Anyone is free to copy, modify, publish, use, compile, sell, or
# distribute this software, either in source code form or as a compiled
# binary, for any purpose, commercial or non-commercial, and by any
# means.

# In jurisdictions that recognize copyright laws, the author or authors
# of this software dedicate any and all copyright interest in the
# software to the public domain. We make this dedication for the benefit
# of the public at large and to the detriment of our heirs and
# successors. We intend this dedication to be an overt act of
# relinquishment in perpetuity of all present and future rights to this
# software under copyright law.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
# OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
# ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
# OTHER DEALINGS IN THE SOFTWARE.

# For more information, please refer to <https://unlicense.org>

set terminal svg enhanced background rgb "white" size 720,1440
set datafile separator ","
set output "kalman/sample/kf_3x1x1_disciplined_clock_unit/kf_3x1x1_disciplined_clock_unit.svg"
set timestamp
set grid
set key bmargin center horizontal

DATA = "/tmp/kalman/kf_3x1x1_disciplined_clock_unit.csv"

# Each row is a step of the filter, one in six. The pulse and the gain are
# missing during the outage, without an update.
set multiplot layout 3,1

set xlabel "Time (d)"
set xrange [0:7]
set xtics 1
set object 1 rectangle from 4, graph 0 to 6, graph 1 behind fillcolor rgb "#fff3d6" fillstyle solid noborder
set label 1 "GPS outage" at 4.1, graph 0.94

# The clock holding its last steering ignores its aging. The clock steered by
# the filter drifts within the uncertainty of its estimate.
set title "{/:Bold Sample 3x1x1 Disciplined Clock}\nTime Deviation"
set ylabel "Time Deviation (ns)"
set yrange [-50:200]
plot DATA using 1:(-3 * $5):(3 * $5) with filledcurves fillcolor rgb "#cccccc" fillstyle solid noborder title "±3σ", \
  DATA using 1:($1 < 4 || $1 > 6 ? $2 : NaN) with points pointtype 7 pointsize 0.2 linecolor rgb "#999999" title "GPS Pulse", \
  DATA using ($1 >= 4 && $1 <= 6 ? $1 : NaN):4 with lines linewidth 2 linecolor 2 title "Last Steering Held", \
  DATA using 1:3 with lines linewidth 2 linecolor 1 title "Steered by the Filter"

# The aging is never measured: the filter infers it from the time deviation.
set title "{/:Bold Sample 3x1x1 Disciplined Clock}\nAging"
set ylabel "Aging (10^{-12} per day)"
set yrange [0:4]
plot DATA using 1:(1e12 * ($7 - 3 * $8)):(1e12 * ($7 + 3 * $8)) with filledcurves fillcolor rgb "#cccccc" fillstyle solid noborder title "±3σ", \
  DATA using 1:(1e12 * $7) with lines linewidth 2 linecolor 1 title "Estimated Aging", \
  DATA using 1:(1e12 * $6) with lines dashtype 2 linewidth 2 linecolor rgb "#333333" title "True Aging"

# The gain weighs the pulse against the prediction: one trusts the pulse, zero
# the prediction.
set title "{/:Bold Sample 3x1x1 Disciplined Clock}\nGain of the Time Deviation"
set ylabel "Gain (logarithmic)"
set logscale y
set yrange [0.005:1]
set label 2 "0.6 at the\nfirst pulse" at 6.1, 0.6
plot DATA using ($1 < 4 ? $1 : NaN):9 with lines linewidth 2 linecolor 1 title "Gain", \
  DATA using ($1 > 6 ? $1 : NaN):9 with lines linewidth 2 linecolor 1 notitle
