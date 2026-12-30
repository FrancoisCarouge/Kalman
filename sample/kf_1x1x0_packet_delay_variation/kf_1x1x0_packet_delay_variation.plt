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
set output "kalman/sample/kf_1x1x0_packet_delay_variation/kf_1x1x0_packet_delay_variation.svg"
set timestamp
set grid
set key bmargin center horizontal

DATA = "/tmp/kalman/kf_1x1x0_packet_delay_variation.csv"

# Each row is a group of packets, thirty per second, of a simulated path.
set multiplot layout 3,1

set xlabel "Time (s)"
set xrange [0:24]
set xtics 2
set object 1 rectangle from 10, graph 0 to 14, graph 1 behind fillcolor rgb "#fff3d6" fillstyle solid noborder
set object 2 rectangle from 14, graph 0 to 18, graph 1 behind fillcolor rgb "#eef4fa" fillstyle solid noborder
set label 1 "Queue\ngrows" at 10.1, graph 0.94
set label 2 "Queue\nempties" at 14.1, graph 0.94

# The two variations of the late group, 30 ms then -30 ms, are out of the view.
set title "{/:Bold Sample 1x1x0 Packet Delay Variation}\nVariation of the Delay, Simulated Path"
set ylabel "Variation of the Delay (ms)"
set yrange [-10:14]
set arrow 1 from 5, 9.8 to 5, 1.2 linecolor rgb "#333333"
set label 3 "One group 30 ms late" at 5, 10.6 center
plot DATA using 1:4 with points pointtype 7 pointsize 0.2 linecolor rgb "#999999" title "Measurement Z", \
  DATA using 1:($5 - 3 * $6):($5 + 3 * $6) with filledcurves fillcolor rgb "#cccccc" fillstyle transparent solid 0.7 noborder title "Estimate ±3σ", \
  DATA using 1:3 with steps dashtype 2 linewidth 2 linecolor rgb "#333333" title "True Variation", \
  DATA using 1:5 with lines linewidth 2 linecolor 1 title "Estimated State X"
unset arrow 1
unset label 3

# The jitter of the variation is that of two groups, 1.5 √2 ms. A change of the
# variation is an innovation too, until the estimate has followed it: the
# learned deviation rises above the jitter.
set title "{/:Bold Sample 1x1x0 Packet Delay Variation}\nLearned Jitter"
set ylabel "Standard Deviation (ms)"
set yrange [0:4.5]
plot 1.5 * sqrt(2) with lines dashtype 2 linewidth 2 linecolor rgb "#333333" title "True Jitter", \
  DATA using 1:7 with lines linewidth 2 linecolor 2 title "Learned Jitter √R", \
  DATA using 1:6 with lines linewidth 2 linecolor 1 title "Estimate σ = √P"

# The larger the jitter learned, the less a measurement weighs.
set title "{/:Bold Sample 1x1x0 Packet Delay Variation}\nGain"
set ylabel "Gain K"
set yrange [0:0.1]
plot DATA using 1:8 with lines linewidth 2 linecolor 1 title "Gain K"
