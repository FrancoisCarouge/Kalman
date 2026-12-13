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


# The time surfaces of the prediction and update of a form of filter over the
# state and swept dimensions, given the `data`, `output`, `form`, `backend`,
# `axis`, and `platform`.

set terminal svg enhanced background rgb "white" size 1200,520
set datafile separator ","
set output output
set grid
set grid ztics
set xlabel "State (count)"
set ylabel sprintf("%s (count)", axis)
set zlabel "Time (ns)" rotate by 90
set ticslevel 0
set xtics 2
set ytics 2
set view 60,330,1,1
set pm3d
set hidden3d
set key noautotitle
unset colorbox

set multiplot layout 1,2 title sprintf("{/:Bold Benchmark %s %s Dimensions}\n%s", backend, form, platform)

set title "Predict"
splot data using 1:2:3 with lines

set title "Update"
splot data using 1:2:6 with lines

unset multiplot
