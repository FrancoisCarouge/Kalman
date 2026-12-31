#[[ Kalman Filter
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

For more information, please refer to <https://unlicense.org> ]]

# Measure the filter prediction and update of one backend over the swept
# dimensions, write the measurements, and plot their time surfaces.

cmake_host_system_information(RESULT PROCESSOR QUERY PROCESSOR_DESCRIPTION)
string(STRIP "${PROCESSOR}" PROCESSOR)
set(PLATFORM "${COMPILER}")
if(CONFIG)
  string(APPEND PLATFORM " ${CONFIG}")
endif()
string(APPEND PLATFORM " on ${PROCESSOR}")

# A block per state dimension, the grid gnuplot draws as a surface.
foreach(METHOD IN ITEMS predict update)
  set(${METHOD}_DATA "# ${PLATFORM}\n")
endforeach()
string(APPEND predict_DATA "# state,input,time (ns),error (%),instructions\n")
string(APPEND update_DATA "# state,output,time (ns),error (%),instructions\n")

string(REPLACE "," ";" DRIVERS "${DRIVERS}")
foreach(DRIVER IN LISTS DRIVERS)
  execute_process(
    COMMAND "${DRIVER}"
    OUTPUT_VARIABLE OUTPUT
    COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" LINES "${OUTPUT}")
  foreach(METHOD IN ITEMS predict update)
    string(APPEND ${METHOD}_DATA "\n")
  endforeach()
  foreach(LINE IN LISTS LINES)
    if(LINE MATCHES
       "^(predict|update) ([0-9]+) ([0-9]+) ([0-9.]+) ([0-9.]+) ([0-9]+|-)$")
      string(
        APPEND ${CMAKE_MATCH_1}_DATA
        "${CMAKE_MATCH_2},${CMAKE_MATCH_3},${CMAKE_MATCH_4},${CMAKE_MATCH_5},${CMAKE_MATCH_6}\n"
      )
    endif()
  endforeach()
endforeach()

foreach(METHOD IN ITEMS predict update)
  file(WRITE "${DATA}_${METHOD}.csv" "${${METHOD}_DATA}")
endforeach()

if(GNUPLOT)
  set(METHODS "predict" "update")
  set(AXES "Input" "Output")
  foreach(METHOD AXIS IN ZIP_LISTS METHODS AXES)
    execute_process(
      COMMAND
        "${GNUPLOT}" -e
        "data='${DATA}_${METHOD}.csv'; output='${DATA}_${METHOD}.svg'; method='${METHOD}'; backend='${BACKEND}'; axis='${AXIS}'; platform='${PLATFORM}'"
        "${PLOT}"
      COMMAND_ERROR_IS_FATAL ANY)
  endforeach()
endif()
