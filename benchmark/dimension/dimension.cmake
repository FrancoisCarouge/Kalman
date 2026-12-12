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

# Measure the prediction and update of each form of filter of one backend over
# the swept dimensions, write the measurements, and plot their time surfaces.

cmake_host_system_information(RESULT PROCESSOR QUERY PROCESSOR_DESCRIPTION)
string(STRIP "${PROCESSOR}" PROCESSOR)
set(PLATFORM "${COMPILER}")
if(CONFIG)
  string(APPEND PLATFORM " ${CONFIG}")
endif()
string(APPEND PLATFORM " on ${PROCESSOR}")

string(REPLACE "," ";" FORMS "${FORMS}")
foreach(FORM IN LISTS FORMS)
  set(${FORM}_DATA
      "# ${PLATFORM}\n"
      "# state,size,predict time (ns),predict error (%),predict instructions,"
      "update time (ns),update error (%),update instructions\n")
  string(JOIN "" ${FORM}_DATA ${${FORM}_DATA})
endforeach()

# A block per state dimension, the grid gnuplot draws as a surface, a row per
# swept dimension, its prediction measured ahead of its update.
set(NUMBER "([0-9.]+) ([0-9.]+) ([0-9]+|-)")
string(REPLACE "," ";" DRIVERS "${DRIVERS}")
foreach(DRIVER IN LISTS DRIVERS)
  execute_process(
    COMMAND "${DRIVER}"
    OUTPUT_VARIABLE OUTPUT
    COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" LINES "${OUTPUT}")
  set(BLOCK TRUE)
  foreach(LINE IN LISTS LINES)
    if(LINE MATCHES "^predict ([a-z_]+) ([0-9]+) ([0-9]+) ${NUMBER}$")
      set(PREDICTION
          "${CMAKE_MATCH_3},${CMAKE_MATCH_4},${CMAKE_MATCH_5},${CMAKE_MATCH_6}")
    elseif(LINE MATCHES "^update ([a-z_]+) ([0-9]+) ([0-9]+) ${NUMBER}$")
      if(BLOCK)
        string(APPEND ${CMAKE_MATCH_1}_DATA "\n")
        set(BLOCK FALSE)
      endif()
      string(
        APPEND ${CMAKE_MATCH_1}_DATA
        "${CMAKE_MATCH_2},${PREDICTION},${CMAKE_MATCH_4},${CMAKE_MATCH_5},${CMAKE_MATCH_6}\n"
      )
    endif()
  endforeach()
endforeach()

foreach(FORM IN LISTS FORMS)
  file(WRITE "${DATA}_${FORM}.csv" "${${FORM}_DATA}")

  if(GNUPLOT)
    set(AXIS "Output and input")
    if(FORM STREQUAL "ekf")
      set(AXIS "Output")
    endif()
    execute_process(
      COMMAND
        "${GNUPLOT}" -e
        "data='${DATA}_${FORM}.csv'; output='${DATA}_${FORM}.svg'; form='${FORM}'; backend='${BACKEND}'; axis='${AXIS}'; platform='${PLATFORM}'"
        "${PLOT}"
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
endforeach()
