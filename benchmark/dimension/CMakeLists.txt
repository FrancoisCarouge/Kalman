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

if(NOT BUILD_TESTING OR CMAKE_CROSSCOMPILING)
  return()
endif()

# The swept dimensions of the state, and of the output and input, and the
# directory of the measurements and plots.
set(STATES 2)
set(SIZES 1 2)
set(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
if(BUILD_BENCHMARKING)
  set(STATES 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
  set(SIZES ${STATES})
  set(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
list(JOIN SIZES "," LIST)

# The forms of filter, in the order of the driver's `forms`.
set(FORMS "kf" "ekf" "kf_arguments" "kf_callables")
list(JOIN FORMS "," FORM_LIST)

# The standard library ignored by the integer sanitizer, when enabled.
set(IGNORELIST "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   AND CMAKE_CXX_FLAGS MATCHES "-fsanitize=[^ ]*integer")
  set(IGNORELIST
      "-fsanitize-ignorelist=${PROJECT_SOURCE_DIR}/benchmark/sample/sanitizer_ignorelist.txt"
  )
endif()

find_program(GNUPLOT gnuplot)

foreach(BACKEND IN ITEMS "armadilloxed" "eigen" "eigexed" "mp_units_eigen")
  set(DRIVERS "")
  set(INDEX 0)
  foreach(FORM IN LISTS FORMS)
    foreach(STATE IN LISTS STATES)
      set(DRIVER kalman_dimension_${BACKEND}_${FORM}_${STATE}_bench_driver)
      add_executable(${DRIVER} "dimension.cpp")
      target_compile_definitions(
        ${DRIVER}
        PRIVATE
          "KALMAN_FORM=${INDEX}" "KALMAN_STATE_SIZE=${STATE}"
          "KALMAN_SIZES=${LIST}")
      if(BACKEND MATCHES "^mp_units")
        target_compile_definitions(${DRIVER} PRIVATE "KALMAN_QUANTITY")
      endif()
      target_compile_options(${DRIVER} PRIVATE ${IGNORELIST})
      target_link_libraries(
        ${DRIVER}
        PRIVATE
          kalman kalman_main kalman_options kalman_linalg_${BACKEND}
          nanobench::nanobench)
      if(IPO_SUPPORTED)
        set_target_properties(
          ${DRIVER}
          PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
      endif()
      list(APPEND DRIVERS "$<TARGET_FILE:${DRIVER}>")
    endforeach()
    math(EXPR INDEX "${INDEX} + 1")
  endforeach()
  list(JOIN DRIVERS "," DRIVERS)

  add_test(
    NAME kalman_dimension_${BACKEND}_bench
    COMMAND
      ${CMAKE_COMMAND}
      "-DDRIVERS=${DRIVERS}"
      "-DBACKEND=${BACKEND}"
      "-DFORMS=${FORM_LIST}"
      "-DDATA=${DIRECTORY}/${BACKEND}"
      "-DGNUPLOT=${GNUPLOT}"
      "-DPLOT=${CMAKE_CURRENT_SOURCE_DIR}/dimension.plt"
      "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
      "-DCONFIG=$<CONFIG>"
      -P
      "${CMAKE_CURRENT_SOURCE_DIR}/dimension.cmake")
  set_tests_properties(
    kalman_dimension_${BACKEND}_bench
    PROPERTIES RUN_SERIAL TRUE)
endforeach()
