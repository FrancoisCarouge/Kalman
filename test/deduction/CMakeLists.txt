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

build("integer_unit_1x1x0" BACKENDS "mp_units_eigen")
build("policy_1x1x0")
build("sparse_4x2x0" BACKENDS "sparse")
build("sparse_dense_2x1x0" BACKENDS "sparse")
build("sparse_jacobian_2x1x0" BACKENDS "sparse")
build("sparse_unit_2x2x0" BACKENDS "mp_units_sparse")
build("sparse_x_z_p_q_r" BACKENDS "sparse")
build("sparse_x_z_p_q_r_h_f" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_oo" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_oo_us" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_tt_oo" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_tt_oo_ps" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_tt_oo_us" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_f_us_ps" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_oo" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_ps" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_tt_oo" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_tt_oo_ps" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_tt_oo_us" BACKENDS "sparse")
build("sparse_x_z_p_q_r_hh_ff_us_ps" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_f_tt_oo" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_f_tt_oo_ps" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_f_tt_oo_us" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_f_us_ps" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_ff_tt_oo" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_ff_tt_oo_ps" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_ff_tt_oo_us" BACKENDS "sparse")
build("sparse_x_z_p_qq_r_hh_ff_us_ps" BACKENDS "sparse")
build("sparse_x_z_p_qq_rr_f" BACKENDS "sparse")
build("sparse_x_z_p_r" BACKENDS "sparse")
build("sparse_x_z_p_r_f" BACKENDS "sparse")
build("sparse_x_z_u_p_q_r" BACKENDS "sparse")
build("sparse_x_z_u_p_q_r_h_f_g" BACKENDS "sparse")
build("sparse_x_z_u_p_q_r_h_f_g_ps" BACKENDS "sparse")
build("sparse_x_z_u_p_q_r_h_f_g_us" BACKENDS "sparse")
build("sparse_x_z_u_p_q_r_h_f_g_us_ps" BACKENDS "sparse")
build("sparse_x_z_u_p_qq_r_ff_gg" BACKENDS "sparse")
build("sparse_x_z_u_p_qq_r_ff_gg_ps" BACKENDS "sparse")
build("x_z_p_q_r")
build("x_z_p_q_r_h_f" BACKENDS "eigen" "eigexed" "armadilloxed")
build("x_z_p_q_r_hh_f_oo")
build("x_z_p_q_r_hh_f_oo_us")
build("x_z_p_q_r_hh_f_tt_oo")
build("x_z_p_q_r_hh_f_tt_oo_ps")
build("x_z_p_q_r_hh_f_tt_oo_us")
build("x_z_p_q_r_hh_f_us_ps")
build("x_z_p_q_r_hh_ff_oo")
build("x_z_p_q_r_hh_ff_ps")
build("x_z_p_q_r_hh_ff_tt_oo")
build("x_z_p_q_r_hh_ff_tt_oo_ps")
build("x_z_p_q_r_hh_ff_tt_oo_us")
build("x_z_p_q_r_hh_ff_us_ps")
build("x_z_p_qq_r_hh_f_tt_oo")
build("x_z_p_qq_r_hh_f_tt_oo_ps")
build("x_z_p_qq_r_hh_f_tt_oo_us")
build("x_z_p_qq_r_hh_f_us_ps")
build("x_z_p_qq_r_hh_ff_tt_oo")
build("x_z_p_qq_r_hh_ff_tt_oo_ps")
build("x_z_p_qq_r_hh_ff_tt_oo_us")
build("x_z_p_qq_r_hh_ff_us_ps")
build("x_z_p_qq_rr_f")
build("x_z_p_r")
build("x_z_p_r_f")
build("x_z_u_p_q_r")
build("x_z_u_p_q_r_h_f_g" BACKENDS "eigen" "eigexed" "armadilloxed")
build("x_z_u_p_q_r_h_f_g_ps")
build("x_z_u_p_q_r_h_f_g_us")
build("x_z_u_p_q_r_h_f_g_us_ps")
build("x_z_u_p_qq_r_ff_gg")
build("x_z_u_p_qq_r_ff_gg_ps")
fail("arithmetic_input_1x1x1_fail")
fail("arithmetic_output_1x1x0_fail")
fail("arithmetic_uncertainty_1x1x0_fail")
fail("floors_1x1x0_fail")
fail("floors_count_1x1x0_fail")
fail("floors_count_3x2x0_fail" BACKENDS "eigen" "eigexed" "armadilloxed")
fail("joseph_form_1x1x0_fail")
fail("order_fail")
fail("symmetrize_1x1x0_fail")
fail("unsupported_fail")
fail("update_form_1x1x0_fail")
