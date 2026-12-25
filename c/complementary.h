/* Complementary filter for microcontrollers: floating point and Q16.16 fixed point. */
#ifndef COMPLEMENTARY_H
#define COMPLEMENTARY_H
#include <stdint.h>

/* One filter step. angle and acc_angle in radians, rate in rad/s, dt in seconds. */
float comp_step(float angle, float rate, float acc_angle, float dt, float alpha);

/* Same step in Q16.16 fixed point (value * 65536), for MCUs without an FPU. */
int32_t comp_step_q16(int32_t angle, int32_t rate, int32_t acc_angle, int32_t dt, int32_t alpha);

/* Run n steps; writes filtered angles to out. Returns the last angle. */
float comp_run(const float *rates, const float *acc_angles, int n, float dt, float alpha, float *out);
int32_t comp_run_q16(const int32_t *rates, const int32_t *acc_angles, int n, int32_t dt, int32_t alpha, int32_t *out);

#endif
