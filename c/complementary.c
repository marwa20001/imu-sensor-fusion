#include "complementary.h"

#define Q16_ONE 65536

static int32_t q16_mul(int32_t a, int32_t b) {
    return (int32_t)(((int64_t)a * (int64_t)b) >> 16);
}

float comp_step(float angle, float rate, float acc_angle, float dt, float alpha) {
    return alpha * (angle + rate * dt) + (1.0f - alpha) * acc_angle;
}

int32_t comp_step_q16(int32_t angle, int32_t rate, int32_t acc_angle, int32_t dt, int32_t alpha) {
    int32_t predicted = angle + q16_mul(rate, dt);
    return q16_mul(alpha, predicted) + q16_mul(Q16_ONE - alpha, acc_angle);
}

float comp_run(const float *rates, const float *acc_angles, int n, float dt, float alpha, float *out) {
    float angle = n > 0 ? acc_angles[0] : 0.0f;
    for (int i = 0; i < n; i++) {
        angle = comp_step(angle, rates[i], acc_angles[i], dt, alpha);
        out[i] = angle;
    }
    return angle;
}

int32_t comp_run_q16(const int32_t *rates, const int32_t *acc_angles, int n, int32_t dt, int32_t alpha, int32_t *out) {
    int32_t angle = n > 0 ? acc_angles[0] : 0;
    for (int i = 0; i < n; i++) {
        angle = comp_step_q16(angle, rates[i], acc_angles[i], dt, alpha);
        out[i] = angle;
    }
    return angle;
}
