#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    const int8_t *input, *weights;
    const float *scales;
    float *output;
    float *input_scale;
    int rows, inner, outer, jobs;
} Linear;

static void dot_rows(void *context, size_t job) {
    const auto *op = static_cast<const Linear *>(context);
    int begin = op->outer * job / op->jobs;
    int end = op->outer * (job + 1) / op->jobs;
    const int8_t *other = op->input + op->inner;
    for (int col = begin; col < end; col++) {
        const int8_t *weight = op->weights + col * op->inner;
        int32x4_t first = vdupq_n_s32(0), first_extra = first;
        int32x4_t second = first, second_extra = first;
        for (int i = 0; i < op->inner; i += 32) {
            int8x16_t lo = vld1q_s8(weight + i);
            int8x16_t hi = vld1q_s8(weight + i + 16);
            first = vdotq_s32(first, lo, vld1q_s8(op->input + i));
            first_extra = vdotq_s32(first_extra, hi, vld1q_s8(op->input + i + 16));
            if (op->rows == 2) {
                second = vdotq_s32(second, lo, vld1q_s8(other + i));
                second_extra = vdotq_s32(second_extra, hi, vld1q_s8(other + i + 16));
            }
        }
        float scale = op->scales[col];
        op->output[col] = vaddvq_s32(vaddq_s32(first, first_extra)) * scale * op->input_scale[0];
        if (op->rows == 2) {
            op->output[op->outer + col] =
                vaddvq_s32(vaddq_s32(second, second_extra)) * scale * op->input_scale[1];
        }
    }
}

static inline __attribute__((always_inline))
void dot_column_tile(const Linear *op, int col, int first_row, int rows) {
    const int8_t *weight = op->weights + (size_t)col * op->inner;
    const int8_t *first = op->input + (size_t)first_row * op->inner;
    int32x4_t sums[16];
    #pragma clang loop unroll(full)
    for (int row = 0; row < rows; row++) {
        sums[row] = vdupq_n_s32(0);
    }
    for (int i = 0; i < op->inner; i += 32) {
        int8x16_t lo = vld1q_s8(weight + i);
        int8x16_t hi = vld1q_s8(weight + i + 16);
        #pragma clang loop unroll(full)
        for (int row = 0; row < rows; row++) {
            const int8_t *input = first + row * op->inner + i;
            sums[row] = vdotq_s32(sums[row], lo, vld1q_s8(input));
            sums[row] = vdotq_s32(sums[row], hi, vld1q_s8(input + 16));
        }
    }
    for (int row = 0; row < rows; row++) {
        size_t index = first_row + row;
        op->output[index * op->outer + col] =
            vaddvq_s32(sums[row]) * op->scales[col] * op->input_scale[index];
    }
}

static inline __attribute__((always_inline))
void dot_rows_tile(const Linear *op, size_t job, int rows) {
    int begin = op->outer * job / op->jobs;
    int end = op->outer * (job + 1) / op->jobs;
    for (int col = begin; col < end; col++) {
        dot_column_tile(op, col, 0, rows);
    }
}

static void dot_rows_wide(void *context, size_t job) {
    const auto *op = static_cast<const Linear *>(context);
    int begin = op->outer * job / op->jobs;
    int end = op->outer * (job + 1) / op->jobs;
    for (int col = begin; col < end; col++) {
        int row = 0;
        for (; row + 8 <= op->rows; row += 8) {
            dot_column_tile(op, col, row, 8);
        }
        switch (op->rows - row) {
            case 1: dot_column_tile(op, col, row, 1); break;
            case 2: dot_column_tile(op, col, row, 2); break;
            case 3: dot_column_tile(op, col, row, 3); break;
            case 4: dot_column_tile(op, col, row, 4); break;
            case 5: dot_column_tile(op, col, row, 5); break;
            case 6: dot_column_tile(op, col, row, 6); break;
            case 7: dot_column_tile(op, col, row, 7); break;
        }
    }
}

static void dot_rows_many(void *context, size_t job) {
    const auto *op = static_cast<const Linear *>(context);
    switch (op->rows) {
        case 3: dot_rows_tile(op, job, 3); break;
        case 4: dot_rows_tile(op, job, 4); break;
        case 5: dot_rows_tile(op, job, 5); break;
        case 6: dot_rows_tile(op, job, 6); break;
        case 7: dot_rows_tile(op, job, 7); break;
        case 8: dot_rows_tile(op, job, 8); break;
        case 10: dot_rows_tile(op, job, 10); break;
        case 12: dot_rows_tile(op, job, 12); break;
        case 14: dot_rows_tile(op, job, 14); break;
        case 16: dot_rows_tile(op, job, 16); break;
        default: dot_rows_wide(context, job); break;
    }
}

extern "C" int neon_linear(const float *input, const int8_t *weights, const float *scales,
                 float *output, int rows, int inner, int outer, int jobs) {
    size_t bytes = (size_t)rows * inner;
    auto *local_input = static_cast<int8_t *>(__builtin_alloca(rows > 16 ? 1 : bytes));
    float local_scales[16];
    int8_t *quantized = local_input;
    float *input_scale = local_scales;
    if (rows > 16) {
        quantized = static_cast<int8_t *>(malloc(bytes + rows * sizeof(float)));
        if (!quantized) return 0;
        input_scale = (float *)(quantized + bytes);
    }
    Linear op = {quantized, weights, scales, output, input_scale, rows, inner, outer, jobs};
    for (int row = 0; row < rows; row++) {
        const float *source = input + row * inner;
        float32x4_t maximum = vdupq_n_f32(0);
        for (int i = 0; i < inner; i += 4) {
            maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(source + i)));
        }
        float scale = vmaxvq_f32(maximum) / 127.0f;
        op.input_scale[row] = scale;
        float32x4_t inverse = vdupq_n_f32(scale > 0 ? 1.0f / scale : 0.0f);
        for (int i = 0; i < inner; i += 16) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i), inverse));
            int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 4), inverse));
            int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 8), inverse));
            int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 12), inverse));
            int16x8_t low = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
            int16x8_t high = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
            vst1q_s8(quantized + row * inner + i,
                     vcombine_s8(vqmovn_s16(low), vqmovn_s16(high)));
        }
    }
    void (*work)(void *, size_t) = rows <= 2 ? dot_rows : dot_rows_many;
    if (jobs == 1) {
        work(&op, 0);
    } else {
        dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &op, work);
    }
    if (quantized != local_input) free(quantized);
    return 1;
}
