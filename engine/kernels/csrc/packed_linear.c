#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

enum { OUTPUT_TILE = 4, ROW_TILE = 16 };

typedef struct {
    const int8_t *inputs;
    const int8_t *weights;
    const float *input_scales;
    const float *weight_scales;
    float *output;
    int rows, inner, outer, jobs;
    atomic_int next_column;
} Projection;

static float quantize_row(const float *input, int8_t *quantized, int width) {
    float32x4_t maximum = vdupq_n_f32(0);
    for (int col = 0; col < width; col += 4) {
        maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(input + col)));
    }
    float scale = vmaxvq_f32(maximum) / 127.0f;
    float32x4_t inverse = vdupq_n_f32(scale > 0 ? 1.0f / scale : 0.0f);
    for (int col = 0; col < width; col += 16) {
        int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + col), inverse));
        int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + col + 4), inverse));
        int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + col + 8), inverse));
        int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + col + 12), inverse));
        int16x8_t low = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
        int16x8_t high = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
        vst1q_s8(quantized + col, vcombine_s8(vqmovn_s16(low), vqmovn_s16(high)));
    }
    return scale;
}

static inline __attribute__((always_inline))
void project_tile(const Projection *op, int col, int first_row, int rows) {
    const int8_t *weights = op->weights + (size_t)col * op->inner;
    const int8_t *input = op->inputs + (size_t)first_row * op->inner;
    int32x4_t sums[ROW_TILE];

    #pragma clang loop unroll(full)
    for (int row = 0; row < rows; row++) sums[row] = vdupq_n_s32(0);

    for (int k = 0; k < op->inner; k += 16) {
        const int8_t *tile = weights + OUTPUT_TILE * k;
        int8x16_t a = vld1q_s8(tile);
        int8x16_t b = vld1q_s8(tile + 16);
        int8x16_t c = vld1q_s8(tile + 32);
        int8x16_t d = vld1q_s8(tile + 48);
        // Each accumulator lane owns one output column across the full reduction.
        #pragma clang loop unroll(full)
        for (int row = 0; row < rows; row++) {
            int8x16_t x = vld1q_s8(input + (size_t)row * op->inner + k);
            sums[row] = vdotq_laneq_s32(sums[row], a, x, 0);
            sums[row] = vdotq_laneq_s32(sums[row], b, x, 1);
            sums[row] = vdotq_laneq_s32(sums[row], c, x, 2);
            sums[row] = vdotq_laneq_s32(sums[row], d, x, 3);
        }
    }

    float32x4_t scales = vld1q_f32(op->weight_scales + col);
    for (int row = 0; row < rows; row++) {
        size_t i = first_row + row;
        float32x4_t weighted = vmulq_f32(vcvtq_f32_s32(sums[row]), scales);
        vst1q_f32(op->output + i * op->outer + col, vmulq_n_f32(weighted, op->input_scales[i]));
    }
}

static void project_range(const Projection *op, int start, int end) {
    for (int col = start; col < end; col += OUTPUT_TILE) {
        int row = 0;
        for (; row + ROW_TILE <= op->rows; row += ROW_TILE) {
            project_tile(op, col, row, ROW_TILE);
        }
        switch (op->rows - row) {
            case 15: project_tile(op, col, row, 15); break;
            case 14: project_tile(op, col, row, 14); break;
            case 13: project_tile(op, col, row, 13); break;
            case 12: project_tile(op, col, row, 12); break;
            case 11: project_tile(op, col, row, 11); break;
            case 10: project_tile(op, col, row, 10); break;
            case 9: project_tile(op, col, row, 9); break;
            case 8: project_tile(op, col, row, 8); break;
            case 7: project_tile(op, col, row, 7); break;
            case 6: project_tile(op, col, row, 6); break;
            case 5: project_tile(op, col, row, 5); break;
            case 4: project_tile(op, col, row, 4); break;
            case 3: project_tile(op, col, row, 3); break;
            case 2: project_tile(op, col, row, 2); break;
            case 1: project_tile(op, col, row, 1); break;
        }
    }
}

static void project_columns(void *context, size_t job) {
    const Projection *op = context;
    size_t tiles = op->outer / OUTPUT_TILE;
    int start = OUTPUT_TILE * (tiles * job / op->jobs);
    int end = OUTPUT_TILE * (tiles * (job + 1) / op->jobs);
    project_range(op, start, end);
}

static void claim_columns(void *context, size_t job) {
    (void)job;
    Projection *op = context;
    int columns = op->outer / (op->jobs * 8);
    int grain = columns > 32 ? (columns + 31) / 32 * 32 : 32;
    // Fast cores can take more work when the dispatch queue uses efficiency cores.
    for (;;) {
        int first = atomic_fetch_add_explicit(&op->next_column, grain, memory_order_relaxed);
        if (first >= op->outer) break;
        int end = first + grain < op->outer ? first + grain : op->outer;
        project_range(op, first, end);
    }
}

int packed_linear(const float *input, const int8_t *weights, const float *weight_scales,
                  float *output, int rows, int inner, int outer, int jobs) {
    size_t bytes = (size_t)rows * inner;
    int8_t *quantized = malloc(bytes + (size_t)rows * sizeof(float));
    if (!quantized) return 0;
    float *input_scales = (float *)(quantized + bytes);
    for (int row = 0; row < rows; row++) {
        size_t start = (size_t)row * inner;
        input_scales[row] = quantize_row(input + start, quantized + start, inner);
    }
    Projection op = {quantized, weights, input_scales, weight_scales, output, rows, inner, outer, jobs, 0};
    if (jobs == 1) {
        project_columns(&op, 0);
    } else {
        void (*work)(void *, size_t) = jobs > 8 && (size_t)inner * outer >= 8 * 1024 * 1024
                                      ? claim_columns : project_columns;
        dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &op, work);
    }
    free(quantized);
    return 1;
}
