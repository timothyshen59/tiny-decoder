#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <tuple>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace
{

    struct TensorView
    {
        const float *data;
        size_t row;
        size_t head;
        size_t token;
    };

    struct Batch
    {
        const int32_t *slots;
        const int32_t *table;
        const int32_t *lengths;
        const int32_t *cu_seqlens;
        int rows;
        int width;
        int table_rows;
        int table_width;
        int block_size;
    };

    inline size_t page_offset(int page, int head, int heads, int block_size, int dim)
    {
        return ((static_cast<size_t>(page) * heads + head) * block_size * dim);
    }

    std::tuple<at::Tensor, at::Tensor> pack_kv_slots(
        const at::Tensor &table, const at::Tensor &starts, at::IntArrayRef ends,
        int64_t block_size, bool packed)
    {
        TORCH_CHECK(table.dim() == 2 && starts.dim() == 1 &&
                        table.size(0) == starts.size(0) && ends.size() == starts.numel(),
                    "slot packing requires matching rows");
        TORCH_CHECK(table.scalar_type() == at::kInt && starts.scalar_type() == at::kInt &&
                        table.is_contiguous() && starts.is_contiguous(),
                    "slot packing requires contiguous int32 metadata");
        TORCH_CHECK(block_size > 0, "slot packing requires a positive block size");

        const int64_t rows = table.size(0);
        const int64_t table_width = table.size(1);
        const int32_t *blocks = table.data_ptr<int32_t>();
        const int32_t *begin = starts.data_ptr<int32_t>();
        int64_t total = 0;
        int64_t width = 0;
        for (int64_t row = 0; row < rows; ++row)
        {
            const int64_t end = ends[row];
            TORCH_CHECK(begin[row] >= 0 && end >= begin[row] && end <= table_width * block_size,
                        "token range exceeds its request block table");
            if (end > 0)
            {
                TORCH_CHECK(blocks[row * table_width + (end - 1) / block_size] >= 0,
                            "token range exceeds its request block table");
            }
            const int64_t count = end - begin[row];
            if (row == 0)
            {
                width = count;
            }
            TORCH_CHECK(packed || count == width, "decode rows must have the same width");
            total += count;
        }

        TORCH_CHECK(!packed || total <= INT32_MAX, "packed sequence offsets exceed int32");
        at::Tensor slots = at::empty({packed ? 1 : rows, packed ? total : width}, starts.options());
        at::Tensor boundaries = at::empty({packed ? rows + 1 : 0}, starts.options());
        int32_t *offsets = boundaries.data_ptr<int32_t>();
        int32_t *destination = slots.data_ptr<int32_t>();
        int32_t written = 0;
        if (packed)
        {
            offsets[0] = 0;
        }
        for (int64_t row = 0; row < rows; ++row)
        {
            for (int64_t pos = begin[row]; pos < ends[row];)
            {
                const int64_t page = blocks[row * table_width + pos / block_size];
                const int64_t offset = pos % block_size;
                const int64_t count = std::min(block_size - offset, ends[row] - pos);
                const int64_t first = page * block_size + offset;
                TORCH_CHECK(page >= 0 && first + count - 1 <= INT32_MAX, "invalid KV slot");
                std::iota(destination, destination + count, static_cast<int64_t>(first));
                destination += count;
                pos += count;
            }
            if (packed)
            {
                written += static_cast<int32_t>(ends[row] - begin[row]);
                offsets[row + 1] = written;
            }
        }
        return {slots, boundaries};
    }

    void write_pages(
        const Batch &batch,
        const TensorView &keys,
        const TensorView &values,
        float *key_pool,
        float *value_pool,
        int heads,
        int dim)
    {
        const size_t bytes = static_cast<size_t>(dim) * sizeof(float);
        for (int row = 0; row < batch.rows; ++row)
        {
            for (int token = 0; token < batch.width; ++token)
            {
                const int slot = batch.slots[static_cast<size_t>(row) * batch.width + token];
                if (slot < 0)
                {
                    continue;
                }
                const int page = slot / batch.block_size;
                const int offset = slot % batch.block_size;
                for (int head = 0; head < heads; ++head)
                {
                    const size_t destination = page_offset(
                                                   page, head, heads, batch.block_size, dim) +
                                               static_cast<size_t>(offset) * dim;
                    const size_t key_source = row * keys.row + head * keys.head + token * keys.token;
                    const size_t value_source = row * values.row + head * values.head + token * values.token;
                    std::memcpy(key_pool + destination, keys.data + key_source, bytes);
                    std::memcpy(value_pool + destination, values.data + value_source, bytes);
                }
            }
        }
    }

    inline float dot(const float *query, const float *key, int dim)
    {
        int index = 0;
        float sum = 0;
#if defined(__aarch64__)
        float32x4_t first = vdupq_n_f32(0);
        float32x4_t second = first;
        for (; index + 8 <= dim; index += 8)
        {
            first = vfmaq_f32(first, vld1q_f32(query + index), vld1q_f32(key + index));
            second = vfmaq_f32(second, vld1q_f32(query + index + 4), vld1q_f32(key + index + 4));
        }
        sum = vaddvq_f32(vaddq_f32(first, second));
#endif
        for (; index < dim; ++index)
        {
            sum += query[index] * key[index];
        }
        return sum;
    }

    struct Attention
    {
        const Batch *batch;
        const TensorView *query;
        const float *keys;
        const float *values;
        float *output;
        float scale;
        int heads;
        int kv_heads;
        int dim;
        int jobs;
        int window;
    };

    constexpr int TILE_TOKENS = 32;

    void sequence_position(const Batch &batch, int row, int token, int &sequence, int &position)
    {
        if (batch.cu_seqlens == nullptr)
        {
            sequence = row;
            position = token;
            return;
        }

        int low = 0;
        int high = batch.table_rows;
        while (low < high)
        {
            const int middle = low + (high - low) / 2;
            if (token < batch.cu_seqlens[middle + 1])
            {
                high = middle;
            }
            else
            {
                low = middle + 1;
            }
        }
        sequence = low;
        position = token - batch.cu_seqlens[low];
    }

    void attend_query(const Attention &op, size_t index)
    {
        const Batch &batch = *op.batch;
        const int head = index % op.heads;
        const int token = index / op.heads % batch.width;
        const int row = index / op.heads / batch.width;
        int sequence;
        int position;
        sequence_position(batch, row, token, sequence, position);
        const int context = batch.lengths[sequence] + position + 1;
        const int first_token = op.window > 0 ? std::max(0, context - op.window) : 0;
        const int kv_head = head / (op.heads / op.kv_heads);
        const int32_t *table = batch.table + static_cast<size_t>(sequence) * batch.table_width;
        const TensorView &query_view = *op.query;
        const float *query = query_view.data + row * query_view.row + head * query_view.head + token * query_view.token;
        float *output = op.output + index * op.dim;
        std::memset(output, 0, static_cast<size_t>(op.dim) * sizeof(float));

        float maximum = -FLT_MAX;
        float denominator = 0;
        for (int start = first_token / batch.block_size * batch.block_size;
             start < context; start += batch.block_size)
        {
            const int end = std::min(context - start, batch.block_size);
            const size_t base = page_offset(
                table[start / batch.block_size], kv_head, op.kv_heads, batch.block_size, op.dim);
            for (int offset = std::max(0, first_token - start); offset < end; offset += TILE_TOKENS)
            {
                const int width = std::min(end - offset, TILE_TOKENS);
                const size_t first = base + static_cast<size_t>(offset) * op.dim;
                float scores[TILE_TOKENS];
                float next_maximum = maximum;
                for (int index_in_tile = 0; index_in_tile < width; ++index_in_tile)
                {
                    scores[index_in_tile] = dot(
                                                query,
                                                op.keys + first + static_cast<size_t>(index_in_tile) * op.dim,
                                                op.dim) *
                                            op.scale;
                    next_maximum = std::max(next_maximum, scores[index_in_tile]);
                }
                if (next_maximum > maximum)
                {
                    const float weight = expf(maximum - next_maximum);
                    denominator *= weight;
                    for (int dim = 0; dim < op.dim; ++dim)
                    {
                        output[dim] *= weight;
                    }
                    maximum = next_maximum;
                }
                for (int index_in_tile = 0; index_in_tile < width; ++index_in_tile)
                {
                    const float weight = expf(scores[index_in_tile] - maximum);
                    denominator += weight;
                    const float *value = op.values + first + static_cast<size_t>(index_in_tile) * op.dim;
                    for (int dim = 0; dim < op.dim; ++dim)
                    {
                        output[dim] += weight * value[dim];
                    }
                }
            }
        }
        const float inverse = 1.0f / denominator;
        for (int dim = 0; dim < op.dim; ++dim)
        {
            output[dim] *= inverse;
        }
    }

    void attend_job(const Attention &op, size_t job)
    {
        const size_t count = static_cast<size_t>(op.batch->rows) * op.batch->width * op.heads;
        const size_t begin = count * job / op.jobs;
        const size_t end = count * (job + 1) / op.jobs;
        for (size_t index = begin; index < end; ++index)
        {
            attend_query(op, index);
        }
    }

    void dispatch_attend_job(void *context, size_t job)
    {
        attend_job(*static_cast<Attention *>(context), job);
    }

#if defined(__aarch64__)
    inline void dot_pair(
        const float *left,
        const float *right,
        const float *key,
        int dim,
        float *scores)
    {
        float32x4_t a0 = vdupq_n_f32(0);
        float32x4_t a1 = a0;
        float32x4_t b0 = a0;
        float32x4_t b1 = a0;
        int index = 0;
        for (; index + 8 <= dim; index += 8)
        {
            const float32x4_t key0 = vld1q_f32(key + index);
            const float32x4_t key1 = vld1q_f32(key + index + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(left + index), key0);
            a1 = vfmaq_f32(a1, vld1q_f32(left + index + 4), key1);
            b0 = vfmaq_f32(b0, vld1q_f32(right + index), key0);
            b1 = vfmaq_f32(b1, vld1q_f32(right + index + 4), key1);
        }
        float left_score = vaddvq_f32(vaddq_f32(a0, a1));
        float right_score = vaddvq_f32(vaddq_f32(b0, b1));
        for (; index < dim; ++index)
        {
            left_score += left[index] * key[index];
            right_score += right[index] * key[index];
        }
        scores[0] = left_score;
        scores[1] = right_score;
    }

    inline void accumulate_pair(
        float *left,
        float *right,
        const float *value,
        float left_weight,
        float right_weight,
        int dim)
    {
        int index = 0;
        for (; index + 4 <= dim; index += 4)
        {
            const float32x4_t shared = vld1q_f32(value + index);
            vst1q_f32(left + index, vfmaq_n_f32(vld1q_f32(left + index), shared, left_weight));
            vst1q_f32(right + index, vfmaq_n_f32(vld1q_f32(right + index), shared, right_weight));
        }
        for (; index < dim; ++index)
        {
            left[index] += left_weight * value[index];
            right[index] += right_weight * value[index];
        }
    }

    void attend_pair(const Attention &op, int row, int token, int head, int kv_head)
    {
        const Batch &batch = *op.batch;
        int sequence;
        int position;
        sequence_position(batch, row, token, sequence, position);
        const int context = batch.lengths[sequence] + position + 1;
        const int first_token = op.window > 0 ? std::max(0, context - op.window) : 0;
        const int32_t *table = batch.table + static_cast<size_t>(sequence) * batch.table_width;
        const TensorView &query_view = *op.query;
        const float *query = query_view.data + row * query_view.row + head * query_view.head + token * query_view.token;
        float *left = op.output + (((static_cast<size_t>(row) * batch.width + token) * op.heads + head) * op.dim);
        float *right = left + op.dim;
        std::memset(left, 0, static_cast<size_t>(2) * op.dim * sizeof(float));

        float maximum[2] = {-FLT_MAX, -FLT_MAX};
        float denominator[2] = {0, 0};
        for (int start = first_token / batch.block_size * batch.block_size;
             start < context; start += batch.block_size)
        {
            const int end = std::min(context - start, batch.block_size);
            const size_t base = page_offset(
                table[start / batch.block_size], kv_head, op.kv_heads, batch.block_size, op.dim);
            for (int offset = std::max(0, first_token - start); offset < end; offset += TILE_TOKENS)
            {
                const int width = std::min(end - offset, TILE_TOKENS);
                const size_t first = base + static_cast<size_t>(offset) * op.dim;
                float scores[TILE_TOKENS][2];
                float next_maximum[2] = {maximum[0], maximum[1]};
                for (int index_in_tile = 0; index_in_tile < width; ++index_in_tile)
                {
                    dot_pair(
                        query,
                        query + query_view.head,
                        op.keys + first + static_cast<size_t>(index_in_tile) * op.dim,
                        op.dim,
                        scores[index_in_tile]);
                    for (int lane = 0; lane < 2; ++lane)
                    {
                        scores[index_in_tile][lane] *= op.scale;
                        next_maximum[lane] = std::max(next_maximum[lane], scores[index_in_tile][lane]);
                    }
                }
                for (int lane = 0; lane < 2; ++lane)
                {
                    if (next_maximum[lane] > maximum[lane])
                    {
                        const float weight = expf(maximum[lane] - next_maximum[lane]);
                        denominator[lane] *= weight;
                        float *output = left + lane * op.dim;
                        for (int dim = 0; dim < op.dim; ++dim)
                        {
                            output[dim] *= weight;
                        }
                        maximum[lane] = next_maximum[lane];
                    }
                }
                for (int index_in_tile = 0; index_in_tile < width; ++index_in_tile)
                {
                    const float left_weight = expf(scores[index_in_tile][0] - maximum[0]);
                    const float right_weight = expf(scores[index_in_tile][1] - maximum[1]);
                    denominator[0] += left_weight;
                    denominator[1] += right_weight;
                    accumulate_pair(
                        left,
                        right,
                        op.values + first + static_cast<size_t>(index_in_tile) * op.dim,
                        left_weight,
                        right_weight,
                        op.dim);
                }
            }
        }
        const float inverse_left = 1.0f / denominator[0];
        const float inverse_right = 1.0f / denominator[1];
        for (int dim = 0; dim < op.dim; ++dim)
        {
            left[dim] *= inverse_left;
            right[dim] *= inverse_right;
        }
    }

    void attend_grouped_job(const Attention &op, size_t job)
    {
        const int group = op.heads / op.kv_heads;
        const int pairs = (group + 1) / 2;
        const int pairs_per_token = pairs * op.kv_heads;
        const size_t count = static_cast<size_t>(op.batch->rows) * op.batch->width * pairs_per_token;
        const size_t begin = count * job / op.jobs;
        const size_t end = count * (job + 1) / op.jobs;
        for (size_t index = begin; index < end; ++index)
        {
            const size_t position = index / pairs_per_token;
            const int kv_head = index % pairs_per_token / pairs;
            const int offset = 2 * (index % pairs);
            const int head = kv_head * group + offset;
            if (offset + 1 < group)
            {
                attend_pair(
                    op,
                    position / op.batch->width,
                    position % op.batch->width,
                    head,
                    kv_head);
            }
            else
            {
                attend_query(op, position * op.heads + head);
            }
        }
    }

    void dispatch_attend_grouped_job(void *context, size_t job)
    {
        attend_grouped_job(*static_cast<Attention *>(context), job);
    }
#endif

    void write_paged_kv(
        const at::Tensor &keys,
        const at::Tensor &values,
        at::Tensor key_pool,
        at::Tensor value_pool,
        const at::Tensor &slots,
        int64_t block_size)
    {
        TORCH_CHECK(keys.device().is_cpu() && values.device().is_cpu(), "KV projections must be on CPU");
        TORCH_CHECK(keys.scalar_type() == at::kFloat && values.scalar_type() == at::kFloat,
                    "KV projections must be FP32");
        TORCH_CHECK(keys.dim() == 4 && values.sizes() == keys.sizes(), "invalid KV projection shapes");
        TORCH_CHECK(slots.device().is_cpu() && slots.scalar_type() == at::kInt && slots.is_contiguous(),
                    "KV slots must be contiguous CPU int32");
        TORCH_CHECK(key_pool.is_contiguous() && value_pool.is_contiguous(), "KV pages must be contiguous");

        const int rows = static_cast<int>(keys.size(0));
        const int heads = static_cast<int>(keys.size(1));
        const int width = static_cast<int>(keys.size(2));
        const int dim = static_cast<int>(keys.size(3));
        TORCH_CHECK(slots.size(0) == rows && slots.size(1) == width,
                    "slot shape does not match KV projections");
        TORCH_CHECK(key_pool.sizes() == value_pool.sizes() && key_pool.dim() == 4,
                    "key and value page pools must have matching four-dimensional shapes");
        TORCH_CHECK(key_pool.size(1) == heads && key_pool.size(2) == block_size && key_pool.size(3) == dim,
                    "KV projections do not match page pool shape");

        const TensorView key_view{
            keys.data_ptr<float>(),
            static_cast<size_t>(keys.stride(0)),
            static_cast<size_t>(keys.stride(1)),
            static_cast<size_t>(keys.stride(2)),
        };
        const TensorView value_view{
            values.data_ptr<float>(),
            static_cast<size_t>(values.stride(0)),
            static_cast<size_t>(values.stride(1)),
            static_cast<size_t>(values.stride(2)),
        };
        const Batch batch{
            slots.data_ptr<int32_t>(),
            nullptr,
            nullptr,
            nullptr,
            rows,
            width,
            0,
            0,
            static_cast<int>(block_size),
        };
        write_pages(
            batch,
            key_view,
            value_view,
            key_pool.data_ptr<float>(),
            value_pool.data_ptr<float>(),
            heads,
            dim);
    }

    at::Tensor paged_attention(
        const at::Tensor &query,
        const at::Tensor &keys,
        const at::Tensor &values,
        const at::Tensor &table,
        const at::Tensor &lengths,
        const at::Tensor &cu_seqlens,
        int64_t block_size,
        double scale,
        bool share_gqa_tiles,
        int64_t window)
    {
        TORCH_CHECK(query.device().is_cpu() && keys.device().is_cpu() && values.device().is_cpu(),
                    "paged attention tensors must be on CPU");
        TORCH_CHECK(query.scalar_type() == at::kFloat && keys.scalar_type() == at::kFloat && values.scalar_type() == at::kFloat,
                    "paged attention tensors must be FP32");
        TORCH_CHECK(query.dim() == 4 && keys.dim() == 4 && values.sizes() == keys.sizes(),
                    "invalid paged attention tensor shapes");
        TORCH_CHECK(keys.is_contiguous() && values.is_contiguous(), "KV page pools must be contiguous");
        TORCH_CHECK(table.device().is_cpu() && lengths.device().is_cpu() && cu_seqlens.device().is_cpu(),
                    "paged attention metadata must be on CPU");
        TORCH_CHECK(table.scalar_type() == at::kInt && lengths.scalar_type() == at::kInt && cu_seqlens.scalar_type() == at::kInt,
                    "paged attention metadata must be int32");
        TORCH_CHECK(table.dim() == 2 && lengths.dim() == 1 && table.size(0) == lengths.size(0),
                    "invalid page table or context length shape");

        const int rows = static_cast<int>(query.size(0));
        const int heads = static_cast<int>(query.size(1));
        const int width = static_cast<int>(query.size(2));
        const int dim = static_cast<int>(query.size(3));
        const int kv_heads = static_cast<int>(keys.size(1));
        TORCH_CHECK(heads % kv_heads == 0 && keys.size(3) == dim,
                    "query heads do not match KV heads");
        TORCH_CHECK(keys.size(2) == block_size, "KV page size does not match block size");
        TORCH_CHECK(table.size(1) > 0, "page tables must contain at least one block");
        TORCH_CHECK(window >= 0 && window <= INT32_MAX, "invalid sliding window size");
        TORCH_CHECK(cu_seqlens.numel() == 0 ||
                        (cu_seqlens.dim() == 1 && cu_seqlens.size(0) == table.size(0) + 1),
                    "packed sequence boundaries do not match page table rows");

        const TensorView query_view{
            query.data_ptr<float>(),
            static_cast<size_t>(query.stride(0)),
            static_cast<size_t>(query.stride(1)),
            static_cast<size_t>(query.stride(2)),
        };
        const at::Tensor output = at::empty({rows, width, heads, dim}, query.options());
        const Batch batch{
            nullptr,
            table.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(),
            cu_seqlens.numel() == 0 ? nullptr : cu_seqlens.data_ptr<int32_t>(),
            rows,
            width,
            static_cast<int>(table.size(0)),
            static_cast<int>(table.size(1)),
            static_cast<int>(block_size),
        };
        Attention op{
            &batch,
            &query_view,
            keys.data_ptr<float>(),
            values.data_ptr<float>(),
            output.data_ptr<float>(),
            static_cast<float>(scale),
            heads,
            kv_heads,
            dim,
            1,
            static_cast<int>(window),
        };

        const size_t jobs = static_cast<size_t>(std::max(1, at::get_num_threads()));
        if (share_gqa_tiles && heads / kv_heads > 1)
        {
#if defined(__aarch64__)
            const size_t pairs = static_cast<size_t>(rows) * width * kv_heads * ((heads / kv_heads + 1) / 2);
            op.jobs = static_cast<int>(std::min(jobs, std::max<size_t>(pairs, 1)));
#ifdef __APPLE__
            if (op.jobs > 1)
            {
                dispatch_apply_f(op.jobs, DISPATCH_APPLY_AUTO, &op, dispatch_attend_grouped_job);
            }
            else
            {
                attend_grouped_job(op, 0);
            }
#else
            at::parallel_for(0, op.jobs, 1, [&](int64_t begin, int64_t end)
                             {
            for (int64_t job = begin; job < end; ++job) {
                attend_grouped_job(op, static_cast<size_t>(job));
            } });
#endif
            return output;
#endif
        }

        const size_t queries = static_cast<size_t>(rows) * width * heads;
        op.jobs = static_cast<int>(std::min(jobs, std::max<size_t>(queries, 1)));
#ifdef __APPLE__
        if (op.jobs > 1)
        {
            dispatch_apply_f(op.jobs, DISPATCH_APPLY_AUTO, &op, dispatch_attend_job);
        }
        else
        {
            attend_job(op, 0);
        }
#else
        at::parallel_for(0, op.jobs, 1, [&](int64_t begin, int64_t end)
                         {
        for (int64_t job = begin; job < end; ++job) {
            attend_job(op, static_cast<size_t>(job));
        } });
#endif
        return output;
    }

} // namespace

TORCH_LIBRARY(test_engine, operators)
{
    operators.def(
        "pack_kv_slots(Tensor table, Tensor starts, int[] ends, int block_size, "
        "bool packed) -> (Tensor, Tensor)");
    operators.def(
        "write_paged_kv(Tensor keys, Tensor values, Tensor(a!) key_pool, "
        "Tensor(b!) value_pool, Tensor slots, int block_size) -> ()");
    operators.def(
        "paged_attention(Tensor query, Tensor keys, Tensor values, Tensor table, "
        "Tensor lengths, Tensor cu_seqlens, int block_size, float scale, "
        "bool share_gqa_tiles=False, int window=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(test_engine, CPU, operators)
{
    operators.impl("pack_kv_slots", TORCH_FN(pack_kv_slots));
    operators.impl("write_paged_kv", TORCH_FN(write_paged_kv));
    operators.impl("paged_attention", TORCH_FN(paged_attention));
}
