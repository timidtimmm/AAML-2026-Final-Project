/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_

#include <algorithm>
#include <limits>

#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "fast_ops.h"  // AAML final project: fast bit-exact int8 kernels
#include "bert_plan.h"
#include <type_traits>
#include "tensorflow/lite/kernels/op_macros.h"

namespace tflite {
namespace reference_ops {

inline void Softmax(const SoftmaxParams& params,
                    const RuntimeShape& input_shape, const float* input_data,
                    const RuntimeShape& output_shape, float* output_data) {
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  for (int i = 0; i < outer_size; ++i) {
    // Find max element value which we'll use to ensure numerical stability
    // taking advantage of the following equality:
    // exp(x[i])/sum(exp(x[i])) == exp(x[i]+C)/sum(exp(x[i]+C))
    float max = std::numeric_limits<float>::lowest();
    for (int c = 0; c < depth; ++c) {
      max = std::max(max, input_data[i * depth + c]);
    }

    // Compute sum.
    float sum = 0.f;
    for (int c = 0; c < depth; ++c) {
      const float exp_c = std::exp((input_data[i * depth + c] - max) *
                                   static_cast<float>(params.beta));
      output_data[i * depth + c] = exp_c;
      sum += exp_c;
    }

    // Compute result.
    for (int c = 0; c < depth; ++c) {
      output_data[i * depth + c] = output_data[i * depth + c] / sum;
    }
  }
}

// AAML final project: int8 -> int8 softmax, bit-exact with the reference below.
// exp() only depends on diff = x - row_max in [-255, 0], so it is tabulated
// once per call with the reference formula; the per-row reciprocal and the
// per-element output scaling are unchanged.
// GetReciprocal, using the faster bit-exact version for x > 0.
inline int32_t SoftmaxReciprocal(int32_t x, int digits, int* num_bits_over_unit) {
  if (x <= 0) return GetReciprocal(x, digits, num_bits_over_unit);
  const int32_t r = fastops::Reciprocal(x, digits, num_bits_over_unit);
#if FASTOPS_VERIFY
  int nb;
  if (GetReciprocal(x, digits, &nb) != r || nb != *num_bits_over_unit) {
    fprintf(stderr, "fast reciprocal mismatch for %d\n", (int)x);
    abort();
  }
#endif
  return r;
}

inline bool SoftmaxInt8Fast(const SoftmaxParams& params,
                            const RuntimeShape& input_shape,
                            const int8_t* input_data,
                            const RuntimeShape& output_shape,
                            int8_t* output_data) {
  fastops::LazyFlush();
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum =
      gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  // table index d = row_max - x (= -diff); only d < n_valid pass diff >= diff_min.
  // AAML: the tables depend only on (input_multiplier, input_left_shift,
  // diff_min); they are built in Prepare for this node (fastops::ExpTablesFor).
  const fastops::ExpTables& tb = fastops::ExpTablesFor(params);
  const int32_t* const exp_raw = tb.exp_raw;
  const int32_t* const acc_raw = tb.acc_raw;
  const int n_valid = tb.n_valid;

  // NPU SMX unit: same tables, same per-row reciprocal (computed here on the
  // CPU), the per-element work (max, sum of exps, output scaling) in hardware.
  {
    using namespace npu_hw;
    const int total = outer_size * depth;
    const int in_pad4_total = outer_size * ((depth + 3) & ~3);
    bool ok = depth >= 1 && depth <= 511 && outer_size >= 1 && outer_size <= 1024 &&
              total >= 4096 && in_pad4_total <= 131072;
    // the NPU multiplies 31-bit unsigned values: every table entry must be >= 0
    static const fastops::ExpTables* last_tb = nullptr;
    static bool last_tb_nonneg = false;
    if (ok && last_tb != &tb) {
      bool nn = true;
      for (int d = 0; nn && d < n_valid; ++d) nn = exp_raw[d] >= 0 && acc_raw[d] >= 0;
      last_tb_nonneg = nn;
      if (nn) {
        for (int d = 0; d < 256; ++d) {
          op(NPU_SMX, NPU_SMX_SETTAB | (uint32_t)d, d < n_valid ? (uint32_t)exp_raw[d] : 0u);
          op(NPU_SMX, NPU_SMX_SETTAB | 0x100u | (uint32_t)d,
             d < n_valid ? (uint32_t)acc_raw[d] : 0u);
        }
        last_tb = &tb;
      } else {
        ok = false;
      }
    } else if (ok && !last_tb_nonneg) {
      ok = false;
    }
    const int8_t* pin = ok ? bertplan::SoftmaxPaddedIn(input_data, outer_size, depth) : nullptr;
    if (!pin && (total > 131072 || (((uintptr_t)input_data & 3) != 0))) ok = false;
    if (ok) {
      const int8_t* in_ptr = pin ? pin : input_data;
      const int in_total = pin ? in_pad4_total : total;
      if (!pin || !NPU_AXI_WB) clean_range(in_ptr, (size_t)in_total);
      xmem_invalidate();
      const uintptr_t load_addr = (!pin || !NPU_AXI_WB)
                                      ? after_mem_idle(in_ptr, (uintptr_t)in_ptr)
                                      : mem_idle_barrier(reinterpret_cast<uintptr_t>(in_ptr));
      op(NPU_LOAD_X, load_addr,
         (uintptr_t)((in_total + 3) / 4) | (NPU_VEC_STREAM ? 0x40000000u : 0u));
      op(NPU_SMX, NPU_SMX_START_A | (pin ? (1u << 24) : 0u) | (uint32_t)depth,
         (uintptr_t)outer_size);
      bool have_last = false;
      int32_t last_sum = 0, last_scale = 0;
      int last_exp = 0;
      for (int i = 0; ok && i < outer_size; ++i) {
        const int32_t sum = (int32_t)op(NPU_SMX, NPU_SMX_READSUM, (uintptr_t)i);
        int32_t scale;
        int exponent;
        if (have_last && sum == last_sum) {
          scale = last_scale;
          exponent = last_exp;
        } else {
          int num_bits_over_unit;
          scale = SoftmaxReciprocal(sum, kAccumulationIntegerBits, &num_bits_over_unit);
          exponent = num_bits_over_unit + 31 - 8;
          if (scale < 0 || exponent < 0 || exponent > 31) { ok = false; break; }
          have_last = true;
          last_sum = sum;
          last_scale = scale;
          last_exp = exponent;
        }
        op(NPU_SMX, NPU_SMX_SETROW | ((uint32_t)exponent << 16) | (uint32_t)i,
           (uint32_t)scale);
      }
      if (!ok) {
        op(NPU_VEC, 2, 0);   // STOP (the CPU path below runs instead)
      } else {
        if (int8_t* pp = bertplan::SoftmaxPadsP(output_data, outer_size, depth)) {
          // P for the next P.V BATCH_MATMUL, rows padded to Kp bytes (see
          // bert_plan.h NPU_PV_PAD) with -128, the zero point of an int8
          // softmax; sm_pad4 pads each row to a 4-byte multiple.
          const int Kp = (depth + 7) & ~7;
          if (NPU_AXI_WB && (((depth + 3) & ~3) == Kp) && (((uintptr_t)pp & 3) == 0)) {
            inval_for_wb(pp, (size_t)outer_size * Kp);
            wb_setup(reinterpret_cast<void*>(mem_idle_barrier(reinterpret_cast<uintptr_t>(pp))),
                     0, static_cast<uint32_t>((size_t)outer_size * (Kp / 4)), 1);
            op(NPU_SMX, NPU_SMX_START_B | 3u, 0);
            op(NPU_VEC, 2, 0);   // drain SMX + AXI WB
          } else {
            op(NPU_SMX, NPU_SMX_START_B, 0);
            const int full = depth / 4, rem = depth % 4;
            const int tail = Kp / 4 - full - (rem ? 1 : 0);
            uint32_t cw = 0;   // bytes left over from the last FIFO word
            int cn = 0;        // how many (0..3)
            uint32_t* d = reinterpret_cast<uint32_t*>(pp);
            for (int i = 0; i < outer_size; ++i) {
              if (cn == 0) {
                for (int w = 0; w < full; ++w) *d++ = op(NPU_VEC, 1, 0);
              } else {
                const int sl = 8 * cn, sr = 32 - sl;
                for (int w = 0; w < full; ++w) {
                  const uint32_t x = op(NPU_VEC, 1, 0);
                  *d++ = cw | (x << sl);
                  cw = x >> sr;
                }
              }
              if (rem) {
                const uint32_t mask = (1u << (8 * rem)) - 1u, fill = 0x80808080u & ~mask;
                if (cn >= rem) {
                  *d++ = (cw & mask) | fill;
                  cw >>= 8 * rem;
                  cn -= rem;
                } else {
                  const uint32_t x = op(NPU_VEC, 1, 0);
                  *d++ = ((cw | (x << (8 * cn))) & mask) | fill;
                  cw = x >> (8 * (rem - cn));
                  cn += 4 - rem;
                }
              }
              for (int w = 0; w < tail; ++w) *d++ = 0x80808080u;
            }
            op(NPU_VEC, 2, 0);   // STOP
          }
#if FASTOPS_VERIFY
          for (int i = 0; i < outer_size; ++i)   // host check: the real P too
            memcpy(output_data + i * depth, pp + i * Kp, depth);
#endif
          return true;
        }
        if (NPU_AXI_WB && (((uintptr_t)output_data & 3) == 0) && ((total & 3) == 0)) {
          inval_for_wb(output_data, (size_t)total);
          wb_setup(reinterpret_cast<void*>(mem_idle_barrier(reinterpret_cast<uintptr_t>(output_data))),
                   0, static_cast<uint32_t>(total / 4), 1);
          op(NPU_SMX, NPU_SMX_START_B, 0);
          op(NPU_VEC, 2, 0);
          return true;
        }
        op(NPU_SMX, NPU_SMX_START_B, 0);
        int e = 0;
        if (((uintptr_t)output_data & 3) == 0) {
          fifo_to_words(reinterpret_cast<uint32_t*>(output_data), total / 4);
          e = total & ~3;
        } else {
          for (; e + 4 <= total; e += 4) {
            const uint32_t w = op(NPU_VEC, 1, 0);
            output_data[e] = (int8_t)w;
            output_data[e + 1] = (int8_t)(w >> 8);
            output_data[e + 2] = (int8_t)(w >> 16);
            output_data[e + 3] = (int8_t)(w >> 24);
          }
        }
        if (e < total) {
          const uint32_t w = op(NPU_VEC, 1, 0);
          for (int j = 0; e + j < total; ++j) output_data[e + j] = (int8_t)(w >> (8 * j));
        }
        op(NPU_VEC, 2, 0);   // STOP
        return true;
      }
    }
  }

  for (int i = 0; i < outer_size; ++i) {
    const int8_t* in = input_data + i * depth;
    int8_t* out = output_data + i * depth;
    int32_t max_in_row = -128;
    for (int c = 0; c < depth; ++c)
      if (in[c] > max_in_row) max_in_row = in[c];

    FixedPointAccum sum_of_exps = FixedPointAccum::Zero();
    for (int c = 0; c < depth; ++c) {
      const int d = max_in_row - in[c];
      if (d < n_valid) sum_of_exps = sum_of_exps + FixedPointAccum::FromRaw(acc_raw[d]);
    }

    int num_bits_over_unit;
    const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(SoftmaxReciprocal(
        sum_of_exps.raw(), kAccumulationIntegerBits, &num_bits_over_unit));
    const int exponent = num_bits_over_unit + 31 - 8;
    // gemmlowp SaturatingRoundingDoublingHighMul(scale, e) and
    // RoundingDivideByPOT(., exponent), written out (same results; the
    // saturating case needs scale == e == INT32_MIN, impossible for e >= 0).
    const int64_t scale64 = shifted_scale.raw();
    const int32_t mask = (int32_t)((1u << exponent) - 1u);
    const int32_t half = mask >> 1;

    // the output only depends on d; padded columns repeat the same d, so
    // reuse the previous result when d does not change
    int prev_d = -1;
    int8_t prev_out = -128;
    for (int c = 0; c < depth; ++c) {
      const int d = max_in_row - in[c];
      if (d == prev_d) {
        out[c] = prev_out;
        continue;
      }
      int8_t o = -128;
      if (d < n_valid) {
        const int32_t h = (int32_t)((scale64 * exp_raw[d] + (1LL << 30)) >> 31);
        const int32_t unsat_output =
            (h >> exponent) + ((h & mask) > half + (h < 0 ? 1 : 0) ? 1 : 0);
        int32_t v = unsat_output - 128;
        if (v > 127) v = 127;
        if (v < -128) v = -128;
        o = static_cast<int8_t>(v);
      }
      out[c] = o;
      prev_d = d;
      prev_out = o;
    }
  }
  return true;
}

// Quantized softmax with int8_t/uint8_t input and int8_t/uint8_t/int16_t
// output.
template <typename InputT, typename OutputT>
inline void Softmax(const SoftmaxParams& params,
                    const RuntimeShape& input_shape, const InputT* input_data,
                    const RuntimeShape& output_shape, OutputT* output_data) {
  FASTOPS_TRY("SOFTMAX", output_data, sizeof(OutputT) * output_shape.FlatSize(),
              (std::is_same<InputT, int8_t>::value &&
               std::is_same<OutputT, int8_t>::value &&
               SoftmaxInt8Fast(params, input_shape,
                               reinterpret_cast<const int8_t*>(input_data),
                               output_shape,
                               reinterpret_cast<int8_t*>(output_data))));
  const int32_t input_beta_multiplier = params.input_multiplier;
  const int32_t input_beta_left_shift = params.input_left_shift;
  const int diff_min = params.diff_min;
  // The representation chosen for the input to the exp() function is Q5.26.
  // We need to leave extra space since values that we skip might be as large as
  // -32 before multiplying by input_beta_multiplier, and therefore as large as
  // -16 afterwards.  Note that exp(-8) is definitely not insignificant to
  // accumulation, but exp(-16) definitely is.
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum =
      gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  for (int i = 0; i < outer_size; ++i) {
    InputT max_in_row = std::numeric_limits<InputT>::min();
    for (int c = 0; c < depth; ++c) {
      max_in_row = std::max(max_in_row, input_data[i * depth + c]);
    }

    FixedPointAccum sum_of_exps = FixedPointAccum::Zero();
    for (int c = 0; c < depth; ++c) {
      int32_t input_diff =
          static_cast<int32_t>(input_data[i * depth + c]) - max_in_row;
      if (input_diff >= diff_min) {
        const int32_t input_diff_rescaled =
            MultiplyByQuantizedMultiplierGreaterThanOne(
                input_diff, input_beta_multiplier, input_beta_left_shift);
        const FixedPointScaledDiff scaled_diff_f8 =
            FixedPointScaledDiff::FromRaw(input_diff_rescaled);
        sum_of_exps = sum_of_exps + gemmlowp::Rescale<kAccumulationIntegerBits>(
                                        exp_on_negative_values(scaled_diff_f8));
      }
    }

    int num_bits_over_unit;
    FixedPoint0 shifted_scale = FixedPoint0::FromRaw(GetReciprocal(
        sum_of_exps.raw(), kAccumulationIntegerBits, &num_bits_over_unit));

    for (int c = 0; c < depth; ++c) {
      int32_t input_diff =
          static_cast<int32_t>(input_data[i * depth + c]) - max_in_row;
      if (input_diff >= diff_min) {
        const int32_t input_diff_rescaled =
            MultiplyByQuantizedMultiplierGreaterThanOne(
                input_diff, input_beta_multiplier, input_beta_left_shift);
        const FixedPointScaledDiff scaled_diff_f8 =
            FixedPointScaledDiff::FromRaw(input_diff_rescaled);

        FixedPoint0 exp_in_0 = exp_on_negative_values(scaled_diff_f8);
        int32_t unsat_output = gemmlowp::RoundingDivideByPOT(
            (shifted_scale * exp_in_0).raw(),
            num_bits_over_unit + 31 - (sizeof(OutputT) * 8));

        const int32_t shifted_output =
            unsat_output +
            static_cast<int32_t>(std::numeric_limits<OutputT>::min());

        output_data[i * depth + c] = static_cast<OutputT>(std::max(
            std::min(shifted_output,
                     static_cast<int32_t>(std::numeric_limits<OutputT>::max())),
            static_cast<int32_t>(std::numeric_limits<OutputT>::min())));
      } else {
        output_data[i * depth + c] = std::numeric_limits<OutputT>::min();
      }
    }
  }
}

// Computes exp(input - max_input)
inline int16_t SoftMaxCalculateExp(const SoftmaxParams& params,
                                   const int16_t* input_data, const int depth,
                                   int16_t max_in_row, int i, int c) {
  int32_t input_diff = input_data[i * depth + c] - max_in_row;
  // scale the input_diff such that [-65535, 0] correspond to [-10.0, 0.0]
  // exp lut generated with range [-10, 0], as exp(-10) is negligible.
  int32_t scaled_diff = MultiplyByQuantizedMultiplier(
      input_diff, params.input_multiplier, params.input_left_shift);
  // recenter to [-32768, 32767]
  int32_t sym_scaled_diff = scaled_diff + 32767;
  int16_t sat_sym_scaled_diff =
      std::min(std::max(sym_scaled_diff, static_cast<int32_t>(-32768)),
               static_cast<int32_t>(32767));
  // apply the exp() LUT activation function
  return LUTLookup(sat_sym_scaled_diff, params.exp_lut);
}
// Quantized softmax with int16_t input and int16_t output.
inline void SoftmaxInt16(const SoftmaxParams& params,
                         const RuntimeShape& input_shape,
                         const int16_t* input_data,
                         const RuntimeShape& output_shape,
                         int16_t* output_data) {
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  for (int i = 0; i < outer_size; ++i) {
    // Find the largest element
    int16_t max_in_row = std::numeric_limits<int16_t>::min();
    for (int c = 0; c < depth; ++c) {
      max_in_row = std::max(max_in_row, input_data[i * depth + c]);
    }

    // This loops computes the exp values and their sum. We will need the exp
    // values later on in the function so we cache them in the output_data
    // buffer. This is an optimization done to avoid calculating the exp values
    // twice making use of the output_data buffer as scratch memory.
    int32_t sum_of_exps = 0;  // Q16.15 fixed point format.
    int16_t* exp_results_Q015 = output_data + i * depth;
    for (int c = 0; c < depth; ++c) {
      exp_results_Q015[c] =
          SoftMaxCalculateExp(params, input_data, depth, max_in_row, i, c);
      sum_of_exps += exp_results_Q015[c];
    }

    // Compute the reciprocal 1/sum_of_exps
    uint8_t headroom_plus_one =
        CountLeadingZeros(static_cast<uint32_t>(sum_of_exps));
    int32_t shifted_sum =
        ((static_cast<int64_t>(sum_of_exps) << (headroom_plus_one - 1)) +
         (1 << 13)) >>
        14;
    // since the LUT computes 1/(1 + x) we need to first compute x = (sum - 1).
    // also, the LUT expects a symmetrical input, so we must also recenter x
    // from [0, 65535] to [-32768, 32767].
    int32_t sym_shifted_sum = shifted_sum + (-((1 << 15) + (1 << 16)));
    int16_t sat_sym_shifted_sum = static_cast<int16_t>(
        std::min(std::max(sym_shifted_sum, static_cast<int32_t>(-32768)),
                 static_cast<int32_t>(32767)));
    // apply 1/(1 + x) LUT activation function
    int16_t reciprocal_scale_Q015 =
        LUTLookup(sat_sym_shifted_sum, params.one_over_one_plus_x_lut);

    // Rescale the exp_result with reciprocal
    // range of output is [0, 32767] correspond to [0.0, 1.0]
    for (int c = 0; c < depth; ++c) {
      uint8_t right_shift = 31 - headroom_plus_one;
      int64_t round = 1 << (right_shift - 1);
      int32_t result = (static_cast<int64_t>(exp_results_Q015[c]) *
                            static_cast<int64_t>(reciprocal_scale_Q015) +
                        round) >>
                       right_shift;
      output_data[i * depth + c] = static_cast<int16_t>(
          std::min(std::max(result, static_cast<int32_t>(0)),
                   static_cast<int32_t>(32767)));
    }
  }
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_
