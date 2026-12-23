/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "fast_ops.h"  // AAML: deferred RESHAPE / TRANSPOSE
#include "npu_gemm.h"  // AAML: G2 column sums captured by the V projection
#include "bert_plan.h"

namespace tflite {
namespace {

constexpr int kInputLhsTensor = 0;
constexpr int kInputRhsTensor = 1;
constexpr int kOutputTensor = 0;

struct QuantizationOpData {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;  // exponent

  // The range of the fused activation layer. For example for kNone and
  // int8_t these would be -128 and 127.
  int32_t output_activation_min;
  int32_t output_activation_max;

  int32_t lhs_zero_point;
  int32_t rhs_zero_point;
  int32_t output_zero_point;
};

struct OpData {
  QuantizationOpData* quantization;

  // Transpose tensors and state
  TfLiteEvalTensor* lhs_transposed_tensor;
  TfLiteEvalTensor* rhs_transposed_tensor;
  bool rhs_is_transposed;
  bool lhs_is_constant_tensor;
  bool rhs_is_constant_tensor;
};

struct OpContext {
  OpContext(TfLiteContext* context, TfLiteNode* node)
      : params(static_cast<TfLiteBatchMatMulParams*>(node->builtin_data)),
        op_data(static_cast<OpData*>(node->user_data)) {}

  TfLiteBatchMatMulParams* params;
  OpData* op_data;
};

struct PrepareOpContext : OpContext {
  PrepareOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        micro_context_(GetMicroContext(context)),
        lhs(micro_context_->AllocateTempInputTensor(node, kInputLhsTensor)),
        rhs(micro_context_->AllocateTempInputTensor(node, kInputRhsTensor)),
        output(micro_context_->AllocateTempOutputTensor(node, kOutputTensor)) {}

  ~PrepareOpContext() {
    if (lhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(lhs);
    }
    if (rhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(rhs);
    }
    if (output != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(output);
    }
  }

 private:
  MicroContext* micro_context_;

 public:
  TfLiteTensor* lhs;
  TfLiteTensor* rhs;
  TfLiteTensor* output;
};

struct EvalOpContext : OpContext {
  EvalOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        lhs(tflite::micro::GetEvalInput(context, node, kInputLhsTensor)),
        rhs(tflite::micro::GetEvalInput(context, node, kInputRhsTensor)),
        output(tflite::micro::GetEvalOutput(context, node, kOutputTensor)) {}

  const TfLiteEvalTensor* lhs;
  const TfLiteEvalTensor* rhs;
  TfLiteEvalTensor* output;
};

TfLiteStatus ReshapeOutputTensor(TfLiteContext* context, TfLiteNode* node,
                                 const RuntimeShape& extended_lhs_shape,
                                 const RuntimeShape& extended_rhs_shape,
                                 bool adj_x, bool adj_y, int output_rank,
                                 TfLiteTensor* output) {
  int64_t orig_size = NumElements(output);

  // make sure the new output dims rank does not exceed the original rank
  TF_LITE_ENSURE(context, output_rank <= NumDimensions(output));

  // make sure output tensor dims are not in the FlatBuffer
  TfLiteEvalTensor* output_eval =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  TF_LITE_ENSURE_OK(context, tflite::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  // Fill in any broadcast dimensions.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    int broadcast_dim = lhs_dim;
    if ((lhs_dim != rhs_dim) && (lhs_dim == 1)) {
      broadcast_dim = rhs_dim;
    }
    output->dims->data[i] = broadcast_dim;
  }
  // Fill in the matmul dimensions.
  int lhs_rows_index = adj_x ? output_rank - 1 : output_rank - 2;
  int rhs_cols_index = adj_y ? output_rank - 2 : output_rank - 1;

  output->dims->data[output_rank - 2] = extended_lhs_shape.Dims(lhs_rows_index);
  output->dims->data[output_rank - 1] = extended_rhs_shape.Dims(rhs_cols_index);
  output->dims->size = output_rank;

  // Check that output tensor has not been resized
  // since TFLM doesn't support tensor resizing.
  TF_LITE_ENSURE_EQ(context, orig_size, NumElements(output));

  return kTfLiteOk;
}

TfLiteEvalTensor* AllocInitTransposeTensorFromTfLiteTensor(
    TfLiteContext* context, const TfLiteTensor& tensor) {
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteEvalTensor* eval_tensor = static_cast<TfLiteEvalTensor*>(
      micro_context->AllocatePersistentBuffer(sizeof(TfLiteEvalTensor)));
  if (eval_tensor == nullptr) {
    return nullptr;
  }

  eval_tensor->type = tensor.type;

  const int tensor_rank = NumDimensions(&tensor);
  const size_t eval_dims_size = TfLiteIntArrayGetSizeInBytes(tensor_rank);
  eval_tensor->dims = static_cast<TfLiteIntArray*>(
      micro_context->AllocatePersistentBuffer(eval_dims_size));
  if (eval_tensor->dims == nullptr) {
    return nullptr;
  }
  eval_tensor->dims->size = tensor_rank;
  for (int i = 0; i < tensor_rank - 2; ++i) {
    eval_tensor->dims->data[i] = tensor.dims->data[i];
  }
  // Swap last two dimensions.
  eval_tensor->dims->data[tensor_rank - 2] = tensor.dims->data[tensor_rank - 1];
  eval_tensor->dims->data[tensor_rank - 1] = tensor.dims->data[tensor_rank - 2];

  const size_t eval_data_size = static_cast<size_t>(NumElements(&tensor)) *
                                TfLiteTypeGetSize(tensor.type);
  eval_tensor->data.data =
      micro_context->AllocatePersistentBuffer(eval_data_size);
  if (eval_tensor->data.data == nullptr) {
    return nullptr;
  }

  return eval_tensor;
}

// Initializes tensors to store transposed operands.
// Allocate storage for hybrid quantization if needed.
// Allocate normal quantization data if needed.
TfLiteStatus InitializeTemporaries(TfLiteContext* context, TfLiteNode* node,
                                   const PrepareOpContext& op_context) {
  OpData* op_data = op_context.op_data;
  const TfLiteTensor* lhs = op_context.lhs;
  const TfLiteTensor* rhs = op_context.rhs;
  MicroContext* micro_context = GetMicroContext(context);

  op_data->quantization = nullptr;
  op_data->lhs_transposed_tensor = nullptr;
  op_data->rhs_transposed_tensor = nullptr;

  if (lhs->type == kTfLiteInt8 || lhs->type == kTfLiteInt16) {
    op_data->quantization = static_cast<decltype(op_data->quantization)>(
        micro_context->AllocatePersistentBuffer(
            sizeof(*op_data->quantization)));
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
  }

  // tensor for Transposed LHS;
  if (op_context.params->adj_x) {
    op_data->lhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *lhs);
    TF_LITE_ENSURE(context, op_data->lhs_transposed_tensor != nullptr);
  }

  // We need a buffer for the RHS if we need to transpose the RHS. We
  // transpose by default, so that the two inputs (LHS and RHS) are in a proper
  // layout for our fast matrix multiplication routines. If the transpose flag
  // is set by the caller, the data is already in the desired layout.
  if (!op_context.params->adj_y) {
    op_data->rhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *rhs);
    TF_LITE_ENSURE(context, op_data->rhs_transposed_tensor != nullptr);
  }

  return kTfLiteOk;
}

template <typename Scalar>
void TransposeRowsColumnsImpl(const TfLiteEvalTensor& tensor_in,
                              TfLiteEvalTensor* tensor_out) {
  const Scalar* input = tflite::micro::GetTensorData<Scalar>(&tensor_in);
  Scalar* output = tflite::micro::GetTensorData<Scalar>(tensor_out);
  RuntimeShape transposed_shape(tflite::micro::GetTensorShape(&tensor_in));
  RuntimeShape shape(transposed_shape);
  TransposeParams params;
  const int rank = shape.DimensionsCount();
  params.perm_count = rank;
  for (int i = 0; i < rank - 2; ++i) {
    params.perm[i] = i;
  }
  // Transpose the last two dimensions.
  params.perm[rank - 2] = rank - 1;
  params.perm[rank - 1] = rank - 2;
  transposed_shape.SetDim(rank - 1, shape.Dims(rank - 2));
  transposed_shape.SetDim(rank - 2, shape.Dims(rank - 1));
  reference_ops::Transpose(params, shape, input, transposed_shape, output);
}

// AAML final project: int8 [..., R, C] -> [..., C, R] in 4 x 4 blocks: four
// word loads give a 4 x 4 byte block, which is written out transposed. Same
// bytes as the generic transpose; falls back to it when rows are not word
// aligned.
bool TransposeRowsColumnsInt8(const TfLiteEvalTensor& tensor_in,
                              TfLiteEvalTensor* tensor_out) {
  const RuntimeShape shape = tflite::micro::GetTensorShape(&tensor_in);
  const int rank = shape.DimensionsCount();
  if (rank < 2) return false;
  const int R = shape.Dims(rank - 2), C = shape.Dims(rank - 1);
  if (R <= 0 || C <= 0 || (C & 3)) return false;
  const int8_t* in = tflite::micro::GetTensorData<int8_t>(&tensor_in);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(tensor_out);
  if ((uintptr_t)in & 3) return false;
  const int plane = R * C;
  const int batches = shape.FlatSize() / plane;
  npu_hw::zero_lines(out, (size_t)batches * plane);   // all of it is written below
  const int R4 = R & ~3;
  for (int b = 0; b < batches; ++b) {
    const int8_t* ib = in + (size_t)b * plane;
    int8_t* ob = out + (size_t)b * plane;
    for (int r = 0; r < R4; r += 4) {
      const uint32_t* p0 = reinterpret_cast<const uint32_t*>(ib + (size_t)r * C);
      const uint32_t* p1 = p0 + C / 4;
      const uint32_t* p2 = p1 + C / 4;
      const uint32_t* p3 = p2 + C / 4;
      for (int c4 = 0; c4 < C / 4; ++c4) {
        const uint32_t w0 = p0[c4], w1 = p1[c4], w2 = p2[c4], w3 = p3[c4];
        int8_t* o = ob + (size_t)(4 * c4) * R + r;
        for (int k = 0; k < 4; ++k, o += R) {
          const int sh = 8 * k;
          o[0] = (int8_t)(w0 >> sh);
          o[1] = (int8_t)(w1 >> sh);
          o[2] = (int8_t)(w2 >> sh);
          o[3] = (int8_t)(w3 >> sh);
        }
      }
    }
    for (int r = R4; r < R; ++r)
      for (int c = 0; c < C; ++c) ob[(size_t)c * R + r] = ib[(size_t)r * C + c];
  }
  return true;
}

TfLiteStatus TransposeRowsColumns(const TfLiteEvalTensor& tensor_in,
                                  TfLiteEvalTensor* tensor_out) {
  if (tensor_in.type == kTfLiteFloat32) {
    TransposeRowsColumnsImpl<float>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt8) {
    if (!TransposeRowsColumnsInt8(tensor_in, tensor_out)) {
      TransposeRowsColumnsImpl<int8_t>(tensor_in, tensor_out);
    }
#if FASTOPS_VERIFY
    else {   // host check: same bytes as the generic transpose
      static int8_t ref[1 << 17];
      const int n = tflite::micro::GetTensorShape(&tensor_in).FlatSize();
      if (n > (int)sizeof(ref)) abort();
      int8_t* got = tflite::micro::GetTensorData<int8_t>(tensor_out);
      static int8_t keep[1 << 17];
      memcpy(keep, got, n);
      TransposeRowsColumnsImpl<int8_t>(tensor_in, tensor_out);
      memcpy(ref, got, n);
      memcpy(got, keep, n);
      ++fastops::VerifiedCalls();
      if (memcmp(ref, keep, n) != 0) {
        fprintf(stderr, "TransposeRowsColumnsInt8 mismatch\n");
        abort();
      }
    }
#endif
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt16) {
    TransposeRowsColumnsImpl<int16_t>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else {
    MicroPrintf(
        "BATCH_MATMUL can only transpose tensors with FLOAT32, INT8, INT16 "
        "type.");
  }
  return kTfLiteError;
}

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape) {
  RuntimeShape swapped_shape(shape);
  const int32_t dims = shape.DimensionsCount();
  swapped_shape.SetDim(dims - 2, shape.Dims(dims - 1));
  swapped_shape.SetDim(dims - 1, shape.Dims(dims - 2));
  return swapped_shape;
}

void* BatchMatMulInit(TfLiteContext* context, const char* buffer,
                      size_t length) {
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  MicroContext* micro_context = GetMicroContext(context);
  return micro_context->AllocatePersistentBuffer(sizeof(OpData));
}

TfLiteStatus BatchMatMulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  PrepareOpContext op_context(context, node);
  const TfLiteTensor* lhs_data = op_context.lhs;
  TF_LITE_ENSURE(context, lhs_data != nullptr);
  const TfLiteTensor* rhs_data = op_context.rhs;
  TF_LITE_ENSURE(context, rhs_data != nullptr);
  TfLiteTensor* output = op_context.output;
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE(context, lhs_data->type == kTfLiteFloat32 ||
                              lhs_data->type == kTfLiteInt8 ||
                              lhs_data->type == kTfLiteInt16);
  TF_LITE_ENSURE(context, rhs_data->type == kTfLiteFloat32 ||
                              rhs_data->type == kTfLiteInt8 ||
                              rhs_data->type == kTfLiteInt16);
  // Both inputs should be of the same type.
  // Hybrid input (FLOAT32 LHS, INT8 RHS) is not supported.
  TF_LITE_ENSURE(context, lhs_data->type == rhs_data->type);
  // LHS input must match output type.  INT32 output not supported.
  TF_LITE_ENSURE(context, lhs_data->type == output->type);

  const int lhs_rank = NumDimensions(lhs_data);
  const int rhs_rank = NumDimensions(rhs_data);
  // Support dimensions between 2 and 5, inclusive.
  TF_LITE_ENSURE(context, lhs_rank >= 2);
  TF_LITE_ENSURE(context, lhs_rank <= 5);
  TF_LITE_ENSURE(context, rhs_rank >= 2);
  TF_LITE_ENSURE(context, rhs_rank <= 5);

  TF_LITE_ENSURE_OK(context, InitializeTemporaries(context, node, op_context));

  OpData* op_data = op_context.op_data;
  // If the RHS is constant, we only transpose once.
  op_data->rhs_is_transposed = false;
  op_data->lhs_is_constant_tensor = IsConstantTensor(lhs_data);
  op_data->rhs_is_constant_tensor = IsConstantTensor(rhs_data);

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (lhs_data->type == kTfLiteInt8 || lhs_data->type == kTfLiteInt16) {
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
    double real_multiplier = 0.0;
    TF_LITE_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, lhs_data, rhs_data, output, &real_multiplier));
    QuantizeMultiplier(real_multiplier,
                       &op_data->quantization->output_multiplier,
                       &op_data->quantization->output_shift);
    // BatchMatMul has no fused activation functions. Therefore, set
    // output activation min and max to min and max of int8_t or int16_t type.
    if (lhs_data->type == kTfLiteInt8) {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int8_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int8_t>::max();
    } else {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int16_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int16_t>::max();

      TF_LITE_ENSURE_EQ(context, lhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, rhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);
    }

    op_data->quantization->lhs_zero_point = lhs_data->params.zero_point;
    op_data->quantization->rhs_zero_point = rhs_data->params.zero_point;
    op_data->quantization->output_zero_point = output->params.zero_point;
  }

  const int output_rank = std::max(lhs_rank, rhs_rank);
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(lhs_data));
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(rhs_data));

  // Ensure any batch dimensions obey broacasting rules.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    if (lhs_dim != rhs_dim) {
      if (lhs_dim != 1) {
        TF_LITE_ENSURE_EQ(context, rhs_dim, 1);
      }
    }
  }
  bool adj_x = op_context.params->adj_x;
  bool adj_y = op_context.params->adj_y;
  // Ensure other dimensions work for matrix multiplication.
  int accum_dim_lhs = adj_x ? extended_lhs_shape.Dims(output_rank - 2)
                            : extended_lhs_shape.Dims(output_rank - 1);
  int accum_dim_rhs = adj_y ? extended_rhs_shape.Dims(output_rank - 1)
                            : extended_rhs_shape.Dims(output_rank - 2);

  TF_LITE_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs);
  TfLiteStatus status =
      ReshapeOutputTensor(context, node, extended_lhs_shape, extended_rhs_shape,
                          adj_x, adj_y, output_rank, output);
  return status;
}

TfLiteStatus EvalInt8(TfLiteContext* context, const OpData& data,
                      const RuntimeShape& lhs_shape,
                      const TfLiteEvalTensor& lhs,
                      const RuntimeShape& rhs_shape,
                      const TfLiteEvalTensor& rhs,
                      const RuntimeShape& output_shape,
                      TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int8_t, int32_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int8_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int8_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int8_t>(output));

  return kTfLiteOk;
}

TfLiteStatus EvalInt16(TfLiteContext* context, const OpData& data,
                       const RuntimeShape& lhs_shape,
                       const TfLiteEvalTensor& lhs,
                       const RuntimeShape& rhs_shape,
                       const TfLiteEvalTensor& rhs,
                       const RuntimeShape& output_shape,
                       TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int16_t, int64_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int16_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int16_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int16_t>(output));

  return kTfLiteOk;
}

// Perform a batch matrix multiply on
// LHS <..., A, B>  X  RHS<..., B, C>
// where the leading dimensions of LHS and RHS obey broadcasting rules
// (this Op will apply broadcasting rules).
// AAML final project: int8 x int8 with a single LHS row (attention P x V once
// bert_plan has found that every row of P is the same, and the last layer's
// row 0). out[c] = sum_k (lhs[k] - zl) * (rhs[k][c] - zr), read straight from
// the untransposed RHS, so the RHS transpose (and the NPU repack of K = 125)
// is not needed. Same integer sum and requantization as the reference.
// rrow / rb2: if non-zero, the RHS is read with row stride rrow and stride
// rb2 along the third batch dim (a lazy TRANSPOSE, fastops::LazyTr); the
// result is then built in a buffer first, as the output may overlap the RHS.
bool GemvRowInt8(const OpData& data, const RuntimeShape& lhs_s, const int8_t* lhs,
                 const RuntimeShape& rhs_s, const int8_t* rhs,
                 const RuntimeShape& out_s, int8_t* out, int rrow = 0, int rb2 = 0) {
  if (lhs_s.DimensionsCount() > 5 || rhs_s.DimensionsCount() > 5 ||
      out_s.DimensionsCount() > 5) return false;
  const RuntimeShape l = RuntimeShape::ExtendedShape(5, lhs_s);
  const RuntimeShape r = RuntimeShape::ExtendedShape(5, rhs_s);
  const RuntimeShape o = RuntimeShape::ExtendedShape(5, out_s);
  const int K = l.Dims(4), N = r.Dims(4);
  if (l.Dims(3) != 1 || r.Dims(3) != K || o.Dims(3) != 1 || o.Dims(4) != N ||
      N > 512) return false;
  int ls[3], rs[3];
  for (int i = 0; i < 3; ++i) {
    if ((l.Dims(i) != 1 && l.Dims(i) != o.Dims(i)) ||
        (r.Dims(i) != 1 && r.Dims(i) != o.Dims(i))) return false;
  }
  ls[2] = l.Dims(2) == 1 ? 0 : K;
  ls[1] = l.Dims(1) == 1 ? 0 : K * l.Dims(2);
  ls[0] = l.Dims(0) == 1 ? 0 : K * l.Dims(2) * l.Dims(1);
  rs[2] = r.Dims(2) == 1 ? 0 : K * N;
  rs[1] = r.Dims(1) == 1 ? 0 : K * N * r.Dims(2);
  rs[0] = r.Dims(0) == 1 ? 0 : K * N * r.Dims(2) * r.Dims(1);
  const int row_stride = rrow ? rrow : N;
  static int8_t tmp[4096];
  int8_t* const out_final = out;
  const int out_n = o.FlatSize();
  if (rrow) {
    if (r.Dims(0) != 1 || r.Dims(1) != 1 || out_n > (int)sizeof(tmp)) return false;
    rs[2] = r.Dims(2) == 1 ? 0 : rb2;
    out = tmp;
  }
  const QuantizationOpData& q = *data.quantization;
  const int32_t zl = q.lhs_zero_point, zr = q.rhs_zero_point;
  int32_t acc[512];
  // Lazy RHS (rows of all heads side by side, row_stride = heads * N) and every
  // head's P row constant: one sweep over the K rows gives the column sums of
  // all heads at once (the per-head path below reads each row in N-byte pieces,
  // once per head). Same integer sums, same requantization.
  if (rrow && o.Dims(0) == 1 && o.Dims(1) == 1 && rb2 == N && o.Dims(2) * N == rrow &&
      rrow <= 512 && (rrow & 15) == 0 && ((uintptr_t)rhs & 3) == 0 && K <= 257) {
    const int H = o.Dims(2);
    bool same = true;
    for (int h = 0; h < H && same; ++h) {
      const int8_t* lp = lhs + h * ls[2];
      for (int k = 0; k < K; ++k) same &= lp[k] == lp[0];
    }
    if (same) {
      uint32_t ev[128], od[128];
      const int nw = rrow / 4;
      // G2: the V projection already summed its columns while writing V
      GemmColSums& cs = gemm_colsums();
      const bool have = cs.op >= 0 && cs.op == bertplan::CurrentOp() &&
                        cs.inf == bertplan::GetStats().inferences && cs.buf == fastops::LazyT().orig &&
                        cs.rows == K && cs.n == rrow;
      cs.op = -1;   // one use
      const bool direct = have && cs.direct;
      if (have && !direct) {
        ++cs.used;
        for (int w = 0; w < nw; ++w) { ev[w] = cs.ev[w]; od[w] = cs.od[w]; }
      } else if (direct) {
        ++cs.used;
      } else
      // 4-word column strips: the 8 lane sums stay in registers while the K
      // rows are walked (a strip's K lines also serve the next strip)
      {
      const uint32_t* base = reinterpret_cast<const uint32_t*>(rhs);
      for (int w = 0; w < nw; w += 4) {
        uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        const uint32_t* row = base + w;
        for (int k = 0; k < K; ++k, row += nw) {
          const uint32_t u0 = row[0] ^ 0x80808080u, u1 = row[1] ^ 0x80808080u;
          const uint32_t u2 = row[2] ^ 0x80808080u, u3 = row[3] ^ 0x80808080u;
          e0 += u0 & 0x00ff00ffu; o0 += (u0 >> 8) & 0x00ff00ffu;
          e1 += u1 & 0x00ff00ffu; o1 += (u1 >> 8) & 0x00ff00ffu;
          e2 += u2 & 0x00ff00ffu; o2 += (u2 >> 8) & 0x00ff00ffu;
          e3 += u3 & 0x00ff00ffu; o3 += (u3 >> 8) & 0x00ff00ffu;
        }
        ev[w] = e0; ev[w + 1] = e1; ev[w + 2] = e2; ev[w + 3] = e3;
        od[w] = o0; od[w + 1] = o1; od[w + 2] = o2; od[w + 3] = o3;
      }
      }
      const int32_t bias = 128 * K;
      for (int h = 0; h < H; ++h) {
        const int32_t pk = lhs[h * ls[2]] - zl;
        const int32_t zp = zr * (K * pk);   // zr * sum_k (P[k] - zl)
        int32_t* ap = acc + h * N;
        for (int c = 0; c < N; ++c) {
          int32_t colsum;
          if (direct) {
            colsum = cs.sum[h * N + c];
          } else {
            const int w = (h * N + c) >> 2, j = c & 3;
            const uint32_t s = (j & 1) ? od[w] : ev[w];
            colsum = (int32_t)((j & 2) ? (s >> 16) : (s & 0xffff)) - bias;
          }
          ap[c] = pk * colsum - zp;
        }
      }
      if (!npu_requant_s8(acc, rrow, q.output_multiplier, q.output_shift, q.output_zero_point,
                          q.output_activation_min, q.output_activation_max, out_final)) {
        for (int c = 0; c < rrow; ++c) {
          int32_t v = MultiplyByQuantizedMultiplier(acc[c], q.output_multiplier,
                                                    q.output_shift) + q.output_zero_point;
          if (v < q.output_activation_min) v = q.output_activation_min;
          if (v > q.output_activation_max) v = q.output_activation_max;
          out_final[c] = static_cast<int8_t>(v);
        }
      }
      return true;
    }
  }
  for (int b0 = 0; b0 < o.Dims(0); ++b0)
    for (int b1 = 0; b1 < o.Dims(1); ++b1)
      for (int b2 = 0; b2 < o.Dims(2); ++b2) {
        const int8_t* lp = lhs + b0 * ls[0] + b1 * ls[1] + b2 * ls[2];
        const int8_t* rp = rhs + b0 * rs[0] + b1 * rs[1] + b2 * rs[2];
        int8_t* op = out + ((b0 * o.Dims(1) + b1) * o.Dims(2) + b2) * N;
        int32_t psum = 0;
        bool same = true;
        for (int k = 0; k < K; ++k) {
          psum += lp[k] - zl;
          same &= lp[k] == lp[0];
        }
        // Every P[k] equal (the softmax of a constant row, layers where the
        // attention scores are constant): sum_k p * V[k][c] = p * sum_k V[k][c].
        // Column sums 4 bytes at a time: u = v + 128 in [0, 255], two 16-bit
        // lanes per word; K <= 257 rows cannot overflow a lane (257 * 255 < 65536).
        if (same && (N & 3) == 0 && (row_stride & 3) == 0 && N <= 512 && K <= 257 &&
            ((uintptr_t)rp & 3) == 0) {
          uint32_t ev[128], od[128];   // lanes: bytes 0/2 and 1/3 of each word
          const int nw = N / 4;
          for (int w = 0; w < nw; ++w) ev[w] = od[w] = 0;
          const uint32_t* row = reinterpret_cast<const uint32_t*>(rp);
          const int rw = row_stride / 4;
          for (int k = 0; k < K; ++k, row += rw)
            for (int w = 0; w < nw; ++w) {
              const uint32_t u = row[w] ^ 0x80808080u;
              ev[w] += u & 0x00ff00ffu;
              od[w] += (u >> 8) & 0x00ff00ffu;
            }
          const int32_t pk = lp[0] - zl, bias = 128 * K;
          for (int w = 0; w < nw; ++w) {
            acc[4 * w + 0] = pk * ((int32_t)(ev[w] & 0xffff) - bias);
            acc[4 * w + 1] = pk * ((int32_t)(od[w] & 0xffff) - bias);
            acc[4 * w + 2] = pk * ((int32_t)(ev[w] >> 16) - bias);
            acc[4 * w + 3] = pk * ((int32_t)(od[w] >> 16) - bias);
          }
        } else if (K <= 256) {
        // Skip zero P[k] entries (masked/zero-probability softmax positions).
        int16_t nz_k[256];
        int32_t nz_pk[256];
        int nnz = 0;
        for (int k = 0; k < K; ++k) {
          const int32_t pk = lp[k] - zl;
          if (pk != 0) {
            nz_k[nnz] = (int16_t)k;
            nz_pk[nnz] = pk;
            ++nnz;
          }
        }
        int c0 = 0;
        for (; c0 + 8 <= N; c0 += 8) {
          int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
          const int8_t* rbase = rp + c0;
          for (int i = 0; i < nnz; ++i) {
            const int8_t* row = rbase + (size_t)nz_k[i] * row_stride;
            const int32_t pk = nz_pk[i];
            a0 += pk * row[0]; a1 += pk * row[1]; a2 += pk * row[2]; a3 += pk * row[3];
            a4 += pk * row[4]; a5 += pk * row[5]; a6 += pk * row[6]; a7 += pk * row[7];
          }
          acc[c0] = a0; acc[c0 + 1] = a1; acc[c0 + 2] = a2; acc[c0 + 3] = a3;
          acc[c0 + 4] = a4; acc[c0 + 5] = a5; acc[c0 + 6] = a6; acc[c0 + 7] = a7;
        }
        for (; c0 < N; ++c0) {
          int32_t a = 0;
          for (int i = 0; i < nnz; ++i) a += nz_pk[i] * rp[(size_t)nz_k[i] * row_stride + c0];
          acc[c0] = a;
        }
        } else {
        // 8 output channels at a time, accumulators in registers
        int c0 = 0;
        for (; c0 + 8 <= N; c0 += 8) {
          int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
          const int8_t* row = rp + c0;
          for (int k = 0; k < K; ++k, row += row_stride) {
            const int32_t pk = lp[k] - zl;
            a0 += pk * row[0]; a1 += pk * row[1]; a2 += pk * row[2]; a3 += pk * row[3];
            a4 += pk * row[4]; a5 += pk * row[5]; a6 += pk * row[6]; a7 += pk * row[7];
          }
          acc[c0] = a0; acc[c0 + 1] = a1; acc[c0 + 2] = a2; acc[c0 + 3] = a3;
          acc[c0 + 4] = a4; acc[c0 + 5] = a5; acc[c0 + 6] = a6; acc[c0 + 7] = a7;
        }
        for (; c0 < N; ++c0) {
          int32_t a = 0;
          for (int k = 0; k < K; ++k) a += (lp[k] - zl) * rp[k * row_stride + c0];
          acc[c0] = a;
        }
        }
        for (int c = 0; c < N; ++c) {
          int32_t v = MultiplyByQuantizedMultiplier(acc[c] - zr * psum, q.output_multiplier,
                                                    q.output_shift) + q.output_zero_point;
          if (v < q.output_activation_min) v = q.output_activation_min;
          if (v > q.output_activation_max) v = q.output_activation_max;
          op[c] = static_cast<int8_t>(v);
        }
      }
  if (rrow) memcpy(out_final, tmp, out_n);
  return true;
}

// We assume that LHS and RHS are both row oriented (adjacent values in memory
// are in the same row) and will output in the same memory layout. However,
// our fast GEMM libraries assume RCC layout (LHS row oriented,
// RHS column oriented, output column oriented). Therefore, we perform
// RHS <..., C, B> X LHS <..., B, A>
// where output is a C X A column-oriented, which is equivalent to
// A X C row-oriented.
// 4x4 byte transpose: rows w0..w3 in, columns out (little endian).
inline void Transpose4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                         uint32_t* c0, uint32_t* c1, uint32_t* c2, uint32_t* c3) {
  const uint32_t t0 = (w0 & 0x00ff00ffu) | ((w1 << 8) & 0xff00ff00u);
  const uint32_t t1 = ((w0 >> 8) & 0x00ff00ffu) | (w1 & 0xff00ff00u);
  const uint32_t t2 = (w2 & 0x00ff00ffu) | ((w3 << 8) & 0xff00ff00u);
  const uint32_t t3 = ((w2 >> 8) & 0x00ff00ffu) | (w3 & 0xff00ff00u);
  *c0 = (t0 & 0xffffu) | (t2 << 16);
  *c1 = (t1 & 0xffffu) | (t3 << 16);
  *c2 = (t0 >> 16) | (t2 & 0xffff0000u);
  *c3 = (t1 >> 16) | (t3 & 0xffff0000u);
}

// V [H][K][D] -> per head V^T [D][Kp], zero past K. v must be word aligned
// and D a multiple of 4. kD / kKp (when not 0) fix D / Kp at compile time.
// Tiled k0-outer (32 rows of vh stay hot in D-cache across all d0 strips).
template <int kD, int kKp>
void PadTransposeV(const int8_t* v, int8_t* pw, int H, int K, int D_, int Kp_) {
  const int D = kD ? kD : D_, Kp = kKp ? kKp : Kp_;
  const int K4 = K & ~3;
  const bool zero_ok = NPU_CBO_ZERO && (Kp & 31) == 0 && (((uintptr_t)pw & 31) == 0);
  for (int h = 0; h < H; ++h) {
    const int8_t* vh = v + (size_t)h * K * D;
    int8_t* ph = pw + (size_t)h * D * Kp;
    int k0 = 0;
    for (; k0 + 32 <= K4; k0 += 32) {
      const int8_t* s_base = vh + (size_t)k0 * D;
      for (int d0 = 0; d0 < D; d0 += 4) {
        int8_t* o = ph + (size_t)d0 * Kp + k0;
        if (zero_ok) {
          npu_hw::cbo_zero_line(o);
          npu_hw::cbo_zero_line(o + Kp);
          npu_hw::cbo_zero_line(o + 2 * Kp);
          npu_hw::cbo_zero_line(o + 3 * Kp);
        }
        const int8_t* s = s_base + d0;
        for (int j = 0; j < 8; ++j, s += 4 * D, o += 4) {
          uint32_t c0, c1, c2, c3;
          Transpose4x4(*(const uint32_t*)s, *(const uint32_t*)(s + D),
                       *(const uint32_t*)(s + 2 * D), *(const uint32_t*)(s + 3 * D),
                       &c0, &c1, &c2, &c3);
          *(uint32_t*)o = c0;
          *(uint32_t*)(o + Kp) = c1;
          *(uint32_t*)(o + 2 * Kp) = c2;
          *(uint32_t*)(o + 3 * Kp) = c3;
        }
      }
    }
    for (; k0 < Kp; k0 += 32) {
      const int kend = k0 + 32 < Kp ? k0 + 32 : Kp;
      const int8_t* s_base = vh + (size_t)k0 * D;
      for (int d0 = 0; d0 < D; d0 += 4) {
        int8_t* o_row = ph + (size_t)d0 * Kp;
        if (zero_ok && k0 + 32 <= Kp) {
          npu_hw::cbo_zero_line(o_row + k0);
          npu_hw::cbo_zero_line(o_row + Kp + k0);
          npu_hw::cbo_zero_line(o_row + 2 * Kp + k0);
          npu_hw::cbo_zero_line(o_row + 3 * Kp + k0);
        }
        for (int k = k0; k < kend; k += 4) {
          uint32_t c0, c1, c2, c3;
          if (k < K4) {
            const int8_t* s = s_base + (size_t)(k - k0) * D + d0;
            Transpose4x4(*(const uint32_t*)s, *(const uint32_t*)(s + D),
                         *(const uint32_t*)(s + 2 * D), *(const uint32_t*)(s + 3 * D),
                         &c0, &c1, &c2, &c3);
          } else {
            const int rows = K - k;
            const int8_t* s = s_base + (size_t)(k - k0) * D + d0;
            uint32_t w[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4 && r < rows; ++r) w[r] = *(const uint32_t*)(s + r * D);
            Transpose4x4(w[0], w[1], w[2], w[3], &c0, &c1, &c2, &c3);
          }
          int8_t* o = o_row + k;
          *(uint32_t*)o = c0;
          *(uint32_t*)(o + Kp) = c1;
          *(uint32_t*)(o + 2 * Kp) = c2;
          *(uint32_t*)(o + 3 * Kp) = c3;
        }
      }
    }
  }
}

TfLiteStatus BatchMatMulEval(TfLiteContext* context, TfLiteNode* node) {
  EvalOpContext op_context(context, node);
  OpData* op_data = op_context.op_data;
  const TfLiteEvalTensor* lhs = op_context.lhs;
  const TfLiteEvalTensor* rhs = op_context.rhs;
  TfLiteEvalTensor* output = op_context.output;
  RuntimeShape orig_lhs_shape = tflite::micro::GetTensorShape(lhs);
  RuntimeShape orig_rhs_shape = tflite::micro::GetTensorShape(rhs);

  bool adj_y = op_context.params->adj_y;
  bool adj_x = op_context.params->adj_x;

  // Compress BatchMatMul when third from last RHS dimension is one.
  int32_t rhs_dims_count = orig_rhs_shape.DimensionsCount();
  int32_t lhs_dims_count = orig_lhs_shape.DimensionsCount();
  // Compress ops where rhs shape is [..., 1, X, Y] and lhs shape is
  // [..., Q, R, S] which is equivalent to rhs: [..., X, Y] and
  // lhs: [..., Q * R, S].
  if (rhs_dims_count > 2 && lhs_dims_count > 2) {
    int rhs_one = orig_rhs_shape.DimsData()[rhs_dims_count - 3];
    if (rhs_one == 1) {
      int32_t* lhs_dims = orig_lhs_shape.DimsData();
      int32_t* rhs_dims = orig_rhs_shape.DimsData();
      RuntimeShape tmp_l(lhs_dims_count - 1, lhs_dims);
      tmp_l.SetDim(lhs_dims_count - 3,
                   lhs_dims[lhs_dims_count - 3] * lhs_dims[lhs_dims_count - 2]);
      tmp_l.SetDim(lhs_dims_count - 2, lhs_dims[lhs_dims_count - 1]);
      orig_lhs_shape.ReplaceWith(tmp_l.DimensionsCount(), tmp_l.DimsData());
      RuntimeShape tmp_r(rhs_dims_count - 1, orig_rhs_shape.DimsData());
      tmp_r.SetDim(rhs_dims_count - 3, rhs_dims[rhs_dims_count - 2]);
      tmp_r.SetDim(rhs_dims_count - 2, rhs_dims[rhs_dims_count - 1]);
      orig_rhs_shape.ReplaceWith(tmp_r.DimensionsCount(), tmp_r.DimsData());
      rhs_dims_count = orig_rhs_shape.DimensionsCount();
      lhs_dims_count = orig_lhs_shape.DimensionsCount();
    }
  }

  // AAML: one LHS row and an RHS that would need transposing: GEMV directly.
  // The RHS may still be a lazy TRANSPOSE (fastops::LazyTr): read its source.
  fastops::LazyTr& lt = fastops::LazyT();
  const bool lazy_rhs = lt.pending && lt.dst == tflite::micro::GetTensorData<int8_t>(rhs) &&
                        rhs_dims_count == 4 && orig_rhs_shape.Dims(1) == lt.d2 &&
                        orig_rhs_shape.Dims(2) == lt.d1 && orig_rhs_shape.Dims(3) == lt.d3;
  if (lt.pending && !lazy_rhs) fastops::LazyFlush();
  if (lhs->type == kTfLiteInt8 && !adj_x && !adj_y &&
      orig_lhs_shape.Dims(lhs_dims_count - 2) == 1) {
    int8_t* out_data = tflite::micro::GetTensorData<int8_t>(output);
    if (GemvRowInt8(*op_data, orig_lhs_shape, tflite::micro::GetTensorData<int8_t>(lhs),
                    orig_rhs_shape,
                    lazy_rhs ? lt.src : tflite::micro::GetTensorData<int8_t>(rhs),
                    tflite::micro::GetTensorShape(output), out_data,
                    lazy_rhs ? lt.d2 * lt.d3 : 0, lazy_rhs ? lt.d3 : 0)) {
      if (lazy_rhs) lt.pending = false;
#if FASTOPS_VERIFY
      // host check: recompute through the normal path and compare
      static int8_t keep[65536];
      const int n = tflite::micro::GetTensorShape(output).FlatSize();
      memcpy(keep, out_data, n);
      TransposeRowsColumns(*rhs, op_data->rhs_transposed_tensor);
      EvalInt8(context, *op_data, SwapRowColumnDims(orig_lhs_shape), *lhs,
               SwapRowColumnDims(orig_rhs_shape), *op_data->rhs_transposed_tensor,
               tflite::micro::GetTensorShape(output), output);
      if (memcmp(keep, out_data, n) != 0) {
        fprintf(stderr, "BATCH_MATMUL GEMV mismatch\n");
        abort();
      }
#endif
      return kTfLiteOk;
    }
  }

  fastops::LazyFlush();   // anything still deferred must be real before it is read below

  TfLiteEvalTensor* rhs_tensor = adj_y ? const_cast<TfLiteEvalTensor*>(rhs)
                                       : op_data->rhs_transposed_tensor;
  TfLiteEvalTensor* lhs_tensor = adj_x ? op_data->lhs_transposed_tensor
                                       : const_cast<TfLiteEvalTensor*>(lhs);
  TF_LITE_ENSURE(context, rhs_tensor != nullptr);
  TF_LITE_ENSURE(context, lhs_tensor != nullptr);
  // AAML: P.V with P already in padded rows (bert_plan.h NPU_PV_PAD): the
  // transposed V goes straight into padded rows too, for the NPU.
  PvPad& pv = pv_pad();
  pv.active = false;
  if (lhs->type == kTfLiteInt8 && !adj_x && !adj_y && !op_data->rhs_is_constant_tensor &&
      rhs_dims_count == 4 && lhs_dims_count == 4 &&
      orig_lhs_shape.Dims(0) == 1 && orig_rhs_shape.Dims(0) == 1 &&
      orig_lhs_shape.Dims(1) == orig_rhs_shape.Dims(1) &&
      orig_lhs_shape.Dims(3) == orig_rhs_shape.Dims(2)) {
    const int H = orig_rhs_shape.Dims(1), K = orig_rhs_shape.Dims(2), D = orig_rhs_shape.Dims(3);
    const int Kp = (K + 7) & ~7;
    const int8_t* px = bertplan::PvPaddedP(tflite::micro::GetTensorData<int8_t>(lhs),
                                           H * orig_lhs_shape.Dims(2), K);
    int8_t* pw = px ? bertplan::PvPaddedW(H * D, K) : nullptr;
    // the padding of px is int8 softmax's zero point; it has to be P's too
    if (px && op_data->quantization->lhs_zero_point != -128) abort();
    if (pw) {
      const int8_t* v = tflite::micro::GetTensorData<int8_t>(rhs);
      if (npu_transpose_s8(v, H, K, D, pw, Kp)) {
      } else if ((D & 3) == 0 && ((uintptr_t)v & 3) == 0) {
        if (D == 64 && Kp == 128)
          PadTransposeV<64, 128>(v, pw, H, K, D, Kp);
        else
          PadTransposeV<0, 0>(v, pw, H, K, D, Kp);
      } else {
        for (int h = 0; h < H; ++h)
          for (int d = 0; d < D; ++d) {
            const int8_t* src = v + (size_t)h * K * D + d;
            int8_t* dst = pw + ((size_t)h * D + d) * Kp;
            int k = 0;
            for (; k < K; ++k) dst[k] = src[(size_t)k * D];
            for (; k < Kp; ++k) dst[k] = 0;
          }
      }
      pv.x = px;
      pv.w = pw;
      pv.active = true;
    } else if (px) {
      abort();   // the real P was not written
    }
  }
  if (!adj_y) {
    // TODO(b/154760341): Constant tensors should already be transposed, but
    // we transpose once if necessary for now.
    if (!(op_data->rhs_is_constant_tensor && op_data->rhs_is_transposed)) {
#if !FASTOPS_VERIFY
      if (!pv.active)   // (host check builds: the reference path needs it)
#endif
      TransposeRowsColumns(*rhs, rhs_tensor);
      op_data->rhs_is_transposed = true;
    }
  }
  if (adj_x) {
    TransposeRowsColumns(*lhs, lhs_tensor);
  }
  RuntimeShape rhs_shape =
      adj_y ? orig_rhs_shape : SwapRowColumnDims(orig_rhs_shape);
  RuntimeShape lhs_shape =
      adj_x ? orig_lhs_shape : SwapRowColumnDims(orig_lhs_shape);

  switch (lhs->type) {
    case kTfLiteFloat32:
      // Note we pass RHS args first, LHS args second. See note above.
      reference_ops::BatchMatMul(
          rhs_shape, tflite::micro::GetTensorData<float>(rhs_tensor), lhs_shape,
          tflite::micro::GetTensorData<float>(lhs_tensor),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8: {
      const TfLiteStatus st =
          EvalInt8(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                   *rhs_tensor, tflite::micro::GetTensorShape(output), output);
      pv.active = false;
      return st;
    }
    case kTfLiteInt16:
      return EvalInt16(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                       *rhs_tensor, tflite::micro::GetTensorShape(output),
                       output);
    default:
      MicroPrintf("BATCH_MATMUL doesn't support input type %s",
                  TfLiteTypeGetName(lhs->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_BATCH_MATMUL() {
  return tflite::micro::RegisterOp(BatchMatMulInit, BatchMatMulPrepare,
                                   BatchMatMulEval);
}

}  // namespace tflite
