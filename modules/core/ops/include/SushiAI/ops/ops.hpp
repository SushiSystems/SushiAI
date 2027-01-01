/**************************************************************************/
/* ops.hpp                                                                */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file ops.hpp
 * @brief Defines compile-time operation identities and metadata for SushiAI.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/operation_id.hpp>

namespace SushiAI
{
    /** @brief The runtime's operation-identity type, aliased for brevity. */
    using OpID = SushiRuntime::OperationID;

    namespace Ops
    {
        using namespace SushiRuntime::Literals;

        /**
         * @struct OpName
         * @brief One operation's identity: the string and its hash, kept together.
         *
         * Pairing them is what lets the uniqueness check report *which* two
         * names collided, and lets a diagnostic print a name for an id.
         */
        struct OpName
        {
            /** @brief The dotted, prefixed name; also what the profiler shows. */
            std::string_view name;

            /** @brief The hash of @c name, as SushiRuntime identifies it. */
            OpID id;

            /**
             * @brief Whether a backward rule must exist for this operation.
             *
             * Proved by @c autograd/rules/all.hpp, which is where the rule
             * table is visible; this file only declares the claim.
             */
            bool differentiable = false;

            /**
             * @brief Whether the result needs no gradient, whatever the operands need.
             *
             * Declared through @ref gradient_barrier_op, which states the rule.
             */
            bool blocks_gradient = false;

            /**
             * @brief Whether a step recorder records this operation beside the graph.
             *
             * Declared through @ref step_op. No node carries such an operation, so it has no
             * lowering row and no backward rule.
             */
            bool beside_graph = false;
        };

        /**
         * @brief Builds an OpName, hashing the name at compile time.
         *
         * @c constexpr rather than @c consteval because @c consteval is C++20 and
         * this library is C++17. Nothing is lost: every caller below initialises an
         * @c inline @c constexpr variable, which forces constant evaluation anyway,
         * so no name is hashed at run time.
         */
        constexpr OpName op(std::string_view n) noexcept
        {
            return OpName{n, OpID(OpID::hash(n.data(), n.size())), false, false};
        }

        /**
         * @brief Builds an OpName that declares itself differentiable.
         *
         * The claim is checked, not trusted: @c autograd/rules/all.hpp's
         * static_assert walks @ref K_ALL and fails the build if any entry built
         * this way has no matching backward rule.
         */
        constexpr OpName differentiable_op(std::string_view n) noexcept
        {
            return OpName{n, OpID(OpID::hash(n.data(), n.size())), true, false};
        }

        /**
         * @brief Builds an OpName whose result lets no gradient reach its operands.
         *
         * This is the one way an operation passes no gradient. @c Graph::finalise leaves the
         * result without @c requires_grad, so no rule contributes to it, and the reverse walk
         * steps over the node. A barrier has no backward rule; the static_assert in
         * @c autograd/rules/all.hpp fails the build if one gains a row.
         */
        constexpr OpName gradient_barrier_op(std::string_view n) noexcept
        {
            return OpName{n, OpID(OpID::hash(n.data(), n.size())), false, true};
        }

        /**
         * @brief Builds an OpName of an operation a step recorder records beside the graph.
         *
         * An optimizer update, a clip, an average: the work a @c Graph::StepRecorder adds
         * behind the nodes. @c graph/lowering/all.hpp accounts for such an identity without a
         * row, so a new one is declared here and nowhere else.
         */
        constexpr OpName step_op(std::string_view n) noexcept
        {
            return OpName{n, OpID(OpID::hash(n.data(), n.size())), false, false, true};
        }

        /** @brief A graph leaf: a parameter or an input, produced by nothing. */
        inline constexpr OpName K_LEAF = op("sushiai.leaf");
        /** @brief Accumulates a gradient contribution into an existing buffer. */
        inline constexpr OpName K_ACCUMULATE = differentiable_op("sushiai.accumulate");

        /**
         * @brief Copies a value into another element type, out of place.
         */
        inline constexpr OpName K_CAST = differentiable_op("sushiai.cast");

        /**
         * @brief Matrix product of two rank-2 matrices, or of two rank-3 batches of matrices.
         *
         * Transposition is expressed by the attribute flags, not by views.
         */
        inline constexpr OpName K_MATMUL = differentiable_op("sushiai.matmul");
        /** @brief Adds a row vector to every row of a matrix. */
        inline constexpr OpName K_BIAS_ADD = differentiable_op("sushiai.bias_add");

        /** @brief Elementwise sum of two equally shaped tensors. */
        inline constexpr OpName K_ADD = differentiable_op("sushiai.add");
        /** @brief Elementwise difference of two equally shaped tensors. */
        inline constexpr OpName K_SUB = differentiable_op("sushiai.sub");
        /** @brief Elementwise product of two equally shaped tensors. */
        inline constexpr OpName K_MUL = differentiable_op("sushiai.mul");
        /** @brief Multiplies every element by a host-side constant. */
        inline constexpr OpName K_SCALE = differentiable_op("sushiai.scale");

        /**
         * @brief Multiplies every element by a device-resident scalar.
         */
        inline constexpr OpName K_DYNAMIC_SCALE = differentiable_op("sushiai.dynamic_scale");

        /** @brief Elementwise natural exponential, out of place. */
        inline constexpr OpName K_EXP = differentiable_op("sushiai.exp");
        /** @brief An all-zero tensor, read by nothing upstream. */
        inline constexpr OpName K_ZERO = gradient_barrier_op("sushiai.zero");
        /** @brief Fills a tensor with the value in attribute slot 0; reads no operand. */
        inline constexpr OpName K_CONSTANT = gradient_barrier_op("sushiai.constant");

        /** @brief Divides two equally shaped tensors elementwise: a / b. */
        inline constexpr OpName K_DIV = differentiable_op("sushiai.div");
        /** @brief Takes the elementwise smaller of two equally shaped tensors. */
        inline constexpr OpName K_MINIMUM = differentiable_op("sushiai.minimum");
        /** @brief Takes the elementwise larger of two equally shaped tensors. */
        inline constexpr OpName K_MAXIMUM = differentiable_op("sushiai.maximum");
        /** @brief Takes the elementwise absolute value, out of place. */
        inline constexpr OpName K_ABS = differentiable_op("sushiai.abs");
        /** @brief Takes the elementwise arctangent, out of place. */
        inline constexpr OpName K_ATAN = differentiable_op("sushiai.atan");
        /** @brief Takes the elementwise square root, out of place. */
        inline constexpr OpName K_SQRT = differentiable_op("sushiai.sqrt");
        /** @brief Takes the elementwise natural logarithm, out of place. */
        inline constexpr OpName K_LOG = differentiable_op("sushiai.log");
        /** @brief Raises every element to the exponent in attribute slot 0, out of place. */
        inline constexpr OpName K_POW = differentiable_op("sushiai.pow");

        /** @brief Compares elementwise: 1 where a <= b and 0 elsewhere, in the operands' dtype. */
        inline constexpr OpName K_LESS_EQUAL = gradient_barrier_op("sushiai.less_equal");
        /** @brief Selects elementwise: a where the condition is non-zero, b elsewhere. */
        inline constexpr OpName K_SELECT = differentiable_op("sushiai.select");

        /** @brief Rectified linear unit. */
        inline constexpr OpName K_RELU = differentiable_op("sushiai.relu");
        /** @brief Gaussian error linear unit, tanh approximation. */
        inline constexpr OpName K_GELU = differentiable_op("sushiai.gelu");
        /** @brief Logistic sigmoid. */
        inline constexpr OpName K_SIGMOID = differentiable_op("sushiai.sigmoid");
        /** @brief Hyperbolic tangent. */
        inline constexpr OpName K_TANH = differentiable_op("sushiai.tanh");
        /** @brief Computes the sigmoid linear unit, x * sigmoid(x). */
        inline constexpr OpName K_SILU = differentiable_op("sushiai.silu");
        /** @brief Computes Mish, x * tanh(log(1 + exp(x))). */
        inline constexpr OpName K_MISH = differentiable_op("sushiai.mish");
        /** @brief Computes softplus, log(1 + exp(x)). */
        inline constexpr OpName K_SOFTPLUS = differentiable_op("sushiai.softplus");

        // Each activation gradient takes [dy, primal] and yields [dx].
        /** @brief Gradient of RELU; second operand is the forward output. */
        inline constexpr OpName K_RELU_BACKWARD = op("sushiai.relu_backward");
        /** @brief Gradient of GELU; second operand is the forward input. */
        inline constexpr OpName K_GELU_BACKWARD = op("sushiai.gelu_backward");
        /** @brief Gradient of SIGMOID; second operand is the forward output. */
        inline constexpr OpName K_SIGMOID_BACKWARD = op("sushiai.sigmoid_backward");
        /** @brief Gradient of TANH; second operand is the forward output. */
        inline constexpr OpName K_TANH_BACKWARD = op("sushiai.tanh_backward");
        /** @brief Computes the gradient of SILU; second operand is the forward input. */
        inline constexpr OpName K_SILU_BACKWARD = op("sushiai.silu_backward");
        /** @brief Computes the gradient of MISH; second operand is the forward input. */
        inline constexpr OpName K_MISH_BACKWARD = op("sushiai.mish_backward");
        /** @brief Computes the gradient of SOFTPLUS; second operand is the forward input. */
        inline constexpr OpName K_SOFTPLUS_BACKWARD = op("sushiai.softplus_backward");

        /** @brief Reinterprets extents without moving data. */
        inline constexpr OpName K_RESHAPE = differentiable_op("sushiai.reshape");
        /** @brief Permutes the non-batch axes of a value, in attribute slots 0 to 4, and copies it. */
        inline constexpr OpName K_TRANSPOSE = differentiable_op("sushiai.transpose");
        /** @brief The only node permitted to change a value's TensorLayout (CV-4). */
        inline constexpr OpName K_LAYOUT_CONVERT = differentiable_op("sushiai.layout_convert");
        /** @brief Passes a value through unchanged and lets no gradient reach its operand. */
        inline constexpr OpName K_STOP_GRADIENT = gradient_barrier_op("sushiai.stop_gradient");

        // A convolution is IM2COL followed by MATMUL.
        /** @brief Gathers each window into a row of a column matrix. */
        inline constexpr OpName K_IM2COL = differentiable_op("sushiai.im2col");
        /** @brief The adjoint of IM2COL; a gather, never an atomic scatter (CV-6). */
        inline constexpr OpName K_COL2IM = differentiable_op("sushiai.col2im");

        /** @brief Windowed depthwise convolution: each channel is filtered by its own taps. */
        inline constexpr OpName K_DEPTHWISE_CONV2D = differentiable_op("sushiai.depthwise_conv2d");
        /** @brief Gradient of DEPTHWISE_CONV2D with respect to its input. */
        inline constexpr OpName K_DEPTHWISE_CONV2D_BACKWARD_INPUT =
            op("sushiai.depthwise_conv2d_backward_input");
        /** @brief Gradient of DEPTHWISE_CONV2D with respect to its taps. */
        inline constexpr OpName K_DEPTHWISE_CONV2D_BACKWARD_WEIGHT =
            op("sushiai.depthwise_conv2d_backward_weight");

        /** @brief Windowed maximum; also writes the argmax indices. */
        inline constexpr OpName K_MAXPOOL2D = differentiable_op("sushiai.maxpool2d");
        /** @brief Routes each gradient back through the recorded argmax. */
        inline constexpr OpName K_MAXPOOL2D_BACKWARD = op("sushiai.maxpool2d_backward");
        /** @brief Windowed mean, dividing by the window area (count_include_pad). */
        inline constexpr OpName K_AVGPOOL2D = differentiable_op("sushiai.avgpool2d");
        /** @brief Spreads each gradient evenly over the window it came from. */
        inline constexpr OpName K_AVGPOOL2D_BACKWARD = op("sushiai.avgpool2d_backward");

        /** @brief Global average over H and W: [N,H,W,C] -> [N,C]. */
        inline constexpr OpName K_SPATIAL_MEAN = differentiable_op("sushiai.spatial_mean");
        /** @brief Broadcasts an [N,C] gradient over [N,H,W,C], scaled by 1/(H*W). */
        inline constexpr OpName K_SPATIAL_MEAN_BACKWARD = op("sushiai.spatial_mean_backward");
        /** @brief Nearest-neighbour upsample by an integer scale. */
        inline constexpr OpName K_UPSAMPLE2D = differentiable_op("sushiai.upsample2d");
        /** @brief Sums each source pixel's replicas back together. */
        inline constexpr OpName K_UPSAMPLE2D_BACKWARD = op("sushiai.upsample2d_backward");
        /** @brief Bilinear upsample by an integer scale, with half-pixel centres. */
        inline constexpr OpName K_UPSAMPLE2D_BILINEAR =
            differentiable_op("sushiai.upsample2d_bilinear");
        /** @brief Sums each output gradient onto the input pixels it was interpolated from. */
        inline constexpr OpName K_UPSAMPLE2D_BILINEAR_BACKWARD =
            op("sushiai.upsample2d_bilinear_backward");

        /** @brief Joins several values along the channel axis. */
        inline constexpr OpName K_CONCAT_CHANNELS = differentiable_op("sushiai.concat_channels");
        /** @brief Extracts a channel range. */
        inline constexpr OpName K_SLICE_CHANNELS = differentiable_op("sushiai.slice_channels");

        /** @brief Batch normalisation's forward pass over an NHWC value. */
        inline constexpr OpName K_BATCHNORM2D = differentiable_op("sushiai.batchnorm2d");
        /** @brief Batch normalisation's gradient, for input, gamma and beta. */
        inline constexpr OpName K_BATCHNORM2D_BACKWARD = op("sushiai.batchnorm2d_backward");
        /** @brief Per-channel scale and shift: y = gamma * x + beta. */
        inline constexpr OpName K_CHANNEL_AFFINE = differentiable_op("sushiai.channel_affine");
        /**
         * @brief Updates running statistics for batch normalisation.
         */
        inline constexpr OpName K_BATCHNORM_UPDATE_STATS = op("sushiai.batchnorm_update_stats");
        /** @brief Folds gamma, beta and fixed statistics into a per-channel scale and shift. */
        inline constexpr OpName K_BATCHNORM_FOLD = op("sushiai.batchnorm_fold");

        /** @brief Leaky ReLU; its slope is attribute slot 0. */
        inline constexpr OpName K_LEAKY_RELU = differentiable_op("sushiai.leaky_relu");
        /** @brief Gradient of LEAKY_RELU; second operand is the forward output. */
        inline constexpr OpName K_LEAKY_RELU_BACKWARD = op("sushiai.leaky_relu_backward");

        /** @brief Row-wise log-softmax, computed max-shifted for stability. */
        inline constexpr OpName K_LOG_SOFTMAX = differentiable_op("sushiai.log_softmax");
        /** @brief Gradient of LOG_SOFTMAX; second operand is the forward output. */
        inline constexpr OpName K_LOG_SOFTMAX_BACKWARD = op("sushiai.log_softmax_backward");
        /** @brief Mean negative log-likelihood against integer-valued targets. */
        inline constexpr OpName K_NLL_LOSS = differentiable_op("sushiai.nll_loss");

        /** @brief Sum of `(softplus(x) - x * t) * w` over logits x, targets t and weights w. */
        inline constexpr OpName K_LOGISTIC_LOSS = differentiable_op("sushiai.logistic_loss");
        /** @brief Gradient of LOGISTIC_LOSS by its logits. */
        inline constexpr OpName K_LOGISTIC_LOSS_BACKWARD = op("sushiai.logistic_loss_backward");
        /** @brief CIoU and distribution sums over the assigned anchors of a detection level. */
        inline constexpr OpName K_FREE_BOX_LOSS = differentiable_op("sushiai.free_box_loss");
        /** @brief Gradient of FREE_BOX_LOSS by its boxes, from the gradients of both sums. */
        inline constexpr OpName K_FREE_BOX_LOSS_BACKWARD = op("sushiai.free_box_loss_backward");

        /** @brief Turns a level of an anchor-free head into boxes in pixels; slot 0 is its stride. */
        inline constexpr OpName K_FREE_BOX_DECODE =
            gradient_barrier_op("sushiai.free_box_decode");
        /** @brief Turns one anchor slot of a head into boxes in pixels, scores and the best score. */
        inline constexpr OpName K_ANCHOR_DECODE = gradient_barrier_op("sushiai.anchor_decode");
        /** @brief Gives the flat positions of the largest values of each row, in ascending order. */
        inline constexpr OpName K_TOP_ROWS = gradient_barrier_op("sushiai.top_rows");

        /** @brief Sums a matrix along its rows, yielding one value per column. */
        inline constexpr OpName K_SUM_ROWS = differentiable_op("sushiai.sum_rows");

        /** @brief Copies the rows of a [V, D] table that an integer index names. */
        inline constexpr OpName K_GATHER_ROWS = differentiable_op("sushiai.gather_rows");
        /** @brief Sums [..., D] rows into the rows of a zero [V, D] that an integer index names. */
        inline constexpr OpName K_SCATTER_ADD_ROWS =
            differentiable_op("sushiai.scatter_add_rows");

        /** @brief Picks values[r, index[r]] from a [R, C] value: [R, C] -> [R]. */
        inline constexpr OpName K_TAKE_ALONG = differentiable_op("sushiai.take_along");
        /** @brief Writes picked[r] at column index[r] of a zeroed [R, C] result: [R] -> [R, C]. */
        inline constexpr OpName K_PUT_ALONG = differentiable_op("sushiai.put_along");
        /** @brief Gives the column of each row's largest element; a tie gives the lowest. */
        inline constexpr OpName K_ARGMAX_ROWS = gradient_barrier_op("sushiai.argmax_rows");

        /** @brief Adds a vector that is a prefix or suffix of the tensor's shape. */
        inline constexpr OpName K_BROADCAST_ADD = differentiable_op("sushiai.broadcast_add");
        /** @brief Subtracts a vector that is a prefix or a suffix of the tensor's shape. */
        inline constexpr OpName K_BROADCAST_SUB = differentiable_op("sushiai.broadcast_sub");
        /** @brief Multiplies by a vector that is a prefix or a suffix of the tensor's shape. */
        inline constexpr OpName K_BROADCAST_MUL = differentiable_op("sushiai.broadcast_mul");
        /** @brief Divides by a vector that is a prefix or a suffix of the tensor's shape. */
        inline constexpr OpName K_BROADCAST_DIV = differentiable_op("sushiai.broadcast_div");
        /** @brief Sums a tensor down to a prefix or a suffix of its shape. */
        inline constexpr OpName K_SUM_ALONG = differentiable_op("sushiai.sum_along");

        /** @brief Rounds a tensor onto a scaled integer grid; straight-through gradient. */
        inline constexpr OpName K_FAKE_QUANTIZE = differentiable_op("sushiai.fake_quantize");
        /** @brief Writes one where the grid does not clamp an entry and zero where it does. */
        inline constexpr OpName K_FAKE_QUANTIZE_MASK =
            gradient_barrier_op("sushiai.fake_quantize_mask");
        /** @brief Writes each entry's part of the learned step size's gradient. */
        inline constexpr OpName K_FAKE_QUANTIZE_STEP =
            gradient_barrier_op("sushiai.fake_quantize_step");

        /** @brief Replaces the entries above the diagonal of [..., T, T] by attribute slot 0. */
        inline constexpr OpName K_CAUSAL_MASK = differentiable_op("sushiai.causal_mask");

        /** @brief Normalises each [D] row of [..., D] by its own mean and variance. */
        inline constexpr OpName K_LAYER_NORM = differentiable_op("sushiai.layer_norm");
        /** @brief Layer normalisation's gradient, for input, gamma and beta. */
        inline constexpr OpName K_LAYER_NORM_BACKWARD = op("sushiai.layer_norm_backward");
        /** @brief Task of LAYER_NORM that writes the squared deviations plus epsilon. */
        inline constexpr OpName K_LAYER_NORM_DEVIATION = op("sushiai.layer_norm.deviation");
        /** @brief Task of LAYER_NORM that applies the row statistics, the gain and the offset. */
        inline constexpr OpName K_LAYER_NORM_APPLY = op("sushiai.layer_norm.apply");

        /** @brief Multiplies by a mask of 0 or 1/(1 - rate) that is drawn anew at each replay. */
        inline constexpr OpName K_DROPOUT = differentiable_op("sushiai.dropout");

        // Optimizer updates are tracked in tasks for collision avoidance and profiling.
        /** @brief One parameter's whole AdamW update, fused into one kernel. */
        inline constexpr OpName K_ADAMW_UPDATE = step_op("sushiai.optim.adamw");
        /** @brief One parameter's whole SGD update, fused into one kernel. */
        inline constexpr OpName K_SGD_UPDATE = step_op("sushiai.optim.sgd");
        /** @brief Folds the gradient norms of a step into the one factor its updates read. */
        inline constexpr OpName K_CLIP_SCALE = step_op("sushiai.optim.clip_scale");
        /** @brief Totals the non-finite gradient counts of a step into the one its updates read. */
        inline constexpr OpName K_OVERFLOW_TOTAL = step_op("sushiai.optim.overflow_total");
        /** @brief Writes the mean of the replays summed since the last release, zeroing the sum. */
        inline constexpr OpName K_STEP_RELEASE = step_op("sushiai.optim.step_release");
        /** @brief Moves the running average of a weight towards the weight after an update. */
        inline constexpr OpName K_EMA_UPDATE = step_op("sushiai.optim.ema");
        /** @brief Moves the momentum of a Muon direction and writes the direction it gives. */
        inline constexpr OpName K_MUON_MOMENTUM = step_op("sushiai.optim.muon_momentum");
        /** @brief Divides a Muon direction by its Frobenius norm. */
        inline constexpr OpName K_MUON_NORMALISE = step_op("sushiai.optim.muon_normalise");
        /** @brief Decays a parameter and adds an orthogonalised Muon direction to it. */
        inline constexpr OpName K_MUON_APPLY = step_op("sushiai.optim.muon_apply");
        /** @brief Updates the moments of one LAMB slot and writes its direction. */
        inline constexpr OpName K_LAMB_DIRECTION = step_op("sushiai.optim.lamb_direction");
        /** @brief Writes the trust ratio of one LAMB slot. */
        inline constexpr OpName K_LAMB_RATIO = step_op("sushiai.optim.lamb_ratio");
        /** @brief Steps one LAMB slot along its direction. */
        inline constexpr OpName K_LAMB_APPLY = step_op("sushiai.optim.lamb_apply");
        /** @brief Writes |theta| g of one parameter for adaptive SAM. */
        inline constexpr OpName K_SHARPNESS_WEIGHT = step_op("sushiai.optim.sharpness_weight");
        /** @brief Writes SAM's rho over the norm of the ascent direction. */
        inline constexpr OpName K_SHARPNESS_SCALE = step_op("sushiai.optim.sharpness_scale");
        /** @brief Backs one parameter up and adds SAM's perturbation. */
        inline constexpr OpName K_SHARPNESS_ASCENT = step_op("sushiai.optim.sharpness_ascent");
        /** @brief One parameter's whole Schedule-Free AdamW update, fused into one kernel. */
        inline constexpr OpName K_SCHEDULE_FREE_ADAMW_UPDATE =
            step_op("sushiai.optim.schedule_free_adamw");
        /** @brief One parameter's whole Schedule-Free SGD update, fused into one kernel. */
        inline constexpr OpName K_SCHEDULE_FREE_SGD_UPDATE =
            step_op("sushiai.optim.schedule_free_sgd");
        /** @brief One parameter's whole Lion update, fused into one kernel. */
        inline constexpr OpName K_LION_UPDATE = step_op("sushiai.optim.lion");
        /** @brief One parameter's whole ADOPT update, fused into one kernel. */
        inline constexpr OpName K_ADOPT_UPDATE = step_op("sushiai.optim.adopt");
        /** @brief Marks the elements whose momentum agrees with their gradient. */
        inline constexpr OpName K_AGREEMENT_MASK = step_op("sushiai.optim.agreement_mask");
        /** @brief Divides an agreement mask by its mean. */
        inline constexpr OpName K_AGREEMENT_SCALE = step_op("sushiai.optim.agreement_scale");
        /** @brief Writes zero over every gradient element that is not finite. */
        inline constexpr OpName K_GRADIENT_ZERO = step_op("sushiai.optim.gradient_zero");
        /** @brief Holds every gradient element inside a bound. */
        inline constexpr OpName K_GRADIENT_CLAMP = step_op("sushiai.optim.gradient_clamp");
        /** @brief Scales a gradient down to a root mean square. */
        inline constexpr OpName K_GRADIENT_BLOCK_RMS = step_op("sushiai.optim.gradient_block_rms");

        // Fused operation identities represent compiled kernel compositions.
        /** @brief GEMM with a bias broadcast folded into its store. */
        inline constexpr OpName K_GEMM_BIAS = op("sushiai.fused.gemm_bias");
        /** @brief GEMM with a bias broadcast and a ReLU folded into its store. */
        inline constexpr OpName K_GEMM_BIAS_RELU = op("sushiai.fused.gemm_bias_relu");
        /** @brief GEMM with a bias broadcast and a sigmoid folded into its store. */
        inline constexpr OpName K_GEMM_BIAS_SIGMOID = op("sushiai.fused.gemm_bias_sigmoid");
        /** @brief GEMM with a bias broadcast and a tanh folded into its store. */
        inline constexpr OpName K_GEMM_BIAS_TANH = op("sushiai.fused.gemm_bias_tanh");

        /**
         * @brief Fused GEMM with bias broadcast and GELU, spilling pre-activation.
         */
        inline constexpr OpName K_GEMM_BIAS_GELU = op("sushiai.fused.gemm_bias_gelu");

        /**
         * @brief One pass computing @c out = (exp(a) - b) * alpha.
         *
         * The cross-entropy gradient's whole elementwise tail: five recorded
         * operations - a copy, an exp, a subtraction, a copy and a scal - become
         * one, with both temporaries living in registers.
         */
        inline constexpr OpName K_EXP_SUB_SCALE = op("sushiai.fused.exp_sub_scale");

        /** @brief A convolution that reads its windows from the image, with an optional bias. */
        inline constexpr OpName K_CONVOLUTION = op("sushiai.fused.convolution");
        /** @brief A CONVOLUTION with a SiLU folded into its store. */
        inline constexpr OpName K_CONVOLUTION_SILU = op("sushiai.fused.convolution_silu");
        /** @brief A CONVOLUTION with a Mish folded into its store. */
        inline constexpr OpName K_CONVOLUTION_MISH = op("sushiai.fused.convolution_mish");
        /** @brief A CONVOLUTION with a leaky ReLU, whose slope is slot 8, folded into its store. */
        inline constexpr OpName K_CONVOLUTION_LEAKY_RELU =
            op("sushiai.fused.convolution_leaky_relu");
        /** @brief Gradient of CONVOLUTION with respect to its input. */
        inline constexpr OpName K_CONVOLUTION_BACKWARD_INPUT =
            op("sushiai.fused.convolution_backward_input");
        /** @brief Gradient of CONVOLUTION with respect to its filters. */
        inline constexpr OpName K_CONVOLUTION_BACKWARD_WEIGHT =
            op("sushiai.fused.convolution_backward_weight");

        /** @brief A BATCHNORM2D with a SiLU folded into its store. */
        inline constexpr OpName K_BATCHNORM2D_SILU = op("sushiai.fused.batchnorm2d_silu");
        /** @brief A BATCHNORM2D with a Mish folded into its store. */
        inline constexpr OpName K_BATCHNORM2D_MISH = op("sushiai.fused.batchnorm2d_mish");
        /** @brief A BATCHNORM2D with a leaky ReLU, whose slope is slot 1, folded into its store. */
        inline constexpr OpName K_BATCHNORM2D_LEAKY_RELU =
            op("sushiai.fused.batchnorm2d_leaky_relu");
        /** @brief Gradient of BATCHNORM2D_SILU, for input, gamma and beta. */
        inline constexpr OpName K_BATCHNORM2D_SILU_BACKWARD =
            op("sushiai.fused.batchnorm2d_silu_backward");
        /** @brief Gradient of BATCHNORM2D_MISH, for input, gamma and beta. */
        inline constexpr OpName K_BATCHNORM2D_MISH_BACKWARD =
            op("sushiai.fused.batchnorm2d_mish_backward");
        /** @brief Gradient of BATCHNORM2D_LEAKY_RELU, for input, gamma and beta. */
        inline constexpr OpName K_BATCHNORM2D_LEAKY_RELU_BACKWARD =
            op("sushiai.fused.batchnorm2d_leaky_relu_backward");

        /**
         * @brief Every identity declared above, in one enumerable table.
         *
         * The uniqueness proof reads this, and so does the diagnostic that
         * turns an OpID back into a printable name.
         */
        inline constexpr std::array K_ALL = {
            K_LEAF, K_ACCUMULATE, K_CAST,
            K_MATMUL, K_BIAS_ADD,
            K_ADD, K_SUB, K_MUL, K_SCALE, K_DYNAMIC_SCALE, K_EXP, K_ZERO, K_CONSTANT,
            K_DIV, K_MINIMUM, K_MAXIMUM, K_ABS, K_ATAN, K_SQRT, K_LOG, K_POW,
            K_LESS_EQUAL, K_SELECT,
            K_RELU, K_GELU, K_SIGMOID, K_TANH, K_LEAKY_RELU, K_SILU, K_MISH, K_SOFTPLUS,
            K_RELU_BACKWARD, K_GELU_BACKWARD, K_SIGMOID_BACKWARD, K_TANH_BACKWARD,
            K_LEAKY_RELU_BACKWARD, K_SILU_BACKWARD, K_MISH_BACKWARD, K_SOFTPLUS_BACKWARD,
            K_LOG_SOFTMAX, K_LOG_SOFTMAX_BACKWARD, K_NLL_LOSS,
            K_LOGISTIC_LOSS, K_LOGISTIC_LOSS_BACKWARD,
            K_FREE_BOX_LOSS, K_FREE_BOX_LOSS_BACKWARD,
            K_FREE_BOX_DECODE, K_ANCHOR_DECODE, K_TOP_ROWS,
            K_SUM_ROWS, K_GATHER_ROWS, K_SCATTER_ADD_ROWS,
            K_TAKE_ALONG, K_PUT_ALONG, K_ARGMAX_ROWS,
            K_BROADCAST_ADD, K_BROADCAST_SUB, K_BROADCAST_MUL, K_BROADCAST_DIV, K_SUM_ALONG,
            K_FAKE_QUANTIZE, K_FAKE_QUANTIZE_MASK, K_FAKE_QUANTIZE_STEP,
            K_CAUSAL_MASK, K_LAYER_NORM, K_LAYER_NORM_BACKWARD, K_LAYER_NORM_DEVIATION,
            K_LAYER_NORM_APPLY, K_DROPOUT,
            K_ADAMW_UPDATE, K_SGD_UPDATE, K_CLIP_SCALE, K_OVERFLOW_TOTAL,
            K_STEP_RELEASE, K_EMA_UPDATE,
            K_MUON_MOMENTUM, K_MUON_NORMALISE, K_MUON_APPLY, K_LAMB_DIRECTION, K_LAMB_RATIO,
            K_LAMB_APPLY, K_SCHEDULE_FREE_ADAMW_UPDATE,
            K_SCHEDULE_FREE_SGD_UPDATE, K_LION_UPDATE, K_ADOPT_UPDATE,
            K_SHARPNESS_WEIGHT, K_SHARPNESS_SCALE, K_SHARPNESS_ASCENT,
            K_AGREEMENT_MASK, K_AGREEMENT_SCALE,
            K_GRADIENT_ZERO, K_GRADIENT_CLAMP, K_GRADIENT_BLOCK_RMS,
            K_GEMM_BIAS, K_GEMM_BIAS_RELU, K_GEMM_BIAS_SIGMOID, K_GEMM_BIAS_TANH, K_GEMM_BIAS_GELU,
            K_EXP_SUB_SCALE,
            K_CONVOLUTION, K_CONVOLUTION_SILU, K_CONVOLUTION_MISH, K_CONVOLUTION_LEAKY_RELU,
            K_CONVOLUTION_BACKWARD_INPUT, K_CONVOLUTION_BACKWARD_WEIGHT,
            K_BATCHNORM2D_SILU, K_BATCHNORM2D_MISH, K_BATCHNORM2D_LEAKY_RELU,
            K_BATCHNORM2D_SILU_BACKWARD, K_BATCHNORM2D_MISH_BACKWARD,
            K_BATCHNORM2D_LEAKY_RELU_BACKWARD,
            K_RESHAPE, K_TRANSPOSE, K_LAYOUT_CONVERT, K_STOP_GRADIENT,
            K_IM2COL, K_COL2IM,
            K_DEPTHWISE_CONV2D, K_DEPTHWISE_CONV2D_BACKWARD_INPUT,
            K_DEPTHWISE_CONV2D_BACKWARD_WEIGHT,
            K_MAXPOOL2D, K_MAXPOOL2D_BACKWARD, K_AVGPOOL2D, K_AVGPOOL2D_BACKWARD,
            K_SPATIAL_MEAN, K_SPATIAL_MEAN_BACKWARD, K_UPSAMPLE2D, K_UPSAMPLE2D_BACKWARD,
            K_UPSAMPLE2D_BILINEAR, K_UPSAMPLE2D_BILINEAR_BACKWARD,
            K_CONCAT_CHANNELS, K_SLICE_CHANNELS,
            K_BATCHNORM2D, K_BATCHNORM2D_BACKWARD, K_CHANNEL_AFFINE, K_BATCHNORM_UPDATE_STATS,
            K_BATCHNORM_FOLD,
        };

        /**
         * @brief Reports whether every identity in @p table hashes distinctly.
         * @param table The identities to check.
         * @return True when no two entries share an OpID.
         */
        constexpr bool all_ids_unique(SushiRuntime::span<const OpName> table) noexcept
        {
            for (std::size_t i = 0; i < table.size(); ++i)
                for (std::size_t j = i + 1; j < table.size(); ++j)
                    if (table[i].id == table[j].id)
                        return false;
            return true;
        }

        static_assert(all_ids_unique(SushiRuntime::span<const OpName>(K_ALL.data(), K_ALL.size())),
                      "Two SushiAI operation names hash to the same 32-bit OpID. "
                      "Rename one of them - a collision would silently merge their "
                      "profiling rows and confuse any downstream dispatch on id.");

        /**
         * @brief The declared name behind an OpID, for diagnostics and reports.
         * @param id The identity to look up.
         * @return The matching name, or "sushiai.unknown" when @p id is not ours.
         */
        constexpr std::string_view name_of(OpID id) noexcept
        {
            for (const OpName& entry : K_ALL)
                if (entry.id == id) return entry.name;
            return "sushiai.unknown";
        }

        /** @brief Counts the identities of @p table that a step recorder records. */
        constexpr std::size_t count_beside_graph(SushiRuntime::span<const OpName> table) noexcept
        {
            std::size_t count = 0;
            for (const OpName& entry : table)
            {
                if (entry.beside_graph)
                    ++count;
            }
            return count;
        }

        /**
         * @brief Reports whether any identity in @p table is both differentiable and a barrier.
         * @param table The identities to check.
         * @return True when some entry carries both flags.
         */
        constexpr bool any_barrier_is_differentiable(SushiRuntime::span<const OpName> table) noexcept
        {
            for (const OpName& entry : table)
            {
                if (entry.differentiable && entry.blocks_gradient)
                    return true;
            }
            return false;
        }

        static_assert(!any_barrier_is_differentiable(
                          SushiRuntime::span<const OpName>(K_ALL.data(), K_ALL.size())),
                      "A SushiAI operation is declared both differentiable and a gradient "
                      "barrier. A barrier's rule would never run; pick one of the two.");

        /**
         * @brief Reports whether @p op cuts the gradient path between its result and its operands.
         * @return True when @p op was declared through @ref gradient_barrier_op.
         */
        constexpr bool is_gradient_barrier(OpID op) noexcept
        {
            for (const OpName& entry : K_ALL)
            {
                if (entry.id == op)
                    return entry.blocks_gradient;
            }
            return false;
        }

        /**
         * @enum GradientSource
         * @brief Which tensor an activation's gradient rule differentiates at.
         */
        enum class GradientSource : std::uint8_t
        {
            /** @brief The forward input; the pre-activation must survive the step. */
            Input,
            /** @brief The forward output; the pre-activation is dead on arrival. */
            Output,
        };

        /**
         * @struct Activation
         * @brief Describes an activation, its gradient operation, and gradient source.
         */
        struct Activation
        {
            /** @brief The forward operation's identity. */
            OpID forward;

            /** @brief The gradient operation's identity. */
            OpID backward;

            /** @brief Which tensor the gradient differentiates at. */
            GradientSource gradient_source;
        };

        /** @brief Every activation this library differentiates, in one table. */
        inline constexpr std::array<Activation, 8> K_ACTIVATIONS = {{
            {K_RELU.id,       K_RELU_BACKWARD.id,       GradientSource::Output},
            {K_GELU.id,       K_GELU_BACKWARD.id,       GradientSource::Input},
            {K_SIGMOID.id,    K_SIGMOID_BACKWARD.id,    GradientSource::Output},
            {K_TANH.id,       K_TANH_BACKWARD.id,       GradientSource::Output},
            {K_LEAKY_RELU.id, K_LEAKY_RELU_BACKWARD.id, GradientSource::Output},
            {K_SILU.id,       K_SILU_BACKWARD.id,       GradientSource::Input},
            {K_MISH.id,       K_MISH_BACKWARD.id,       GradientSource::Input},
            {K_SOFTPLUS.id,   K_SOFTPLUS_BACKWARD.id,   GradientSource::Input},
        }};

        /**
         * @brief The activation entry for a forward operation.
         * @param forward The forward operation's identity.
         * @return A pointer into @ref K_ACTIVATIONS, or null when @p forward is
         *         not an activation.
         */
        constexpr const Activation* activation_of(OpID forward) noexcept
        {
            for (const Activation& entry : K_ACTIVATIONS)
                if (entry.forward == forward) return &entry;
            return nullptr;
        }

        /**
         * @brief Reports whether @p op is the gradient operation of a row in @ref K_ACTIVATIONS.
         */
        constexpr bool is_activation_backward(OpID op) noexcept
        {
            for (const Activation& entry : K_ACTIVATIONS)
            {
                if (entry.backward == op)
                    return true;
            }
            return false;
        }

        /**
         * @brief Reports whether folding @p forward needs no auxiliary spill.
         * @param forward The forward activation identity.
         * @return True when folding @p forward requires no auxiliary spill.
         */
        constexpr bool activation_survives_fusion(OpID forward) noexcept
        {
            const Activation* entry = activation_of(forward);
            return entry != nullptr && entry->gradient_source == GradientSource::Output;
        }

    } // namespace Ops
} // namespace SushiAI
