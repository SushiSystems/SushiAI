/**************************************************************************/
/* precision.cpp                                                          */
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
 * @file precision.cpp
 * @brief Implements precision policies and mixed-precision narrowing decisions.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/precision.hpp>

#include <algorithm>
#include <iterator>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

#include "convolution_channels.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Lists the convolutions that read their windows from the image. */
            constexpr OpID K_FUSED_CONVOLUTIONS[] = {
                Ops::K_CONVOLUTION.id,
                Ops::K_CONVOLUTION_SILU.id,
                Ops::K_CONVOLUTION_MISH.id,
                Ops::K_CONVOLUTION_LEAKY_RELU.id,
                Ops::K_CONVOLUTION_BACKWARD_INPUT.id,
                Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id,
            };

            /** @brief Returns whether @p op is a matrix product, with what it folded in. */
            [[nodiscard]] bool is_matrix_product(OpID op) noexcept
            {
                if (op == Ops::K_MATMUL.id
                    || op == Ops::K_GEMM_BIAS.id
                    || op == Ops::K_GEMM_BIAS_RELU.id
                    || op == Ops::K_GEMM_BIAS_SIGMOID.id
                    || op == Ops::K_GEMM_BIAS_TANH.id)
                    return true;

                return std::find(std::begin(K_FUSED_CONVOLUTIONS),
                                 std::end(K_FUSED_CONVOLUTIONS), op)
                    != std::end(K_FUSED_CONVOLUTIONS);
            }

            /**
             * @brief Reason string literals preserved for diagnostic reports.
             */
            constexpr std::string_view K_REASON_DECLARED =
                "stays in the graph's own precision";
            constexpr std::string_view K_REASON_FLOPS =
                "the matrix product is where the work is, so it is what low precision is for";
            constexpr std::string_view K_REASON_EPILOGUE =
                "a fused GEMM applies this inside the GEMM's kernel, in the GEMM's element "
                "type, so the unfused spelling has to agree or fusion would change the numbers";
            constexpr std::string_view K_REASON_CHANNELS =
                "its channels do not fill the loads of the matrix units, and half is slower "
                "than the graph's own precision off them";
            constexpr std::string_view K_REASON_ALREADY_NARROW =
                "already at or below the policy's low type";
        }

        bool narrows_under_mixed_precision(OpID op) noexcept
        {
            if (is_matrix_product(op))
                return true;

            // Fused bias addition and surviving activations match GEMM precision.
            if (op == Ops::K_BIAS_ADD.id) return true;
            if (Ops::activation_survives_fusion(op)) return true;

            // Activation backward operations follow the precision of their forward pass.
            for (const Ops::Activation& activation : Ops::K_ACTIVATIONS)
                if (activation.backward == op)
                    return Ops::activation_survives_fusion(activation.forward);

            return false;
        }

        PrecisionChoice UniformPrecisionPolicy::choose(const PrecisionQuery& query) const
        {
            return PrecisionChoice{query.declared, K_REASON_DECLARED};
        }

        Result<MixedPrecisionPolicy> MixedPrecisionPolicy::make(DType low) noexcept
        {
            SA_FAIL_IF(!is_real_float(low), StatusCode::InvalidDescription,
                       "A mixed-precision policy narrows to a real floating type; {} is not "
                       "one. SushiBLAS's converting copy is bounded to HALF, FLOAT32 and "
                       "FLOAT64, and an integer conversion is a rounding policy nothing here "
                       "is entitled to choose.",
                       dtype_name(low));

            return MixedPrecisionPolicy(low);
        }

        PrecisionChoice MixedPrecisionPolicy::choose(const PrecisionQuery& query) const
        {
            if (!narrows_under_mixed_precision(query.op))
                return PrecisionChoice{query.declared, K_REASON_DECLARED};

            // Narrowing applies strictly downward to real floats preserving idempotence.
            if (!is_real_float(query.declared) || dtype_size(query.declared) <= dtype_size(low_))
                return PrecisionChoice{query.declared, K_REASON_ALREADY_NARROW};

            if (Detail::loses_matrix_units(query, low_))
                return PrecisionChoice{query.declared, K_REASON_CHANNELS};

            return PrecisionChoice{low_, is_matrix_product(query.op) ? K_REASON_FLOPS
                                                                     : K_REASON_EPILOGUE};
        }

    } // namespace Graph
} // namespace SushiAI
