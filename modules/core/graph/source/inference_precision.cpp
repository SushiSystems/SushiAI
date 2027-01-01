/**************************************************************************/
/* inference_precision.cpp                                                */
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
 * @file inference_precision.cpp
 * @brief Implements InferencePrecisionPolicy.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/inference_precision.hpp>

#include <algorithm>
#include <iterator>

#include "convolution_channels.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief States why an operation keeps its type. */
            constexpr std::string_view K_REASON_WIDE =
                "needs the range or the digits of the graph's own precision";

            /** @brief States why a convolution whose channels fill no matrix load keeps its type. */
            constexpr std::string_view K_REASON_CHANNELS =
                "half is slower than the graph's own precision off the matrix units";

            /** @brief States why an operation takes the low type. */
            constexpr std::string_view K_REASON_NARROW =
                "a forward pass holds its products, activations and moves in the low type";

            /** @brief Lists the operations that narrow beside the products and activations. */
            constexpr OpID K_NARROW[] = {
                Ops::K_ADD.id,
                Ops::K_SUB.id,
                Ops::K_MUL.id,
                Ops::K_SCALE.id,
                Ops::K_MINIMUM.id,
                Ops::K_MAXIMUM.id,
                Ops::K_RESHAPE.id,
                Ops::K_TRANSPOSE.id,
                Ops::K_LAYOUT_CONVERT.id,
                Ops::K_STOP_GRADIENT.id,
                Ops::K_CONCAT_CHANNELS.id,
                Ops::K_SLICE_CHANNELS.id,
                Ops::K_IM2COL.id,
                Ops::K_DEPTHWISE_CONV2D.id,
                Ops::K_MAXPOOL2D.id,
                Ops::K_AVGPOOL2D.id,
                Ops::K_UPSAMPLE2D.id,
                Ops::K_UPSAMPLE2D_BILINEAR.id,
                Ops::K_CHANNEL_AFFINE.id,
            };
        } // namespace

        bool narrows_for_inference(OpID op) noexcept
        {
            // GELU cubes its operand, which leaves the range of half at 40.3.
            if (op == Ops::K_GELU.id)
                return false;

            return narrows_under_mixed_precision(op) || Ops::activation_of(op) != nullptr
                || std::find(std::begin(K_NARROW), std::end(K_NARROW), op) != std::end(K_NARROW);
        }

        Result<InferencePrecisionPolicy> InferencePrecisionPolicy::make(DType low) noexcept
        {
            SA_FAIL_IF(!is_real_float(low), StatusCode::InvalidDescription,
                       "a forward pass narrows to half, float32 or float64; got {}",
                       dtype_name(low));
            return InferencePrecisionPolicy(low);
        }

        InferencePrecisionPolicy::InferencePrecisionPolicy(DType low) noexcept : low_(low)
        {

        }

        PrecisionChoice InferencePrecisionPolicy::choose(const PrecisionQuery& query) const
        {
            const bool is_wider = is_real_float(query.declared)
                               && dtype_size(query.declared) > dtype_size(low_);
            if (!is_wider || !narrows_for_inference(query.op))
                return PrecisionChoice{query.declared, K_REASON_WIDE};

            if (Detail::loses_matrix_units(query, low_))
                return PrecisionChoice{query.declared, K_REASON_CHANNELS};

            return PrecisionChoice{low_, K_REASON_NARROW};
        }

        std::string_view InferencePrecisionPolicy::name() const noexcept
        {
            return "inference";
        }
    } // namespace Graph
} // namespace SushiAI
