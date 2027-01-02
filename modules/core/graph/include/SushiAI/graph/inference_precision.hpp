/**************************************************************************/
/* inference_precision.hpp                                                */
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
 * @file inference_precision.hpp
 * @brief Declares InferencePrecisionPolicy, the policy of a forward pass without gradients.
 * @author Mustafa Garip
 * @see the fusion and precision document in the version history
 */

#pragma once

#include <string_view>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @brief Tells whether an operation of a forward pass computes in the low type: the
         *        products, the activations and the operations that move or add elements.
         * @return False for a root, an exponential, a quotient, a normalisation or a row sum.
         */
        [[nodiscard]] bool narrows_for_inference(OpID op) noexcept;

        /** @brief Narrows a whole forward pass, so no cast stands between its layers. */
        class InferencePrecisionPolicy final : public PrecisionPolicy
        {
            public:
                /**
                 * @brief Builds a policy that narrows to @p low.
                 * @return The policy, or InvalidDescription when @p low is no real float.
                 */
                [[nodiscard]] static Result<InferencePrecisionPolicy> make(DType low) noexcept;

                /** @brief Returns the low type for what narrows_for_inference() names. */
                PrecisionChoice choose(const PrecisionQuery& query) const override;

                /** @brief Returns "inference". */
                std::string_view name() const noexcept override;

            private:
                /** @brief Holds @p low, which make() has checked. */
                explicit InferencePrecisionPolicy(DType low) noexcept;

                /// @brief The type the forward pass computes in.
                DType low_;
        };
    } // namespace Graph
} // namespace SushiAI
