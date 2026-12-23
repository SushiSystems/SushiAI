/**************************************************************************/
/* mixup_transform.hpp                                                    */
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
 * @file mixup_transform.hpp
 * @brief Declares MixUp over a collated batch.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/batch_gate.hpp>
#include <SushiAI/data/batch_transform.hpp>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Holds MixUp's parameters. */
        struct MixUpSettings
        {
            double alpha = 0.8; /**< Beta(alpha, alpha) of the blend weight. */
            BatchGate gate;     /**< When it acts. */
        };

        /**
         * @brief Blends each row with the row mirrored across the batch (Zhang et al.).
         *
         * Row i becomes w x_i + (1 - w) x_(n-1-i) with one w per batch. An integer "labels"
         * role stays, holding the label of the heavier side, and "soft_labels" is added; a
         * float target is blended with the same w. A box or mask target is refused.
         */
        class MixUpTransform final : public BatchTransform
        {
            public:
                /**
                 * @brief Builds the transform.
                 * @return It, or InvalidDescription for an alpha that is not positive or a
                 *         gate outside its ranges.
                 */
                [[nodiscard]] static Result<std::unique_ptr<MixUpTransform>> make(
                    const MixUpSettings& settings) noexcept;

                [[nodiscard]] Result<std::vector<TargetDescription>> describe(
                    const InputDescription& input,
                    const std::vector<TargetDescription>& targets) const noexcept override;

                [[nodiscard]] Status apply(const Batch& source, const BatchDraw& draw,
                                           Batch& batch) const noexcept override;

                [[nodiscard]] std::string_view name() const noexcept override { return "mixup"; }

            private:
                /** @brief Stores settings that make() has checked. */
                explicit MixUpTransform(const MixUpSettings& settings) noexcept
                    : settings_(settings)
                {

                }

                /// @brief Holds the parameters.
                MixUpSettings settings_;
        };
    } // namespace Data
} // namespace SushiAI
