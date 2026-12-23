/**************************************************************************/
/* switch_transform.hpp                                                   */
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
 * @file switch_transform.hpp
 * @brief Declares the choice of one of two batch transforms per batch.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/batch_transform.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Applies one of two transforms to each batch, the MixUp/CutMix switch.
         *
         * Both must publish the same targets, so every batch of a run has one layout.
         */
        class SwitchTransform final : public BatchTransform
        {
            public:
                /**
                 * @brief Builds the switch.
                 * @param second_probability Chance a batch goes to @p second, in [0, 1].
                 * @return It, or InvalidDescription for a null transform or a probability
                 *         outside [0, 1].
                 */
                [[nodiscard]] static Result<std::unique_ptr<SwitchTransform>> make(
                    std::unique_ptr<BatchTransform> first, std::unique_ptr<BatchTransform> second,
                    double second_probability) noexcept;

                [[nodiscard]] Result<std::vector<TargetDescription>> describe(
                    const InputDescription& input,
                    const std::vector<TargetDescription>& targets) const noexcept override;

                [[nodiscard]] Status apply(const Batch& source, const BatchDraw& draw,
                                           Batch& batch) const noexcept override;

                [[nodiscard]] std::string_view name() const noexcept override
                {
                    return "mixup_cutmix";
                }

            private:
                /** @brief Stores two transforms that make() has checked. */
                SwitchTransform(std::unique_ptr<BatchTransform> first,
                                std::unique_ptr<BatchTransform> second,
                                double second_probability) noexcept
                    : first_(std::move(first)), second_(std::move(second)),
                      second_probability_(second_probability)
                {

                }

                /// @brief Holds the transform drawn with the remaining probability.
                std::unique_ptr<BatchTransform> first_;

                /// @brief Holds the transform drawn with second_probability_.
                std::unique_ptr<BatchTransform> second_;

                /// @brief Holds the chance of second_.
                double second_probability_;
        };
    } // namespace Data
} // namespace SushiAI
