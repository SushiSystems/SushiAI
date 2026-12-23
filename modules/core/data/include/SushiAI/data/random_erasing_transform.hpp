/**************************************************************************/
/* random_erasing_transform.hpp                                           */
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
 * @file random_erasing_transform.hpp
 * @brief Declares random erasing over a collated batch.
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
        /** @brief Holds random erasing's parameters. */
        struct RandomErasingSettings
        {
            double min_area = 0.02;    /**< Smallest share of the image a box covers. */
            double max_area = 1.0 / 3; /**< Largest share of the image a box covers. */
            double min_aspect = 0.3;   /**< Aspect ratios run from this to its inverse. */
            BatchGate gate;            /**< When it acts; the probability is per sample. */
        };

        /**
         * @brief Sets a random box of each chosen sample of an [H, W, C] batch to zero
         *        (Zhong et al.); the targets are kept.
         */
        class RandomErasingTransform final : public BatchTransform
        {
            public:
                /**
                 * @brief Builds the transform.
                 * @return It, or InvalidDescription for areas outside 0 < min <= max < 1, an
                 *         aspect outside (0, 1] or a gate outside its ranges.
                 */
                [[nodiscard]] static Result<std::unique_ptr<RandomErasingTransform>> make(
                    const RandomErasingSettings& settings) noexcept;

                [[nodiscard]] Result<std::vector<TargetDescription>> describe(
                    const InputDescription& input,
                    const std::vector<TargetDescription>& targets) const noexcept override;

                [[nodiscard]] Status apply(const Batch& source, const BatchDraw& draw,
                                           Batch& batch) const noexcept override;

                [[nodiscard]] std::string_view name() const noexcept override
                {
                    return "random_erasing";
                }

            private:
                /** @brief Stores settings that make() has checked. */
                explicit RandomErasingTransform(const RandomErasingSettings& settings) noexcept
                    : settings_(settings)
                {

                }

                /// @brief Holds the parameters.
                RandomErasingSettings settings_;
        };
    } // namespace Data
} // namespace SushiAI
