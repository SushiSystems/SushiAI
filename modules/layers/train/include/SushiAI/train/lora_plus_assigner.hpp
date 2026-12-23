/**************************************************************************/
/* lora_plus_assigner.hpp                                                 */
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
 * @file lora_plus_assigner.hpp
 * @brief Declares the group rule that raises the rate of the "lora_b" matrices.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Multiplies the rate of every "lora_b" parameter, after LoRA+ (Hayou et al.).
         *
         * The group another rule gives such a parameter is copied with its rate scaled.
         */
        class LoraPlusAssigner final : public ParameterGroupAssigner
        {
            public:
                /**
                 * @brief Wraps @p rules, whose groups it copies.
                 * @param ratio The multiplier of the rate, at least 1.
                 */
                LoraPlusAssigner(std::unique_ptr<ParameterGroupAssigner> rules,
                                 double ratio) noexcept;

                [[nodiscard]] Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings)
                    const noexcept override;

            private:
                std::unique_ptr<ParameterGroupAssigner> rules_;

                double ratio_;
        };

    } // namespace Train
} // namespace SushiAI
