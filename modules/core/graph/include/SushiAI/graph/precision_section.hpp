/**************************************************************************/
/* precision_section.hpp                                                  */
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
 * @file precision_section.hpp
 * @brief Declares the reader of the "precision" value of a training file.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <optional>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/precision.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names the key of a training file that states the precision of a run. */
        inline constexpr std::string_view K_PRECISION_SECTION = "precision";

        /** @brief Names the precision that keeps every operation in the graph's own type. */
        inline constexpr std::string_view K_FP32_PRECISION = "fp32";

        /** @brief Names the precision that narrows the compute-bound operations to half. */
        inline constexpr std::string_view K_FP16_PRECISION = "fp16";

        /**
         * @struct PrecisionSection
         * @brief Holds what the "precision" value of a training file states.
         */
        struct PrecisionSection
        {
            /** @brief Holds the type compute-bound operations narrow to; unset narrows none. */
            std::optional<DType> low;

            /**
             * @brief Holds the "loss_scaling" member as stated, null when the value has none.
             *
             * This module reads none of it; @c Optim::read_loss_scaling does.
             */
            Config::Value loss_scaling;
        };

        /**
         * @brief Reads the "precision" value of a training file.
         * @param section Null, a string that names a precision, or an object with "type" and,
         *                optionally, "loss_scaling".
         * @return fp32 for null; InvalidDescription for another kind, a key the object does
         *         not have, or a name that is no precision of this build.
         */
        [[nodiscard]] Result<PrecisionSection> read_precision_section(
            const Config::Value& section) noexcept;

        /** @brief Returns the name a training file gives the precision of @p section. */
        [[nodiscard]] std::string_view precision_name(const PrecisionSection& section) noexcept;

        /**
         * @brief Builds the policy @p section asks for.
         * @return Null for a section that narrows nothing; else a mixed policy over its low
         *         type, or the refusal of MixedPrecisionPolicy::make or of the allocation.
         */
        [[nodiscard]] Result<std::unique_ptr<PrecisionPolicy>> make_precision_policy(
            const PrecisionSection& section) noexcept;

    } // namespace Graph
} // namespace SushiAI
