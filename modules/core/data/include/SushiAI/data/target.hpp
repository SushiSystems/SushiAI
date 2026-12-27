/**************************************************************************/
/* target.hpp                                                             */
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
 * @file target.hpp
 * @brief Declares a named target of a batch, its description, and the lookups by role.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @struct BatchTarget
         * @brief Holds the values one batch carries under one role.
         */
        struct BatchTarget
        {
            /** @brief Names what the values are for, e.g. K_ROLE_LABELS. */
            std::string role;

            /** @brief Holds [N, sample...] values in storage the host and the device share. */
            SushiBLAS::Tensor values;
        };

        /**
         * @struct TargetDescription
         * @brief States the role, the per-sample shape and the element type of one target.
         */
        struct TargetDescription
        {
            /** @brief Names what the values are for, e.g. K_ROLE_LABELS. */
            std::string role;

            /** @brief Holds the shape of one sample's values, batch axis left out. */
            Shape sample_shape;

            /** @brief Names the element type of the values. */
            DType dtype = DType::Float32;

            /** @brief Counts the classes an index spans, or 0 when the values are no index. */
            int64_t classes = 0;

            /** @brief A value of an index role that names no class, such as a void pixel. */
            std::optional<int64_t> ignored_class = std::nullopt;

            /** @brief The role whose zeros mark the unused slots of this one; empty: none. */
            std::string valid_role = {};

            /**
             * @brief False for indices into a vocabulary, which an audit does not count and
             *        whose @ref classes is the size of that vocabulary.
             */
            bool is_counted = true;
        };

        /**
         * @brief Returns the target of @p targets held under @p role.
         * @return A pointer into @p targets, or null when no target has that role.
         */
        [[nodiscard]] inline const BatchTarget* find_target(
            const std::vector<BatchTarget>& targets, std::string_view role) noexcept
        {
            for (const BatchTarget& target : targets)
            {
                if (target.role == role)
                    return &target;
            }

            return nullptr;
        }

        /**
         * @brief Returns the description of @p targets that states @p role.
         * @return A pointer into @p targets, or null when no description has that role.
         */
        [[nodiscard]] inline const TargetDescription* find_target(
            const std::vector<TargetDescription>& targets, std::string_view role) noexcept
        {
            for (const TargetDescription& target : targets)
            {
                if (target.role == role)
                    return &target;
            }

            return nullptr;
        }

    } // namespace Data
} // namespace SushiAI
