/**************************************************************************/
/* layer_decay_assigner.hpp                                               */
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
 * @file layer_decay_assigner.hpp
 * @brief Declares the assigner that lowers the learning rate of a block by its depth.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the type a 'parameter_groups' object states for a LayerDecayAssigner. */
        inline constexpr std::string_view K_LAYER_DECAY_GROUPS_TYPE = "llrd";

        /** @brief Holds what a LayerDecayAssigner reads the depth of a parameter from. */
        struct LayerDecayOptions
        {
            /** @brief The factor one block of depth multiplies the learning rate by, in (0, 1]. */
            double decay = 1.0;

            /** @brief What a name carries before the index of its block: "layers.3.weight". */
            std::string prefix = "layers.";

            /** @brief The number of blocks; 0 reads it from the largest index a name states. */
            std::size_t layers = 0;

            /** @brief The patterns of the parameters that come before the first block. */
            std::vector<std::string> stem;
        };

        /**
         * @brief Checks that @p options describe a layer decay.
         * @return InvalidDescription for a decay outside (0, 1], an empty prefix or an empty
         *         stem pattern.
         */
        [[nodiscard]] Status check_layer_decay_options(const LayerDecayOptions& options) noexcept;

        /**
         * @brief Returns the block index @p name states right after @p prefix.
         * @return The index, or nothing for a name that does not start with @p prefix followed
         *         by one to nine digits that end the name or stand before a dot.
         */
        [[nodiscard]] std::optional<std::size_t> block_index_of(std::string_view name,
                                                                std::string_view prefix) noexcept;

        /**
         * @brief Gives block l of L the scale decay^(L - l), the stem decay^(L + 1) and the rest 1.
         *
         * The groups are the stem, then the L blocks in order, then every other parameter.
         */
        class LayerDecayAssigner final : public ParameterGroupAssigner
        {
            public:
                /**
                 * @brief Builds an assigner over @p options.
                 * @return The assigner, or the refusal of check_layer_decay_options().
                 */
                [[nodiscard]] static Result<std::unique_ptr<LayerDecayAssigner>> make(
                    LayerDecayOptions options) noexcept;

                /**
                 * @brief Returns L + 2 groups and the group of each of @p bindings.
                 * @return The assignment, or InvalidDescription when no name states a block, a
                 *         name states a block past the stated count, or a stem pattern matches
                 *         no name.
                 */
                [[nodiscard]] Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings) const noexcept override;

                /** @brief Returns the options the assigner was built over. */
                [[nodiscard]] const LayerDecayOptions& options() const noexcept;

            private:
                /** @brief Takes options check_layer_decay_options() accepted. */
                explicit LayerDecayAssigner(LayerDecayOptions options) noexcept;

                /** @brief Holds the options. */
                LayerDecayOptions options_;
        };

        /**
         * @brief Builds a LayerDecayAssigner from a 'parameter_groups' object.
         * @param section The object: "decay", and optionally "prefix", "layers" and "stem".
         * @param context What to call the section in a diagnostic.
         * @return The assigner, or InvalidDescription for a member it cannot read.
         */
        [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> make_layer_decay_assigner(
            const Config::Value& section, std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
