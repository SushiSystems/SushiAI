/**************************************************************************/
/* mup_assigner.hpp                                                       */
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
 * @file mup_assigner.hpp
 * @brief Declares the assigner that scales the learning rate of hidden weights by the width.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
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
        /** @brief Names the type a 'parameter_groups' object states for a MuPAssigner. */
        inline constexpr std::string_view K_MUP_GROUPS_TYPE = "mup";

        /** @brief Holds the group of the parameters a MuPAssigner leaves at the base rate. */
        inline constexpr std::uint32_t K_MUP_BASE_GROUP = 0;

        /** @brief Holds the group of the hidden weights a MuPAssigner scales. */
        inline constexpr std::uint32_t K_MUP_HIDDEN_GROUP = 1;

        /** @brief Holds the width a model was widened by and the weights that read its input. */
        struct MuPOptions
        {
            /** @brief The width of the model over the width its learning rate was tuned at. */
            double width_mult = 1.0;

            /** @brief The patterns of the weights that read the input and keep the base rate. */
            std::vector<std::string> read_in;
        };

        /**
         * @brief Checks that @p options describe a width scaling.
         * @return InvalidDescription for a width_mult that is not positive and finite, or for
         *         an empty read_in pattern.
         */
        [[nodiscard]] Status check_mup_options(const MuPOptions& options) noexcept;

        /**
         * @brief Gives the hidden weights the scale 1 / width_mult and leaves every other one.
         *
         * A hidden weight has the role Weight and a name no read_in pattern matches.
         */
        class MuPAssigner final : public ParameterGroupAssigner
        {
            public:
                /**
                 * @brief Builds an assigner over @p options.
                 * @return The assigner, or the refusal of check_mup_options().
                 */
                [[nodiscard]] static Result<std::unique_ptr<MuPAssigner>> make(
                    MuPOptions options) noexcept;

                /**
                 * @brief Returns K_MUP_BASE_GROUP and K_MUP_HIDDEN_GROUP and the group of each
                 *        of @p bindings.
                 * @return The assignment, or InvalidDescription for a read_in pattern that
                 *         matches no name.
                 */
                [[nodiscard]] Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings) const noexcept override;

                /** @brief Returns the options the assigner was built over. */
                [[nodiscard]] const MuPOptions& options() const noexcept;

            private:
                /** @brief Takes options check_mup_options() accepted. */
                explicit MuPAssigner(MuPOptions options) noexcept;

                /** @brief Holds the options. */
                MuPOptions options_;
        };

        /**
         * @brief Builds a MuPAssigner from a 'parameter_groups' object.
         * @param section The object: "width_mult", and optionally "read_in".
         * @param context What to call the section in a diagnostic.
         * @return The assigner, or InvalidDescription for a member it cannot read.
         */
        [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> make_mup_assigner(
            const Config::Value& section, std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
