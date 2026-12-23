/**************************************************************************/
/* compose_recipe.hpp                                                     */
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
 * @file compose_recipe.hpp
 * @brief Declares the recipe of the stages a data section lists.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/datasets/chain_recipe.hpp>
#include <SushiAI/vision/datasets/transform_table.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Names the pipeline of a stage list, in a data section. */
    inline constexpr std::string_view K_PIPELINE_COMPOSE = "compose";

    /** @brief Names the key of a pipeline object that holds its stages. */
    inline constexpr std::string_view K_STAGES_KEY = "stages";

    /**
     * @brief Builds the stages of a pipeline object, each behind its gate, in list order.
     *
     * A stage has "type", the gate keys "p", "start_epoch", "end_epoch" and "close_epochs",
     * and the keys of its row in transform_table(). Stage k draws from its own stream.
     */
    class ComposeRecipe final : public ChainRecipe
    {
        public:
            /**
             * @brief Reads the stages of a pipeline object and builds each once to check it.
             * @return The recipe, never null; InvalidDescription for a missing or empty list,
             *         an unknown type or key, or a value a stage or a gate refuses.
             */
            [[nodiscard]] static Result<std::unique_ptr<const ComposeRecipe>> make(
                const Config::Value& pipeline, std::string_view context) noexcept;

            [[nodiscard]] std::string_view name() const noexcept override;

            [[nodiscard]] Result<Imaging::TransformChain> build(
                Imaging::ImageSize size) const noexcept override;

        private:
            /** @brief Holds one stage as it was read. */
            struct Stage
            {
                const TransformEntry* entry; /**< The row of its type. */
                Config::Value section;       /**< Its object. */
                std::string context;         /**< Its name in a message. */
                Imaging::StageGate gate;     /**< When it runs. */
            };

            /** @brief Keeps stages make() has read. */
            explicit ComposeRecipe(std::vector<Stage> stages) noexcept
                : stages_(std::move(stages))
            {

            }

            /** @brief Reads one stage object. */
            [[nodiscard]] static Result<Stage> read_stage(const Config::Value& stated,
                                                          std::string context);

            /// @brief Holds the stages in list order.
            std::vector<Stage> stages_;
    };
} // namespace SushiAI::Vision::Datasets
