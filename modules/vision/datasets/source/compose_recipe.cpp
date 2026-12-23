/**************************************************************************/
/* compose_recipe.cpp                                                     */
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
 * @file compose_recipe.cpp
 * @brief Implements the reading of stage objects and the chain they build.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/compose_recipe.hpp>

#include <limits>
#include <utility>

#include <SushiAI/config/section_reader.hpp>

#include "disk.hpp"
#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_RECIPE = "ComposeRecipe";

        /** @brief Names the type key of a stage. */
        constexpr std::string_view K_TYPE_KEY = "type";

        /** @brief Holds the keys every stage has. */
        constexpr std::string_view K_STAGE_KEYS[] = {"type", "p", "start_epoch", "end_epoch",
                                                     "close_epochs"};

        /** @brief Holds the size make() builds every stage at to check it. */
        constexpr Imaging::ImageSize K_CHECK_SIZE{640, 640};

        /** @brief Returns the types the table holds, quoted and separated. */
        [[nodiscard]] std::string listed_types()
        {
            std::string listed;
            for (const SushiRuntime::span<const TransformEntry>& family : transform_table())
            {
                for (const TransformEntry& row : family)
                    listed.append(listed.empty() ? "'" : ", '").append(row.type).append("'");
            }

            return listed;
        }
    } // namespace

    Result<ComposeRecipe::Stage> ComposeRecipe::read_stage(const Config::Value& stated,
                                                           std::string context)
    {
        const Config::SectionReader reader(stated, context);
        SA_TRY(reader.check_object());
        SA_TRY_ASSIGN(const Config::Value* const type_value, reader.find(K_TYPE_KEY));
        SA_TRY_ASSIGN(const std::string& type, type_value->as_string(reader.member(K_TYPE_KEY)));

        const TransformEntry* const entry = find_transform(type);
        SA_FAIL_IF(entry == nullptr, StatusCode::InvalidDescription,
                   "{} is '{}', which is no transform; this build has: {}",
                   reader.member(K_TYPE_KEY), type, listed_types());

        std::vector<std::string_view> allowed(std::begin(K_STAGE_KEYS), std::end(K_STAGE_KEYS));
        allowed.insert(allowed.end(), entry->keys.begin(), entry->keys.end());
        SA_TRY(reader.check_keys(
            Config::KeySpan(allowed.data(), allowed.size())));

        const Detail::StageParams params(stated, context);
        Imaging::StageGate gate;
        SA_TRY_ASSIGN(gate.probability, params.real("p", entry->default_probability));
        SA_TRY_ASSIGN(gate.start_epoch, params.whole("start_epoch", gate.start_epoch));
        SA_TRY_ASSIGN(gate.end_epoch, params.whole("end_epoch", gate.end_epoch));
        SA_TRY_ASSIGN(gate.close_epochs, params.whole("close_epochs", gate.close_epochs));

        return Stage{entry, stated, std::move(context), gate};
    }

    Result<std::unique_ptr<const ComposeRecipe>> ComposeRecipe::make(
        const Config::Value& pipeline, std::string_view context) noexcept
    {
        using Made = Result<std::unique_ptr<const ComposeRecipe>>;
        return Detail::at_boundary(K_RECIPE, [&]() -> Made
        {
            const Config::SectionReader reader(pipeline, context);
            SA_TRY_ASSIGN(const Config::Value* const listed, reader.find(K_STAGES_KEY));
            SA_TRY_ASSIGN(const std::vector<Config::Value>& entries,
                          listed->as_array(reader.member(K_STAGES_KEY)));
            SA_FAIL_IF(entries.empty(), StatusCode::InvalidDescription, "{} lists no stage",
                       reader.member(K_STAGES_KEY));

            std::vector<Stage> stages;
            stages.reserve(entries.size());
            for (std::size_t i = 0; i < entries.size(); ++i)
            {
                SA_TRY_ASSIGN(Stage stage,
                              read_stage(entries[i], Config::entry_of(
                                                         reader.member(K_STAGES_KEY), i)));
                stages.push_back(std::move(stage));
            }

            std::unique_ptr<const ComposeRecipe> recipe(new ComposeRecipe(std::move(stages)));
            SA_TRY_ASSIGN(const Imaging::TransformChain checked, recipe->build(K_CHECK_SIZE));
            (void)checked;
            return Made(std::move(recipe));
        });
    }

    std::string_view ComposeRecipe::name() const noexcept
    {
        return K_PIPELINE_COMPOSE;
    }

    Result<Imaging::TransformChain> ComposeRecipe::build(Imaging::ImageSize size) const noexcept
    {
        return Detail::at_boundary(K_RECIPE, [&]() -> Result<Imaging::TransformChain>
        {
            Imaging::TransformChain chain(Imaging::StreamPolicy::PerStage);
            for (const Stage& stage : stages_)
            {
                SA_TRY_ASSIGN(Imaging::AnyTransform transform,
                              stage.entry->make(StageRequest{stage.section, stage.context, size}));
                SA_TRY(SA_ANNOTATE(chain.add(std::move(transform), stage.gate), "{}",
                                   stage.context));
            }

            return Result<Imaging::TransformChain>(std::move(chain));
        });
    }
} // namespace SushiAI::Vision::Datasets
