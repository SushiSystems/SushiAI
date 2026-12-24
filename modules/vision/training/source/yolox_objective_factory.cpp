/**************************************************************************/
/* yolox_objective_factory.cpp                                            */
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
 * @file yolox_objective_factory.cpp
 * @brief Implements the building of a YoloxObjective from an objective section.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_objective_factory.hpp>

#include <iterator>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/row_mask.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the name a refusal gives the objective section. */
        constexpr std::string_view K_SECTION = "objective";

        /** @brief Holds the key that names the objective's type. */
        constexpr std::string_view K_TYPE_KEY = "type";
    } // namespace

    Result<YoloxObjective> build_yolox_objective(const Train::ObjectiveContext& given,
                                                 const Config::Value& attributes) noexcept
    {
        SA_FAIL_IF(given.task.is_null(), StatusCode::InvalidDescription,
                   "the model file has no 'task' section, which states the assigner a '{}' "
                   "objective trains with",
                   K_YOLOX_OBJECTIVE_TYPE);

        const Config::SectionReader reader(attributes, K_SECTION);
        SA_TRY(reader.check_object());
        const std::string_view keys[] = {K_TYPE_KEY, Train::K_SAMPLE_WEIGHT_KEY,
                                         K_YOLOX_LOSS_KEYS[0], K_YOLOX_LOSS_KEYS[1]};
        SA_TRY(reader.check_keys(Config::KeySpan(keys, std::size(keys))));
        SA_TRY(reader.check_type(K_TYPE_KEY, K_YOLOX_OBJECTIVE_TYPE, "a YOLOX objective"));

        SA_TRY_ASSIGN(Detect::Yolox::YoloxTask task, Detect::Yolox::read_yolox_task(given.task));
        SA_TRY_ASSIGN(const YoloxLossSettings settings, read_yolox_loss_settings(attributes));
        SA_TRY_ASSIGN(YoloxModelFacts facts,
                      derive_yolox_model_facts(given.input_sample, given.outputs));

        SA_FAIL_IF(given.classes != 0 && given.classes != facts.classes,
                   StatusCode::Incompatible,
                   "the data spans {} classes, but the model's class ports hold {}",
                   given.classes, facts.classes);

        bool reads_sample_weight = false;
        if (attributes.has(Train::K_SAMPLE_WEIGHT_KEY))
        {
            const std::string where = Config::member_of(K_SECTION, Train::K_SAMPLE_WEIGHT_KEY);
            SA_TRY_ASSIGN(const Config::Value& stated,
                          attributes.at(Train::K_SAMPLE_WEIGHT_KEY, where));
            SA_TRY_ASSIGN(reads_sample_weight, stated.as_bool(where));
        }

        return YoloxObjective::make(std::move(facts), std::move(task), given.batch, settings,
                                    reads_sample_weight);
    }

    Result<std::unique_ptr<Train::Objective>> make_yolox_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept
    {
        Result<YoloxObjective> built = build_yolox_objective(given, attributes);
        SA_TRY(SA_ANNOTATE(built.status(), "{}", context));

        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<Train::Objective>(
                std::make_unique<YoloxObjective>(std::move(built).value()));
        });
    }

} // namespace SushiAI::Vision::Training
