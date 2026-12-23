/**************************************************************************/
/* batch_transform_config.cpp                                             */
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
 * @file batch_transform_config.cpp
 * @brief Implements the table of batch transform types and their keys.
 * @author Mustafa Garip
 */

#include <SushiAI/data/batch_transform_config.hpp>

#include <iterator>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/data/cutmix_transform.hpp>
#include <SushiAI/data/mixup_transform.hpp>
#include <SushiAI/data/random_erasing_transform.hpp>
#include <SushiAI/data/switch_transform.hpp>
#include <SushiAI/data/teacher_view_transform.hpp>

#include "section_numbers.hpp"

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            [[nodiscard]] Result<BatchGate> read_gate(const Config::Value& section,
                                                      std::string_view context) noexcept
            {
                BatchGate gate;
                SA_TRY_ASSIGN(const double probability,
                              Sections::real_or(section, "probability", gate.probability, context));
                gate.probability = static_cast<float>(probability);
                SA_TRY_ASSIGN(
                    gate.start_epoch,
                    Sections::whole_or(section, "start_epoch", gate.start_epoch, context));
                SA_TRY_ASSIGN(
                    gate.close_epochs,
                    Sections::whole_or(section, "close_epochs", gate.close_epochs, context));
                return gate;
            }

            [[nodiscard]] Result<std::unique_ptr<BatchTransform>> make_mixup(
                const Config::Value& section, std::string_view context) noexcept
            {
                MixUpSettings settings;
                SA_TRY_ASSIGN(settings.alpha,
                              Sections::real_or(section, "alpha", settings.alpha, context));
                SA_TRY_ASSIGN(settings.gate, read_gate(section, context));
                SA_TRY_ASSIGN(std::unique_ptr<MixUpTransform> made,
                              MixUpTransform::make(settings));
                return std::unique_ptr<BatchTransform>(std::move(made));
            }

            [[nodiscard]] Result<std::unique_ptr<BatchTransform>> make_cutmix(
                const Config::Value& section, std::string_view context) noexcept
            {
                CutMixSettings settings;
                SA_TRY_ASSIGN(settings.alpha,
                              Sections::real_or(section, "alpha", settings.alpha, context));
                SA_TRY_ASSIGN(settings.gate, read_gate(section, context));
                SA_TRY_ASSIGN(std::unique_ptr<CutMixTransform> made,
                              CutMixTransform::make(settings));
                return std::unique_ptr<BatchTransform>(std::move(made));
            }

            [[nodiscard]] Result<std::unique_ptr<BatchTransform>> make_mixup_cutmix(
                const Config::Value& section, std::string_view context) noexcept
            {
                MixUpSettings mixup;
                CutMixSettings cutmix;
                SA_TRY_ASSIGN(mixup.alpha,
                              Sections::real_or(section, "mixup_alpha", mixup.alpha, context));
                SA_TRY_ASSIGN(cutmix.alpha,
                              Sections::real_or(section, "cutmix_alpha", cutmix.alpha, context));
                SA_TRY_ASSIGN(const double switch_prob,
                              Sections::real_or(section, "switch_prob", 0.5, context));
                SA_TRY_ASSIGN(mixup.gate, read_gate(section, context));
                cutmix.gate = mixup.gate;

                SA_TRY_ASSIGN(std::unique_ptr<MixUpTransform> first, MixUpTransform::make(mixup));
                SA_TRY_ASSIGN(std::unique_ptr<CutMixTransform> second,
                              CutMixTransform::make(cutmix));
                SA_TRY_ASSIGN(std::unique_ptr<SwitchTransform> made,
                              SwitchTransform::make(std::move(first), std::move(second),
                                                    switch_prob));
                return std::unique_ptr<BatchTransform>(std::move(made));
            }

            [[nodiscard]] Result<std::unique_ptr<BatchTransform>> make_random_erasing(
                const Config::Value& section, std::string_view context) noexcept
            {
                RandomErasingSettings settings;
                SA_TRY_ASSIGN(settings.min_area, Sections::real_or(section, "min_area",
                                                                   settings.min_area, context));
                SA_TRY_ASSIGN(settings.max_area, Sections::real_or(section, "max_area",
                                                                   settings.max_area, context));
                SA_TRY_ASSIGN(settings.min_aspect,
                              Sections::real_or(section, "min_aspect", settings.min_aspect,
                                                context));
                SA_TRY_ASSIGN(settings.gate, read_gate(section, context));
                if (!section.has("probability"))
                    settings.gate.probability = 0.25f;
                SA_TRY_ASSIGN(std::unique_ptr<RandomErasingTransform> made,
                              RandomErasingTransform::make(settings));
                return std::unique_ptr<BatchTransform>(std::move(made));
            }

            [[nodiscard]] Result<std::unique_ptr<BatchTransform>> make_teacher_view(
                const Config::Value& section, std::string_view context) noexcept
            {
                SA_TRY_ASSIGN(const Config::Value& stated, section.at("student", context));
                SA_TRY_ASSIGN(std::unique_ptr<BatchTransform> student,
                              make_batch_transform(stated,
                                                   Config::member_of(context, "student")));
                SA_TRY_ASSIGN(std::unique_ptr<TeacherViewTransform> made,
                              TeacherViewTransform::make(std::move(student)));
                return std::unique_ptr<BatchTransform>(std::move(made));
            }

            /** @brief Holds one batch transform type. */
            struct TransformType
            {
                std::string_view type;
                Result<std::unique_ptr<BatchTransform>> (*make)(const Config::Value& section,
                                                                std::string_view context) noexcept;
                Config::KeySpan keys;
            };

            constexpr std::string_view K_PAIR_KEYS[] = {"type", "alpha", "probability",
                                                        "start_epoch", "close_epochs"};
            constexpr std::string_view K_SWITCH_KEYS[] = {
                "type", "mixup_alpha", "cutmix_alpha", "switch_prob",
                "probability", "start_epoch", "close_epochs"};
            constexpr std::string_view K_ERASING_KEYS[] = {
                "type", "min_area", "max_area", "min_aspect", "probability", "start_epoch",
                "close_epochs"};
            constexpr std::string_view K_VIEW_KEYS[] = {"type", "student"};
        } // namespace

        Result<std::unique_ptr<BatchTransform>> make_batch_transform(
            const Config::Value& section, std::string_view context) noexcept
        {
            static const TransformType K_TYPES[] = {
                {"mixup", &make_mixup, {K_PAIR_KEYS, std::size(K_PAIR_KEYS)}},
                {"cutmix", &make_cutmix, {K_PAIR_KEYS, std::size(K_PAIR_KEYS)}},
                {"mixup_cutmix", &make_mixup_cutmix, {K_SWITCH_KEYS, std::size(K_SWITCH_KEYS)}},
                {"random_erasing", &make_random_erasing,
                 {K_ERASING_KEYS, std::size(K_ERASING_KEYS)}},
                {"teacher_view", &make_teacher_view, {K_VIEW_KEYS, std::size(K_VIEW_KEYS)}},
            };

            const Config::SectionReader reader(section, context);
            SA_TRY(reader.check_object());
            SA_TRY_ASSIGN(const Config::Value* const stated, reader.find("type"));
            SA_TRY_ASSIGN(const std::string* const type,
                          Config::read_string(*stated, reader.member("type")));

            for (const TransformType& row : K_TYPES)
            {
                if (row.type != *type)
                    continue;

                SA_TRY(reader.check_keys(row.keys));
                return row.make(section, context);
            }

            SA_FAIL_IF(true, StatusCode::InvalidDescription,
                       "{} is '{}'; a batch transform is mixup, cutmix, mixup_cutmix, "
                       "random_erasing or teacher_view",
                       reader.member("type"), *type);
            return std::unique_ptr<BatchTransform>();
        }
    } // namespace Data
} // namespace SushiAI
