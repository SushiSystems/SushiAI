/**************************************************************************/
/* objective_registry.cpp                                                 */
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
 * @file objective_registry.cpp
 * @brief Implements the registry of the objectives a training file may name.
 * @author Mustafa Garip
 */

#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/train/augmix_jsd_objective.hpp>
#include <SushiAI/train/contrastive_objective.hpp>
#include <SushiAI/train/distillation_objective.hpp>
#include <SushiAI/train/binary_cross_entropy_objective.hpp>
#include <SushiAI/train/class_loss_factories.hpp>
#include <SushiAI/train/mean_squared_error_objective.hpp>
#include <SushiAI/train/multi_label_objective.hpp>
#include <SushiAI/train/ohem_objective.hpp>
#include <SushiAI/train/scheduled_sum_factory.hpp>
#include <SushiAI/train/sum_objective.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Joins the types of @p rows into "'a', 'b'" for a diagnostic. */
            [[nodiscard]] std::string list_types(SushiRuntime::span<const ObjectiveEntry> rows)
            {
                std::string listed;
                for (const ObjectiveEntry& row : rows)
                {
                    if (!listed.empty())
                        listed.append(", ");

                    listed.append("'").append(row.type).append("'");
                }

                return listed;
            }

        } // namespace

        Status ObjectiveRegistry::add(const ObjectiveEntry& row) noexcept
        {
            SA_FATAL_IF(row.type.empty(), "An objective row needs a non-empty type");
            SA_FATAL_IF(row.make == nullptr, "The objective row '{}' has no factory", row.type);

            SA_FAIL_IF(find(row.type) != nullptr, StatusCode::InvalidDescription,
                       "objective type '{}' is already registered", row.type);

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                rows_.push_back(row);
                return Status();
            });
        }

        const ObjectiveEntry* ObjectiveRegistry::find(std::string_view type) const noexcept
        {
            for (const ObjectiveEntry& row : rows_)
            {
                if (row.type == type)
                    return &row;
            }

            return nullptr;
        }

        SushiRuntime::span<const ObjectiveEntry> ObjectiveRegistry::rows() const noexcept
        {
            return SushiRuntime::span<const ObjectiveEntry>(rows_.data(), rows_.size());
        }

        Status register_objectives(ObjectiveRegistry& registry) noexcept
        {
            SA_TRY(registry.add(ObjectiveEntry{"cross_entropy", &make_cross_entropy}));
            SA_TRY(registry.add(
                ObjectiveEntry{K_BINARY_CROSS_ENTROPY_TYPE, &make_binary_cross_entropy}));
            SA_TRY(registry.add(ObjectiveEntry{K_MULTI_LABEL_TYPE, &make_multi_label}));
            SA_TRY(registry.add(
                ObjectiveEntry{K_MEAN_SQUARED_ERROR_TYPE, &make_mean_squared_error}));

            SA_TRY(registry.add(ObjectiveEntry{K_SOFT_BCE_TYPE, &make_soft_bce}));
            SA_TRY(registry.add(ObjectiveEntry{K_FOCAL_TYPE, &make_focal}));
            SA_TRY(registry.add(ObjectiveEntry{K_VARIFOCAL_TYPE, &make_varifocal}));
            SA_TRY(registry.add(
                ObjectiveEntry{K_LOGIT_ADJUSTED_TYPE, &make_logit_adjusted_ce}));
            SA_TRY(registry.add(ObjectiveEntry{K_SYMMETRIC_CE_TYPE, &make_symmetric_ce}));
            SA_TRY(registry.add(ObjectiveEntry{K_GENERALIZED_CE_TYPE, &make_generalized_ce}));

            SA_TRY(registry.add(ObjectiveEntry{K_COSINE_MARGIN_TYPE, &make_cosine_margin}));
            SA_TRY(registry.add(ObjectiveEntry{K_OHEM_TYPE, &make_ohem}));

            SA_TRY(registry.add(ObjectiveEntry{K_SUM_TYPE, &make_sum_objective}));
            SA_TRY(registry.add(ObjectiveEntry{K_SCHEDULED_SUM_TYPE, &make_scheduled_sum}));
            SA_TRY(registry.add(ObjectiveEntry{K_AUGMIX_JSD_TYPE, &make_augmix_jsd}));
            SA_TRY(registry.add(ObjectiveEntry{K_INFONCE_TYPE, &make_info_nce}));
            SA_TRY(registry.add(ObjectiveEntry{K_SIGLIP_TYPE, &make_sig_lip}));
            return registry.add(ObjectiveEntry{K_DISTILLATION_TYPE, &make_distillation});
        }

        Result<std::unique_ptr<Objective>> make_objective(const ObjectiveRegistry& registry,
                                                          std::string_view type,
                                                          const ObjectiveContext& given,
                                                          const Config::Value& attributes,
                                                          std::string_view context) noexcept
        {
            const ObjectiveEntry* const row = registry.find(type);
            SA_FAIL_IF(row == nullptr, StatusCode::InvalidDescription,
                       "unknown objective type '{}'; this build has: {}", type,
                       list_types(registry.rows()));

            if (given.registry == &registry)
                return row->make(given, attributes, context);

            // A composite builds its terms from the registry it was itself found in.
            SA_TRY_ASSIGN(const ObjectiveContext seen,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&given, &registry]()
            {
                ObjectiveContext copy = given;
                copy.registry = &registry;
                return copy;
            }));

            return row->make(seen, attributes, context);
        }

        Result<std::unique_ptr<Objective>> make_described_objective(
            const ObjectiveContext& given, const Config::Value& section,
            std::string_view context) noexcept
        {
            SA_FAIL_IF(given.registry == nullptr, StatusCode::InvalidDescription,
                       "{} builds an objective from a registry, and it was given none; build it "
                       "through make_objective",
                       context);

            const Config::SectionReader reader(section, context);
            SA_TRY(reader.check_object());
            SA_TRY_ASSIGN(const Config::Value* const type,
                          reader.find_of(K_OBJECTIVE_TYPE_KEY, Config::Kind::String));
            SA_TRY_ASSIGN(const std::string& type_name, type->as_string(context));

            // The factory refuses a key it does not know, so it sees its own alone.
            const Config::Value own = section.without(K_OBJECTIVE_TYPE_KEY);

            return make_objective(*given.registry, type_name, given, own, context);
        }

    } // namespace Train
} // namespace SushiAI
