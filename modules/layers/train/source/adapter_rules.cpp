/**************************************************************************/
/* adapter_rules.cpp                                                      */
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
 * @file adapter_rules.cpp
 * @brief Implements the reading of the "adapters" block and the attachment.
 * @author Mustafa Garip
 */

#include <SushiAI/train/adapter_rules.hpp>

#include <cstddef>
#include <iterator>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/seam/seam.hpp>

#include "target_walk.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_TYPE_KEY = "type";
            constexpr std::string_view K_RANK_KEY = "rank";
            constexpr std::string_view K_ALPHA_KEY = "alpha";
            constexpr std::string_view K_STABILIZED_KEY = "rank_stabilized";
            constexpr std::string_view K_DROPOUT_KEY = "dropout";
            constexpr std::string_view K_RATIO_KEY = "lora_plus_ratio";
            constexpr std::string_view K_TARGETS_KEY = "targets";

            /** @brief Lists the keys the block may carry. */
            constexpr std::string_view K_KEYS[] = {K_TYPE_KEY,    K_RANK_KEY,  K_ALPHA_KEY,
                                                   K_STABILIZED_KEY, K_DROPOUT_KEY,
                                                   K_RATIO_KEY,   K_TARGETS_KEY};

            /** @brief Reads the numbers of the adapter; alpha is the rank unless stated. */
            [[nodiscard]] Status read_numbers(const Config::SectionReader& reader,
                                              AdapterPlan& plan)
            {
                SA_TRY(reader.read_optional(K_RANK_KEY, plan.options.rank));

                plan.options.alpha = static_cast<double>(plan.options.rank);
                SA_TRY(reader.read_optional(K_ALPHA_KEY, plan.options.alpha));
                SA_TRY(reader.read_optional(K_DROPOUT_KEY, plan.options.dropout));
                SA_TRY(reader.read_optional(K_RATIO_KEY, plan.lora_plus_ratio));
                SA_TRY(reader.read_optional(K_STABILIZED_KEY,
                                            plan.options.rank_stabilized));

                SA_FAIL_IF(!(plan.lora_plus_ratio >= 1.0), StatusCode::InvalidDescription,
                           "{} must be at least 1, but it is {}", reader.member(K_RATIO_KEY),
                           plan.lora_plus_ratio);
                return NN::check_adapter_options(plan.options);
            }

            /** @brief Reads the whole block into a plan. */
            [[nodiscard]] Result<AdapterPlan> read_plan(const Config::Value& section,
                                                        std::string_view context)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                AdapterPlan plan;
                SA_TRY_ASSIGN(const Config::Value* const type, reader.find(K_TYPE_KEY));
                SA_TRY_ASSIGN(const std::string* const name,
                              Config::read_string(*type, reader.member(K_TYPE_KEY)));
                SA_TRY_ASSIGN(plan.kind, NN::find_adapter(*name));
                SA_TRY(read_numbers(reader, plan));
                SA_TRY(Detail::read_target_patterns(reader, K_TARGETS_KEY, plan.targets));
                return plan;
            }
        } // namespace

        Result<AdapterPlan> read_adapter_plan(const Config::Value& section,
                                              std::string_view context) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<AdapterPlan> { return read_plan(section, context); });
        }

        Status attach_adapters(NN::ModelGraph& model, const AdapterPlan& plan) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                return Detail::for_each_target_slot(
                    model, plan.targets, "the adapter target",
                    [&plan](const std::string&, NN::AdapterSlot& slot)
                    {
                        slot.attach(plan.kind.make(plan.options));
                    });
            });
        }

        void freeze_outside_adapters(NN::ModelGraph& model) noexcept
        {
            NN::for_each_parameter(model, [](const std::string&, NN::Parameter& parameter)
            {
                if (!parameter.is_adapter())
                    parameter.set_trainable(false);
            });
        }

    } // namespace Train
} // namespace SushiAI
