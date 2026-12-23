/**************************************************************************/
/* quantization_plan.cpp                                                  */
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
 * @file quantization_plan.cpp
 * @brief Reads the "quantization" block and attaches it to a model.
 * @author Mustafa Garip
 */

#include <SushiAI/train/quantization_plan.hpp>

#include <cstddef>
#include <iterator>
#include <memory>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/fake_quant_adapter.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/seam/seam.hpp>

#include "target_walk.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_WEIGHT_BITS = "weight_bits";
            constexpr std::string_view K_ACTIVATION_BITS = "activation_bits";
            constexpr std::string_view K_PER_CHANNEL = "per_channel";
            constexpr std::string_view K_SYMMETRIC = "symmetric_activations";
            constexpr std::string_view K_LEARN_SCALE = "learn_scale";
            constexpr std::string_view K_TARGETS = "targets";
            constexpr std::string_view K_CALIBRATION = "calibration";
            constexpr std::string_view K_METHOD = "method";
            constexpr std::string_view K_PERCENTILE = "percentile";
            constexpr std::string_view K_BATCHES = "batches";

            /** @brief Lists the keys the block may carry. */
            constexpr std::string_view K_KEYS[] = {K_WEIGHT_BITS, K_ACTIVATION_BITS,
                                                   K_PER_CHANNEL, K_SYMMETRIC,
                                                   K_LEARN_SCALE, K_TARGETS, K_CALIBRATION};

            /** @brief Lists the keys of the "calibration" object. */
            constexpr std::string_view K_CALIBRATION_KEYS[] = {K_METHOD, K_PERCENTILE,
                                                               K_BATCHES};

            /** @brief Reads the "calibration" object into @p calibration. */
            [[nodiscard]] Status read_calibration(const Config::Value& section,
                                                  std::string_view context,
                                                  CalibrationOptions& calibration)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_CALIBRATION_KEYS,
                                                         std::size(K_CALIBRATION_KEYS))));
                if (reader.has(K_METHOD))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_METHOD));
                    SA_TRY_ASSIGN(const std::string* const method,
                                  Config::read_string(*member, reader.member(K_METHOD)));
                    SA_FAIL_IF(*method != "minmax" && *method != "percentile",
                               StatusCode::InvalidDescription,
                               "{} must be \"minmax\" or \"percentile\", but it is \"{}\"",
                               reader.member(K_METHOD), *method);
                    calibration.method = *method == "minmax" ? RangeMethod::MinMax
                                                             : RangeMethod::Percentile;
                }
                SA_TRY(reader.read_optional(K_PERCENTILE, calibration.percentile));
                SA_TRY(reader.read_optional(K_BATCHES, calibration.batches));
                SA_FAIL_IF(!(calibration.percentile > 50.0 && calibration.percentile <= 100.0),
                           StatusCode::InvalidDescription,
                           "{} must be above 50 and at most 100, but it is {}",
                           reader.member(K_PERCENTILE), calibration.percentile);
                SA_FAIL_IF(calibration.batches < 1, StatusCode::InvalidDescription,
                           "{} must be at least 1, but it is {}", reader.member(K_BATCHES),
                           calibration.batches);
                return Status();
            }

            /** @brief Reads the whole block into a plan. */
            [[nodiscard]] Result<QuantizationPlan> read_plan(const Config::Value& section,
                                                             std::string_view context)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                QuantizationPlan plan;
                SA_TRY(reader.read_optional(K_WEIGHT_BITS, plan.options.weight_bits));
                SA_TRY(reader.read_optional(K_ACTIVATION_BITS,
                                           plan.options.activation_bits));
                SA_TRY(reader.read_optional(K_PER_CHANNEL, plan.options.per_channel));
                SA_TRY(reader.read_optional(K_SYMMETRIC,
                                          plan.options.symmetric_activations));
                SA_TRY(reader.read_optional(K_LEARN_SCALE, plan.options.learn_scale));
                SA_TRY(NN::check_fake_quant_options(plan.options));
                if (reader.has(K_TARGETS))
                {
                    SA_TRY(Detail::read_target_patterns(reader, K_TARGETS, plan.targets));
                }
                if (reader.has(K_CALIBRATION))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_CALIBRATION));
                    SA_TRY(read_calibration(*member, reader.member(K_CALIBRATION),
                                            plan.calibration));
                }
                return plan;
            }

            /** @brief Attaches to each slot a target names, refusing a slot already taken. */
            [[nodiscard]] Status attach_all(NN::ModelGraph& model, const QuantizationPlan& plan)
            {
                std::string taken;
                const Status walked = Detail::for_each_target_slot(
                    model, plan.targets, "the quantization target",
                    [&plan, &taken](const std::string& name, NN::AdapterSlot& slot)
                    {
                        if (!slot.attached())
                            slot.attach(std::make_unique<NN::FakeQuantAdapter>(plan.options));
                        else if (taken.empty())
                            taken = name;
                    });

                SA_FAIL_IF(!taken.empty(), StatusCode::InvalidDescription,
                           "'{}' already holds a weight adapter; merge the adapters before "
                           "quantising",
                           taken);
                return walked;
            }
        } // namespace

        Status check_quantization_fitted(NN::ModelGraph& model, NN::ModelState& state) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                Status outcome;
                std::string unfitted;
                auto ignore = [](const std::string&, auto&)
                {

                };
                auto on_slot = [&state, &outcome, &unfitted](const std::string& name,
                                                             NN::AdapterSlot& slot)
                {
                    const auto* const fake =
                        dynamic_cast<const NN::FakeQuantAdapter*>(slot.adapter());
                    if (fake == nullptr || !outcome.is_ok() || !unfitted.empty())
                        return;

                    const Result<bool> fitted = fake->fitted(state);
                    if (!fitted.has_value())
                        outcome = fitted.status();
                    else if (!fitted.value())
                        unfitted = name;
                };
                const NN::StateVisitor visitor(ignore, ignore, on_slot);
                model.walk_state({}, visitor);

                SA_TRY(outcome);
                SA_FAIL_IF(!unfitted.empty(), StatusCode::InvalidDescription,
                           "'{}' has no fitted quantisation scale; fit them with "
                           "sushiai quantize",
                           unfitted);
                return Status();
            });
        }

        Result<QuantizationPlan> read_quantization_plan(const Config::Value& section,
                                                        std::string_view context) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<QuantizationPlan> { return read_plan(section, context); });
        }

        Status attach_quantization(NN::ModelGraph& model, const QuantizationPlan& plan) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate,
                                          [&]() -> Status { return attach_all(model, plan); });
        }

    } // namespace Train
} // namespace SushiAI
