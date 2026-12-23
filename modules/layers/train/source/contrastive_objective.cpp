/**************************************************************************/
/* contrastive_objective.cpp                                              */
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
 * @file contrastive_objective.cpp
 * @brief Composes the pair logits and a pair loss, and reads their settings.
 * @author Mustafa Garip
 */

#include <SushiAI/train/contrastive_objective.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/metrics.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_LOGITS_VALUE = "contrastive_logits";

            constexpr std::string_view K_PARTNER_KEY = "partner_output";

            constexpr std::string_view K_SCALE_KEY = "scale_output";

            constexpr std::string_view K_BIAS_OUTPUT_KEY = "bias_output";

            constexpr std::string_view K_TEMPERATURE_KEY = "temperature";

            constexpr std::string_view K_BIAS_KEY = "bias";

            constexpr std::string_view K_POSITIVES_KEY = "positives";

            constexpr std::string_view K_INFONCE_KEYS[] = {K_PARTNER_KEY, K_SCALE_KEY,
                                                           K_TEMPERATURE_KEY, K_POSITIVES_KEY};

            constexpr std::string_view K_SIGLIP_KEYS[] = {K_PARTNER_KEY,     K_SCALE_KEY,
                                                          K_TEMPERATURE_KEY, K_POSITIVES_KEY,
                                                          K_BIAS_OUTPUT_KEY, K_BIAS_KEY};

            /** @brief Reads the string under @p key into the selector of an output. */
            [[nodiscard]] Status read_named(const Config::Value& attributes, std::string_view key,
                                            std::string_view context,
                                            ObjectiveOutput& selected) noexcept
            {
                if (!attributes.has(std::string(key)))
                    return Status();

                const std::string where = Config::member_of(context, key);
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(std::string(key), where));
                SA_TRY_ASSIGN(const std::string* const name, Config::read_string(stated, where));
                SA_TRY_ASSIGN(selected, ObjectiveOutput::named(*name));
                return Status();
            }

            /** @brief Reads "positives", "diagonal" unless stated. */
            [[nodiscard]] Status read_pairing(const Config::Value& attributes,
                                              std::string_view context,
                                              ContrastivePairing& pairing) noexcept
            {
                if (!attributes.has(std::string(K_POSITIVES_KEY)))
                    return Status();

                const std::string where = Config::member_of(context, K_POSITIVES_KEY);
                SA_TRY_ASSIGN(const Config::Value& stated,
                              attributes.at(std::string(K_POSITIVES_KEY), where));
                SA_TRY_ASSIGN(const std::string* const name, Config::read_string(stated, where));
                SA_FAIL_IF(*name != "diagonal" && *name != "adjacent",
                           StatusCode::InvalidDescription,
                           "{} is 'diagonal' or 'adjacent'; got '{}'", where, *name);
                pairing = *name == "adjacent" ? ContrastivePairing::Adjacent
                                              : ContrastivePairing::Diagonal;
                return Status();
            }

            /** @brief Reads the sources of a contrastive section and refuses any other key. */
            [[nodiscard]] Result<ContrastiveSources> read_sources(
                const Config::Value& attributes, std::string_view context,
                SushiRuntime::span<const std::string_view> keys) noexcept
            {
                SA_TRY_ASSIGN(const ObjectiveSelection selection,
                              read_selection_with_keys(attributes, context, keys));
                SA_FAIL_IF(selection.mask.is_active() || selection.target.is_named(),
                           StatusCode::InvalidDescription,
                           "{} pairs whole rows; it takes no target, type mask or sample weight",
                           context);

                ContrastiveSources sources;
                sources.anchor = selection.output;
                SA_TRY(read_named(attributes, K_PARTNER_KEY, context, sources.partner));
                SA_TRY(read_named(attributes, K_SCALE_KEY, context, sources.scale));
                SA_TRY(read_named(attributes, K_BIAS_OUTPUT_KEY, context, sources.bias));
                SA_TRY(Config::SectionReader(attributes, context).read_optional(K_TEMPERATURE_KEY, sources.temperature));
                SA_TRY(Config::SectionReader(attributes, context).read_optional(K_BIAS_KEY, sources.constant_bias));
                SA_TRY(read_pairing(attributes, context, sources.pairing));
                return sources;
            }

            /** @brief Builds the objective of @p loss from a section of @p keys. */
            [[nodiscard]] Result<std::unique_ptr<Objective>> make_contrastive(
                const ObjectiveContext& given, const Config::Value& attributes,
                std::string_view context, SushiRuntime::span<const std::string_view> keys,
                PairLoss loss, std::string_view name) noexcept
            {
                SA_TRY_ASSIGN(ContrastiveSources sources,
                              read_sources(attributes, context, keys));
                SA_TRY_ASSIGN(std::unique_ptr<ContrastiveObjective> made,
                              ContrastiveObjective::make(given.batch, std::move(sources), loss,
                                                         name));
                return std::unique_ptr<Objective>(std::move(made));
            }
        } // namespace

        ContrastiveObjective::ContrastiveObjective(ContrastiveLogits logits, PairLoss loss,
                                                   std::string_view name) noexcept
            : logits_(std::move(logits)), loss_(loss), name_(name)
        {

        }

        Result<std::unique_ptr<ContrastiveObjective>> ContrastiveObjective::make(
            std::int64_t batch, ContrastiveSources sources, PairLoss loss,
            std::string_view name) noexcept
        {
            SA_TRY(ContrastiveLogits::check(batch, sources));
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ContrastiveObjective>(new ContrastiveObjective(
                    ContrastiveLogits(batch, std::move(sources)), loss, name));
            });
        }

        void ContrastiveObjective::declare(const Graph::GraphBuilder& builder,
                                           ObjectiveLeaves& leaves) const
        {
            logits_.declare(builder, leaves);
        }

        Result<LossTrace> ContrastiveObjective::loss(const Graph::GraphBuilder& builder,
                                                     const Graph::Graph&,
                                                     const NN::ModelOutputs& outputs,
                                                     const ObjectiveLeaves& leaves) const
        {
            SA_TRY_ASSIGN(const ContrastiveMatrices matrices, logits_.emit(builder, outputs));
            SA_TRY_ASSIGN(const Graph::ValueID value,
                          loss_(builder, matrices, leaves.at("pair_positives"),
                                leaves.at("pair_excluded")));
            return LossTrace(value);
        }

        Result<NN::ModelOutputs> ContrastiveObjective::declare_metric_values(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
            const LossTrace&) const
        {
            SA_TRY_ASSIGN(const ContrastiveMatrices matrices, logits_.emit(builder, outputs));
            NN::ModelOutputs values;
            SA_TRY(values.add(std::string(K_LOGITS_VALUE), matrices.forward));
            return values;
        }

        Status ContrastiveObjective::feed(const Data::Batch&, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const
        {
            return logits_.feed(leaves, pool);
        }

        Status ContrastiveObjective::measure(const StepView& step, Metrics& metrics) const
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const logits,
                          named_value(step, K_LOGITS_VALUE));
            const std::int64_t rows = logits_.rows();
            SA_TRY_ASSIGN(const std::vector<double> scores,
                          read_host_reals(*logits, rows * rows, "the pair logits"));

            std::int64_t correct = 0;
            for (std::int64_t row = 0; row < rows; ++row)
            {
                std::int64_t best = -1;
                for (std::int64_t column = 0; column < rows; ++column)
                {
                    if (logits_.is_excluded(row, column))
                        continue;

                    if (best < 0 || scores[static_cast<std::size_t>(row * rows + column)] >
                                        scores[static_cast<std::size_t>(row * rows + best)])
                        best = column;
                }
                correct += best == logits_.partner_of(row) ? 1 : 0;
            }

            return metrics.add(Metric{K_ACCURACY_METRIC,
                                      static_cast<double>(correct) / static_cast<double>(rows),
                                      true});
        }

        SushiRuntime::span<const std::string_view> ContrastiveObjective::metric_names()
            const noexcept
        {
            static constexpr std::string_view K_NAMES[] = {K_ACCURACY_METRIC};
            return SushiRuntime::span<const std::string_view>(K_NAMES, 1);
        }

        Result<std::unique_ptr<Objective>> make_info_nce(const ObjectiveContext& given,
                                                         const Config::Value& attributes,
                                                         std::string_view context) noexcept
        {
            return make_contrastive(
                given, attributes, context,
                SushiRuntime::span<const std::string_view>(K_INFONCE_KEYS, 4), &emit_info_nce,
                K_INFONCE_TYPE);
        }

        Result<std::unique_ptr<Objective>> make_sig_lip(const ObjectiveContext& given,
                                                        const Config::Value& attributes,
                                                        std::string_view context) noexcept
        {
            return make_contrastive(
                given, attributes, context,
                SushiRuntime::span<const std::string_view>(K_SIGLIP_KEYS, 6), &emit_sig_lip,
                K_SIGLIP_TYPE);
        }

    } // namespace Train
} // namespace SushiAI
