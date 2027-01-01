/**************************************************************************/
/* free_output_stage.cpp                                                  */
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
 * @file free_output_stage.cpp
 * @brief Implements FreeOutputStage.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include "free_output_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>

#include "decoded_outputs.hpp"
#include "labelled_levels.hpp"

namespace SushiAI::Vision::Inference::Detail
{
    namespace
    {
        using Graph::GraphBuilder;
        using Graph::Traced;
        using Graph::ValueID;

        /** @brief Returns the boxes of @p level in pixels, read from @p ports. */
        [[nodiscard]] Traced trace_boxes(const GraphBuilder& builder,
                                         const NN::ModelOutputs& published,
                                         const Training::FreeLevelFacts& level,
                                         const Training::FreeLevelPorts& ports)
        {
            SA_TRY_ASSIGN(const ValueID sides, published.at(ports.boxes));
            return builder.free_box_decode(sides, static_cast<double>(level.stride));
        }

        /** @brief Names the best class of each row of a logit table and its logit. */
        struct BestClass
        {
            ValueID label = Graph::K_NO_VALUE; /**< INT64 `[R]` columns. */
            ValueID logit = Graph::K_NO_VALUE; /**< `[R]` logits; NaN for a row not all finite. */
        };

        /** @brief Traces the best class of each row of the `[R, C]` @p table. */
        [[nodiscard]] Result<BestClass> trace_best_class(const GraphBuilder& builder,
                                                         ValueID table)
        {
            BestClass best;
            SA_TRY_ASSIGN(best.label, builder.argmax_rows(table));
            SA_TRY_ASSIGN(const ValueID largest, builder.take_along(table, best.label));

            // argmax_rows passes over a NaN; a sum less itself is 0 for finite logits, else NaN.
            const Shape rows{builder.graph().value(table).shape[0]};
            SA_TRY_ASSIGN(const ValueID sum,
                          builder.sum_along(table, rows, Graph::BroadcastSide::Leading));
            SA_TRY_ASSIGN(const ValueID residue, builder.sub(sum, sum));
            SA_TRY_ASSIGN(best.logit, builder.add(largest, residue));
            return best;
        }

        /** @brief Traces the best class and its logit for each anchor of every level. */
        [[nodiscard]] Result<NN::ModelOutputs> trace_best_classes(
            const GraphBuilder& builder, const NN::ModelOutputs& published,
            const Training::FreeModelFacts& facts, std::int64_t batch)
        {
            NN::ModelOutputs decoded;
            for (std::size_t k = 0; k < facts.levels.size(); ++k)
            {
                const Training::FreeLevelFacts& level = facts.levels[k];
                SA_TRY_ASSIGN(const ValueID logits, published.at(level.one_to_many.scores));
                SA_TRY_ASSIGN(const ValueID table,
                              builder.reshape(logits, Shape{batch * level.height * level.width,
                                                            facts.classes}));
                LabelledLevelValues values;
                SA_TRY_ASSIGN(values.boxes,
                              trace_boxes(builder, published, level, level.one_to_many));
                SA_TRY_ASSIGN(const BestClass best, trace_best_class(builder, table));
                values.label = best.label;
                values.best = best.logit;
                SA_TRY(LabelledLevels::publish(decoded, k, values));
            }
            return std::move(decoded);
        }

        /** @brief Returns the class logits of every anchor of the batch as one `[R, C]` table. */
        [[nodiscard]] Traced trace_logit_table(const GraphBuilder& builder,
                                               const NN::ModelOutputs& published,
                                               const Training::FreeModelFacts& facts,
                                               std::int64_t batch, std::int64_t anchors)
        {
            // One image is one row here, so joining the levels keeps its anchors together.
            std::vector<ValueID> levels;
            for (const Training::FreeLevelFacts& level : facts.levels)
            {
                SA_TRY_ASSIGN(const ValueID logits, published.at(level.one_to_one.scores));
                SA_TRY_ASSIGN(const ValueID line,
                              builder.reshape(logits, Shape{batch, 1, 1,
                                                            level.height * level.width *
                                                                facts.classes}));
                levels.push_back(line);
            }
            SA_TRY_ASSIGN(const ValueID joined,
                          builder.concat_channels(SushiRuntime::span<const ValueID>(
                              levels.data(), levels.size())));
            return builder.reshape(joined, Shape{batch * anchors, facts.classes});
        }

        /** @brief Traces the best rows of each image and the class logits of those rows. */
        [[nodiscard]] Result<NN::ModelOutputs> trace_top_rows(
            const GraphBuilder& builder, const NN::ModelOutputs& published,
            const Training::FreeModelFacts& facts, std::int64_t batch)
        {
            NN::ModelOutputs decoded;
            std::int64_t anchors = 0;
            for (std::size_t k = 0; k < facts.levels.size(); ++k)
            {
                const Training::FreeLevelFacts& level = facts.levels[k];
                SA_TRY_ASSIGN(const ValueID boxes,
                              trace_boxes(builder, published, level, level.one_to_one));
                SA_TRY(decoded.add(decoded_name(K_DECODED_LEVEL, k, K_DECODED_BOXES), boxes));
                anchors += level.height * level.width;
            }

            SA_TRY_ASSIGN(const ValueID table,
                          trace_logit_table(builder, published, facts, batch, anchors));
            SA_TRY_ASSIGN(const BestClass best, trace_best_class(builder, table));
            SA_TRY_ASSIGN(const ValueID ranked,
                          builder.reshape(best.logit, Shape{batch, anchors}));
            SA_TRY_ASSIGN(const ValueID rows,
                          builder.top_rows(ranked, std::min(Detect::K_MAX_DETECTIONS, anchors)));
            SA_TRY_ASSIGN(const ValueID scores, builder.gather_rows(table, rows));
            SA_TRY(decoded.add(std::string(K_DECODED_ROWS), rows));
            SA_TRY(decoded.add(std::string(K_DECODED_SCORES), scores));
            return std::move(decoded);
        }
    } // namespace

    FreeOutputStage::FreeOutputStage(const Shape& input) noexcept : input_(input)
    {

    }

    Result<NN::ModelOutputs> FreeOutputStage::trace(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& published) const noexcept
    {
        SA_TRY_ASSIGN(const std::vector<Train::OutputShape> shapes,
                      Train::list_output_shapes(builder.graph(), published));
        SA_TRY_ASSIGN(const Training::FreeModelFacts facts,
                      Training::derive_free_model_facts(input_, shapes));

        const std::int64_t batch = shapes.front().shape[0];
        return facts.has_one_to_one ? trace_top_rows(builder, published, facts, batch)
                                    : trace_best_classes(builder, published, facts, batch);
    }

} // namespace SushiAI::Vision::Inference::Detail
