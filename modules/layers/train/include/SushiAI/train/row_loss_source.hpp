/**************************************************************************/
/* row_loss_source.hpp                                                    */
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
 * @file row_loss_source.hpp
 * @brief Declares the objectives whose loss is known row by row, which a miner reads.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/loss_trace.hpp>

namespace SushiAI
{
    namespace Train
    {
        class ObjectiveLeaves;

        /** @brief Holds the loss of each row of one step, before any mean over the rows. */
        struct RowLosses
        {
            Graph::ValueID values = Graph::K_NO_VALUE; /**< A [rows] value of losses, at least 0. */

            /** @brief A [rows] value of each row's weight; K_NO_VALUE weighs every row 1. */
            Graph::ValueID weights = Graph::K_NO_VALUE;

            LossTrace kept; /**< What the source's declare_metric_values() reads. */
        };

        /** @brief Emits the loss of each row of an objective; a row is a sample or a pixel. */
        class RowLossSource
        {
            public:
                virtual ~RowLossSource() = default;

                /**
                 * @brief Emits each row's loss and weight; their weighted mean is the
                 *        objective's loss, except that sample weights divide by the row count.
                 * @return The rows, or the refusal Objective::loss() would give.
                 */
                [[nodiscard]] virtual Result<RowLosses> row_losses(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const = 0;
        };

    } // namespace Train
} // namespace SushiAI
