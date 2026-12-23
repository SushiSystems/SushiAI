/**************************************************************************/
/* contrastive_logits.hpp                                                 */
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
 * @file contrastive_logits.hpp
 * @brief Declares the similarity matrices a contrastive loss reads and which rows pair.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_output.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Which rows of the two embeddings are each other's positive. */
        enum class ContrastivePairing : std::uint8_t
        {
            Diagonal, /**< @brief Row i of one output pairs row i of the other. */
            Adjacent  /**< @brief Rows 2i and 2i+1 of one output are two views of a sample. */
        };

        /** @brief Names what the similarity is built from. */
        struct ContrastiveSources
        {
            ObjectiveOutput anchor;  /**< @brief The [N, D] embeddings. */
            ObjectiveOutput partner; /**< @brief The other [N, D] ones; Diagonal only. */
            ObjectiveOutput scale;   /**< @brief Named: a [N, 1] scale, one value per step. */
            ObjectiveOutput bias;    /**< @brief Named: a [N, 1] bias, one value per step. */
            double temperature = 0.07; /**< @brief Divides the cosines while scale is unnamed. */
            double constant_bias = 0.0; /**< @brief Added while bias is unnamed. */
            ContrastivePairing pairing = ContrastivePairing::Diagonal; /**< @brief Pairing. */
        };

        /** @brief Holds the logits of both directions of a step. */
        struct ContrastiveMatrices
        {
            Graph::ValueID forward = Graph::K_NO_VALUE;  /**< @brief [N, N], anchor rows. */
            Graph::ValueID backward = Graph::K_NO_VALUE; /**< @brief [N, N], partner rows. */
        };

        /** @brief Emits the scaled cosine similarities of a step and feeds its pair matrices. */
        class ContrastiveLogits final
        {
            public:
                /** @brief Takes @p batch rows and sources check() passed. */
                ContrastiveLogits(std::int64_t batch, ContrastiveSources sources) noexcept;

                /**
                 * @brief Returns InvalidDescription for a batch or sources no step can use.
                 * @return Refused: fewer than 2 rows, an odd batch or a named partner under
                 *         Adjacent, an unnamed partner under Diagonal, a temperature not above 0.
                 */
                [[nodiscard]] static Status check(std::int64_t batch,
                                                  const ContrastiveSources& sources) noexcept;

                /** @brief Declares "pair_positives" and "pair_excluded", [N, N]. */
                void declare(const Graph::GraphBuilder& builder, ObjectiveLeaves& leaves) const;

                /** @brief Emits the logits of both directions from the model's outputs. */
                [[nodiscard]] Result<ContrastiveMatrices> emit(
                    const Graph::GraphBuilder& builder,
                    const NN::ModelOutputs& outputs) const;

                /** @brief Writes 1 at each positive pair, and at each pair left out. */
                [[nodiscard]] Status feed(const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const;

                /** @brief Returns the column of the positive of @p row. */
                [[nodiscard]] std::int64_t partner_of(std::int64_t row) const noexcept;

                /** @brief Returns whether @p row and @p column are left out of the loss. */
                [[nodiscard]] bool is_excluded(std::int64_t row,
                                               std::int64_t column) const noexcept;

                /** @brief Returns N. */
                [[nodiscard]] std::int64_t rows() const noexcept { return batch_; }

            private:
                /** @brief Emits the unit rows of the [N, D] output @p selected. */
                [[nodiscard]] Result<Graph::ValueID> emit_unit_rows(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    const ObjectiveOutput& selected) const;

                /** @brief Emits the [N] column a named [N, 1] output holds. */
                [[nodiscard]] Result<Graph::ValueID> emit_column(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    const ObjectiveOutput& selected) const;

                /** @brief Emits s * left @ right^T + bias. */
                [[nodiscard]] Result<Graph::ValueID> emit_direction(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    Graph::ValueID left, Graph::ValueID right) const;

                std::int64_t batch_;

                ContrastiveSources sources_;
        };

    } // namespace Train
} // namespace SushiAI
