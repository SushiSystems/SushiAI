/**************************************************************************/
/* pair_losses.hpp                                                        */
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
 * @file pair_losses.hpp
 * @brief Declares the losses of a matrix of pair logits: InfoNCE and SigLIP.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/train/contrastive_logits.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Emits the scalar loss of the logits against @p positives, leaving out
         *        @p excluded.
         */
        using PairLoss = Result<Graph::ValueID> (*)(const Graph::GraphBuilder& builder,
                                                    const ContrastiveMatrices& logits,
                                                    Graph::ValueID positives,
                                                    Graph::ValueID excluded) noexcept;

        /** @brief Emits the mean of the cross entropy of both directions, over the rows. */
        [[nodiscard]] Result<Graph::ValueID> emit_info_nce(
            const Graph::GraphBuilder& builder, const ContrastiveMatrices& logits,
            Graph::ValueID positives, Graph::ValueID excluded) noexcept;

        /** @brief Emits the pairwise sigmoid loss of the forward logits, summed, over N. */
        [[nodiscard]] Result<Graph::ValueID> emit_sig_lip(
            const Graph::GraphBuilder& builder, const ContrastiveMatrices& logits,
            Graph::ValueID positives, Graph::ValueID excluded) noexcept;

    } // namespace Train
} // namespace SushiAI
