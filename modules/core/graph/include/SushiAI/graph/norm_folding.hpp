/**************************************************************************/
/* norm_folding.hpp                                                       */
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
 * @file norm_folding.hpp
 * @brief Declares the pass that folds batch normalisations into the convolutions before them.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/state_id.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names the state of one convolution and the normalisation folded into it. */
        struct NormFold
        {
            /** @brief Names the filters, which the fold scales per output channel. */
            StateID weight = K_NO_STATE;

            /** @brief Names gamma, which the fold reads. */
            StateID scale = K_NO_STATE;

            /** @brief Names beta, which the fold turns into the convolution's bias. */
            StateID shift = K_NO_STATE;

            /** @brief Names the running mean, which the fold reads. */
            StateID mean = K_NO_STATE;

            /** @brief Names the running variance, which the fold reads. */
            StateID variance = K_NO_STATE;

            /** @brief Holds the constant added to the variance before its square root. */
            double epsilon = 0.0;
        };

        /**
         * @brief Rewrites each convolution whose only reader is a normalisation over running
         *        statistics into the convolution with the shift as its bias, when all five tensors
         *        of the pair are state leaves.
         * @param observed The values something outside the graph reads; they stay written.
         * @return The folds, in graph order; the graph gives the normalised values once each is
         *         applied to the state.
         */
        [[nodiscard]] std::vector<NormFold> fold_batch_norms(
            Graph& graph, SushiRuntime::span<const ValueID> observed) noexcept;

    } // namespace Graph
} // namespace SushiAI
