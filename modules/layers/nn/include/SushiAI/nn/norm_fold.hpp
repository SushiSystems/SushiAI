/**************************************************************************/
/* norm_fold.hpp                                                          */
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
 * @file norm_fold.hpp
 * @brief Declares the folding of an evaluation batch normalisation into its convolution.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/state_id.hpp>

namespace SushiAI
{
    namespace NN
    {
        struct BatchNorm2d;
        struct Conv2d;
        class ModelState;
        class Trace;

        /** @brief Names the state of one convolution and the normalisation folded into it. */
        struct NormFold
        {
            /** @brief Names the filters, which the fold scales per output channel. */
            Graph::StateID weight = Graph::K_NO_STATE;

            /** @brief Names gamma, which the fold reads. */
            Graph::StateID scale = Graph::K_NO_STATE;

            /** @brief Names beta, which the fold turns into the convolution's bias. */
            Graph::StateID shift = Graph::K_NO_STATE;

            /** @brief Names the running mean, which the fold reads. */
            Graph::StateID mean = Graph::K_NO_STATE;

            /** @brief Names the running variance, which the fold reads. */
            Graph::StateID variance = Graph::K_NO_STATE;

            /** @brief Holds the constant added to the variance before its square root. */
            double epsilon = 0.0;
        };

        /** @brief Collects the folds one evaluation trace emitted, one per set of filters. */
        class NormFoldList final
        {
            public:
                /** @brief Appends @p fold unless its filters are listed already. */
                void add(const NormFold& fold);

                /**
                 * @brief Returns every fold, in the order it was added.
                 * @return A view that the next add() invalidates.
                 */
                [[nodiscard]] SushiRuntime::span<const NormFold> folds() const noexcept;

            private:
                /** @brief Holds the folds in the order they were added. */
                std::vector<NormFold> folds_;
        };

        /**
         * @brief Tells whether @p trace folds a normalisation into @p convolution.
         * @return True for a dense, bias-free, unadapted convolution in a trace that collects folds.
         */
        [[nodiscard]] bool folds_into(const Conv2d& convolution, const Trace& trace) noexcept;

        /**
         * @brief Traces @p convolution with the shift of @p norm as its bias and records the fold.
         * @pre folds_into(convolution, trace).
         * @return The normalised value's id once apply_norm_folds() has run, or @p x after
         *         trace.fail().
         */
        Graph::ValueID trace_folded(Conv2d& convolution, BatchNorm2d& norm, const Trace& trace,
                                    Graph::ValueID x) noexcept;

        /**
         * @brief Rewrites the filters and the shift of every fold in @p state.
         * @pre @p state holds the loaded weights, and no fold has been applied to it before.
         * @return Success, or the failure of reading or writing a tensor.
         */
        [[nodiscard]] Status apply_norm_folds(ModelState& state,
                                              SushiRuntime::span<const NormFold> folds) noexcept;

    } // namespace NN
} // namespace SushiAI
