/**************************************************************************/
/* free_class_loss.cpp                                                    */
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
 * @file free_class_loss.cpp
 * @brief Implements the sum of the class terms a FreeClassLoss emits.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_class_loss.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/dense_losses.hpp>

namespace SushiAI::Vision::Training
{
    Graph::Traced FreeClassLoss::emit_sum(const Graph::GraphBuilder& builder,
                                          const Graph::Graph& graph, Graph::ValueID logits,
                                          Graph::ValueID target_scores, Graph::ValueID quality,
                                          Graph::ValueID weights) const noexcept
    {
        SA_TRY_ASSIGN(Graph::ValueID terms, emit(builder, graph, logits, target_scores, quality));
        if (weights != Graph::K_NO_VALUE)
        {
            SA_TRY_ASSIGN(terms, builder.mul(terms, weights));
        }
        return Train::emit_sum_of_elements(builder, graph, terms);
    }
} // namespace SushiAI::Vision::Training
