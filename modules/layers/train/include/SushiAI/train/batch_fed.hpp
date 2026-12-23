/**************************************************************************/
/* batch_fed.hpp                                                          */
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
 * @file batch_fed.hpp
 * @brief Declares BatchFed, an objective whose leaves a batch alone fills.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Data
    {
        struct Batch;
    } // namespace Data

    namespace Graph
    {
        class TensorPool;
    } // namespace Graph

    namespace Train
    {
        class ObjectiveLeaves;

        /**
         * @class BatchFed
         * @brief An Objective implements it when its targets need no step of their own.
         */
        class BatchFed
        {
            public:
                virtual ~BatchFed() = default;

                /**
                 * @brief Writes the leaves declare() recorded from the roles of @p batch.
                 * @param leaves The leaves the objective declared.
                 * @param pool Holds the tensor of every leaf; no recorded task reads them.
                 * @return Success, or the refusal of a role or a value.
                 */
                [[nodiscard]] virtual Status feed(const Data::Batch& batch,
                                                  const ObjectiveLeaves& leaves,
                                                  Graph::TensorPool& pool) const = 0;
        };
    } // namespace Train
} // namespace SushiAI
