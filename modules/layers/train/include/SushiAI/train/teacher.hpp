/**************************************************************************/
/* teacher.hpp                                                            */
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
 * @file teacher.hpp
 * @brief Declares what fills the batch roles a model learns from.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Computes, from the inputs of a batch, the targets another model learns from. */
        class Teacher
        {
            public:
                virtual ~Teacher() = default;

                /** @brief Lists each role fill() writes, with the shape of one sample of it. */
                [[nodiscard]] virtual const std::vector<Data::TargetDescription>& targets()
                    const noexcept = 0;

                /**
                 * @brief Writes every role of targets() for @p inputs into @p batch_targets.
                 * @param batch_targets Holds one [N, sample...] tensor for each role.
                 * @return Success, or the failure of the run or of a copy.
                 */
                [[nodiscard]] virtual Status fill(
                    const SushiBLAS::Tensor& inputs,
                    std::vector<Data::BatchTarget>& batch_targets) noexcept = 0;
        };
    } // namespace Train
} // namespace SushiAI
