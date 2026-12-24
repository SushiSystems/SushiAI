/**************************************************************************/
/* free_bias_init.cpp                                                     */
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
 * @file free_bias_init.cpp
 * @brief Implements the stride-derived start of an anchor-free head's last biases.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_bias_init.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/vision/detect/free/head_contract.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the box sides each position predicts a distribution for. */
        constexpr std::int64_t K_BOX_SIDES = 4;

        /** @brief Names the biases a caller narrows the write to; empty writes every one. */
        using Only = SushiRuntime::span<const std::string>;

        /** @brief Holds one validated write: a bias tensor and the value it starts from. */
        struct BiasWrite
        {
            SushiBLAS::Tensor* tensor; /**< The bias, float32 of the expected channels. */
            float value;               /**< The value every element is set to. */
        };

        /** @brief Returns "<prefix>.<branch>.<level>.<last conv>.bias", or without a prefix. */
        std::string bias_name(std::string_view prefix, std::string_view branch, std::size_t level)
        {
            std::string name;
            if (!prefix.empty())
                name.append(prefix).append(".");
            name.append(branch).append(".").append(std::to_string(level)).append(".");
            name.append(std::to_string(Detect::Free::K_DETECT_LAST_CONV_INDEX)).append(".bias");
            return name;
        }

        /** @brief Checks entry @p name of @p state and records the write of @p value. */
        Status plan_write(NN::ModelState& state, const std::string& name, std::int64_t channels,
                          double value, Only only, std::vector<BiasWrite>& writes)
        {
            if (!only.empty() && !Optim::matches_any_pattern(only, name))
                return Status();

            const Result<SushiBLAS::Tensor*> found = state.tensor(name);
            SA_FAIL_IF(!found.has_value(), StatusCode::InvalidDescription,
                       "the model state has no entry '{}', which the detect head's last "
                       "convolution declares", name);
            SushiBLAS::Tensor* const tensor = found.value();

            SA_FAIL_IF(tensor->dtype != SushiBLAS::Core::DataType::Float32,
                       StatusCode::InvalidDescription, "'{}' is not float32", name);
            const Shape actual = shape_of(*tensor);
            SA_FAIL_IF(actual != Shape{channels}, StatusCode::InvalidDescription,
                       "'{}' is {}, but the traced outputs give [{}]", name, actual.to_string(),
                       channels);
            SA_FAIL_IF(tensor->data_or_null() == nullptr, StatusCode::InvalidDescription,
                       "'{}' has no storage to receive its start", name);

            writes.push_back(BiasWrite{tensor, static_cast<float>(value)});
            return Status();
        }

        /** @brief Records the box and class writes of one copy's branches at @p level. */
        Status plan_copy(NN::ModelState& state, const FreeModelFacts& facts,
                         std::string_view prefix, std::string_view box_branch,
                         std::string_view class_branch, std::size_t level, Only only,
                         std::vector<BiasWrite>& writes)
        {
            SA_TRY(plan_write(state, bias_name(prefix, box_branch, level),
                              K_BOX_SIDES * facts.reg_max, Detect::Free::K_DETECT_BOX_BIAS, only,
                              writes));
            return plan_write(state, bias_name(prefix, class_branch, level), facts.classes,
                              free_class_bias(facts.classes, facts.levels[level].stride), only,
                              writes);
        }
    } // namespace

    double free_class_bias(std::int64_t classes, std::int64_t stride) noexcept
    {
        return Detect::Free::detect_class_bias(classes, static_cast<double>(stride));
    }

    Status initialize_free_biases(const FreeModelFacts& facts, std::string_view head_prefix,
                                  NN::ModelState& state, Only only) noexcept
    {
        std::vector<BiasWrite> writes;
        for (std::size_t level = 0; level < facts.levels.size(); ++level)
        {
            SA_TRY(plan_copy(state, facts, head_prefix, Detect::Free::K_DETECT_BOX_BRANCH,
                             Detect::Free::K_DETECT_CLASS_BRANCH, level, only, writes));
            if (facts.has_one_to_one)
            {
                SA_TRY(plan_copy(state, facts, head_prefix,
                                 Detect::Free::K_DETECT_ONE_TO_ONE_BOX_BRANCH,
                                 Detect::Free::K_DETECT_ONE_TO_ONE_CLASS_BRANCH, level, only,
                                 writes));
            }
        }

        // Every entry was checked above, so only a failed copy stops the writes below partway.
        for (const BiasWrite& write : writes)
        {
            SA_TRY_ASSIGN(const std::vector<float> data,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&write]()
            {
                return std::vector<float>(static_cast<std::size_t>(write.tensor->num_elements),
                                          write.value);
            }));
            SA_TRY(write_elements(*write.tensor, data));
        }
        return Status();
    }

} // namespace SushiAI::Vision::Training
