/**************************************************************************/
/* held_dataset.hpp                                                       */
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
 * @file held_dataset.hpp
 * @brief Declares the small labelled dataset the sampling and mixing tests read.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/batch_allocator.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI::DataTest
{
    /** @brief Holds the rows of every batch below. */
    inline constexpr std::int64_t K_HELD_ROWS = 4;

    /** @brief Returns the input of the held datasets: two float32 values per sample. */
    inline Data::InputDescription two_floats()
    {
        return Data::InputDescription{Shape{2}, DType::Float32};
    }

    /** @brief Returns the role of the held datasets: a class of 2 per sample. */
    inline std::vector<Data::TargetDescription> two_classes()
    {
        return {Data::TargetDescription{std::string(Data::K_ROLE_LABELS), Shape{}, DType::Int32,
                                        2}};
    }

    /**
     * @brief Returns one batch whose row r holds inputs of @p base + r and label r % 2.
     */
    inline Data::Batch held_batch(SushiBLAS::Engine& engine, float base)
    {
        Data::Batch batch = SushiAI::Test::require_value(
            Data::allocate_batch(engine, K_HELD_ROWS, two_floats(), two_classes()));
        float* const inputs = batch.inputs.data_as<float>();
        std::int32_t* const labels = batch.targets[0].values.data_as<std::int32_t>();
        for (std::int64_t row = 0; row < K_HELD_ROWS; ++row)
        {
            inputs[2 * row] = base + static_cast<float>(row);
            inputs[2 * row + 1] = base + static_cast<float>(row);
            labels[row] = static_cast<std::int32_t>(row % 2);
        }
        return batch;
    }

    /** @brief Returns a dataset of @p batches batches from held_batch() at @p base. */
    inline std::unique_ptr<Data::Dataset> held_dataset(SushiBLAS::Engine& engine, int batches,
                                                       float base)
    {
        std::vector<Data::Batch> held;
        for (int b = 0; b < batches; ++b)
            held.push_back(held_batch(engine, base));
        return std::make_unique<Data::MaterialisedDataset>(std::move(held), K_HELD_ROWS,
                                                           two_floats(), two_classes(), "held");
    }
} // namespace SushiAI::DataTest
