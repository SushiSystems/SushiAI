/**************************************************************************/
/* image_batch.hpp                                                        */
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
 * @file image_batch.hpp
 * @brief Declares a batch of small one-channel images for the transform tests.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI::DataTest
{
    /** @brief Holds the rows of an image batch. */
    inline constexpr std::int64_t K_IMAGE_ROWS = 3;

    /** @brief Holds the pixels of one [4, 4, 1] image. */
    inline constexpr std::int64_t K_PIXELS = 16;

    /** @brief Returns the input of the image batches. */
    inline Data::InputDescription small_images()
    {
        return Data::InputDescription{Shape{4, 4, 1}, DType::Float32};
    }

    /** @brief Returns a class of 2 per image, the role of the image batches. */
    inline std::vector<Data::TargetDescription> image_labels()
    {
        return {Data::TargetDescription{std::string(Data::K_ROLE_LABELS), Shape{}, DType::Int32,
                                        2}};
    }

    /** @brief Returns a batch of ones whose row r has label r % 2. */
    inline Data::Batch ones_batch(SushiBLAS::Engine& engine)
    {
        Data::Batch batch = SushiAI::Test::require_value(
            Data::allocate_batch(engine, K_IMAGE_ROWS, small_images(), image_labels()));
        float* const inputs = batch.inputs.data_as<float>();
        std::fill(inputs, inputs + K_IMAGE_ROWS * K_PIXELS, 1.0f);
        std::int32_t* const labels = batch.targets[0].values.data_as<std::int32_t>();
        for (std::int64_t row = 0; row < K_IMAGE_ROWS; ++row)
            labels[row] = static_cast<std::int32_t>(row % 2);

        return batch;
    }
} // namespace SushiAI::DataTest
