/**************************************************************************/
/* quantization_plan.hpp                                                  */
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
 * @file quantization_plan.hpp
 * @brief Declares the "quantization" block of a training file and its attachment.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/fake_quant_options.hpp>
#include <SushiAI/train/value_histogram.hpp>

namespace SushiAI
{
    namespace NN
    {
        class ModelGraph;
        class ModelState;
    } // namespace NN

    namespace Train
    {
        /** @brief How a calibration reads the activations. */
        struct CalibrationOptions
        {
            RangeMethod method = RangeMethod::MinMax; /**< @brief The range it takes. */
            double percentile = 99.99;                /**< @brief Kept share, in percent. */
            std::int64_t batches = 8;                 /**< @brief Batches it observes. */
        };

        /** @brief What the "quantization" block of a training file states. */
        struct QuantizationPlan
        {
            NN::FakeQuantOptions options;           /**< @brief The grids. */
            std::vector<std::string> targets{"*"}; /**< @brief Whole-name layer patterns. */
            CalibrationOptions calibration;         /**< @brief How scales are first fitted. */
        };

        /**
         * @brief Reads the "quantization" block, every key of which is optional.
         * @return InvalidDescription for a key, a number or a pattern it cannot use.
         */
        [[nodiscard]] Result<QuantizationPlan> read_quantization_plan(
            const Config::Value& section, std::string_view context) noexcept;

        /**
         * @brief Attaches a fake quantisation to every layer of @p model a target names.
         * @return InvalidDescription for a target that names no layer with a weight, or a layer
         *         that already holds a weight adapter.
         */
        [[nodiscard]] Status attach_quantization(NN::ModelGraph& model,
                                                 const QuantizationPlan& plan) noexcept;

        /**
         * @brief Checks that every fake quantised layer of @p model has fitted scales.
         * @param model Traced, so its scales are declared.
         * @return InvalidDescription naming the first layer with a scale of 0 in @p state.
         */
        [[nodiscard]] Status check_quantization_fitted(NN::ModelGraph& model,
                                                       NN::ModelState& state) noexcept;

    } // namespace Train
} // namespace SushiAI
