/**************************************************************************/
/* quantization_setup.hpp                                                 */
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
 * @file quantization_setup.hpp
 * @brief Declares how a run attaches fake quantisation and fits its first scales.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <filesystem>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/shape/shape.hpp>

#include "inference_preparation.hpp"

namespace SushiAI
{
    namespace Data
    {
        class Dataset;
    } // namespace Data

    namespace Apps
    {
        class TrainingSetup;

        /** @brief Names what a calibration reads: a model with its state, and data to observe. */
        struct CalibrationSource
        {
            NN::ModelGraph& model;        /**< Holds the fake quantised layers. */
            NN::ModelState& state;        /**< Takes the fitted scales. */
            const Data::Dataset& dataset; /**< Supplies the observed batches. */
            Shape batch;                  /**< The traced input shape, rows first. */
            DType input_dtype;            /**< The dtype the model reads. */
        };

        /** @brief Names what a calibration fitted. */
        struct CalibratedScales
        {
            std::size_t layers = 0;  /**< @brief The fake quantised layers. */
            std::size_t batches = 0; /**< @brief The batches observed. */
        };

        /**
         * @brief Attaches the fake quantisation the "quantization" block of @p spec states, if
         *        it has one.
         */
        [[nodiscard]] Status attach_stated_quantization(NN::ModelGraph& model,
                                                        const Config::TrainSpec& spec) noexcept;

        /**
         * @brief Fits the scales of a quantised run from the first training batches, unless the
         *        loaded state already holds them all.
         * @return Success, at once for a run without "quantization", or the failure of a batch
         *         or of the calibration.
         */
        [[nodiscard]] Status fit_unfitted_scales(ExecutionBackend& backend,
                                                 const Config::TrainSpec& spec,
                                                 TrainingSetup& setup) noexcept;

        /**
         * @brief Fits every scale from the first training batches, fitted ones included.
         * @return The counts, or InvalidDescription for a run without "quantization", or the
         *         failure of a batch or of the calibration.
         */
        [[nodiscard]] Result<CalibratedScales> calibrate_scales(
            ExecutionBackend& backend, const Config::TrainSpec& spec,
            const CalibrationSource& source) noexcept;

        /**
         * @brief Returns the hooks with which an inference run rounds weights and activations
         *        as the "quantization" block of the file @p training states.
         * @return InvalidDescription for a file without the block, or one that does not load.
         */
        [[nodiscard]] Result<InferenceHooks> quantized_inference_hooks(
            const std::filesystem::path& training) noexcept;

    } // namespace Apps
} // namespace SushiAI
