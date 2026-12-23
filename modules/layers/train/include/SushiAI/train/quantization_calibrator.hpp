/**************************************************************************/
/* quantization_calibrator.hpp                                            */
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
 * @file quantization_calibrator.hpp
 * @brief Declares the calibration that fits the scales of fake quantised layers.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/state_id.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/quantized_port.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/quantization_plan.hpp>
#include <SushiAI/train/value_histogram.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Data
    {
        struct Batch;
    } // namespace Data

    namespace NN
    {
        class ModelGraph;
        class ModelState;
    } // namespace NN

    namespace Train
    {
        class EvaluationStep;

        /**
         * @class QuantizationCalibrator
         * @brief Observes what each fake quantised layer reads and writes its scales.
         *
         * The observing graph runs the float operators, so the statistics are those of the
         * unquantised model.
         */
        class QuantizationCalibrator final
        {
            public:
                /**
                 * @brief Compiles the observing step of @p model over batches of @p batch_shape.
                 * @param model Holds its fake quantisations; must outlive the calibrator, as
                 *        must @p backend and @p state.
                 * @return InvalidDescription for a model with no quantised layer, or the failure
                 *         of the trace or of the compile.
                 */
                [[nodiscard]] static Result<std::unique_ptr<QuantizationCalibrator>> make(
                    ExecutionBackend& backend, NN::ModelGraph& model, NN::ModelState& state,
                    const Shape& batch_shape, DType dtype,
                    const CalibrationOptions& options) noexcept;

                QuantizationCalibrator(const QuantizationCalibrator&) = delete;
                QuantizationCalibrator& operator=(const QuantizationCalibrator&) = delete;
                ~QuantizationCalibrator();

                /** @brief Runs one batch and counts what each quantised layer reads. */
                [[nodiscard]] Status observe(const Data::Batch& batch) noexcept;

                /**
                 * @brief Writes every scale into the state.
                 * @return InvalidDescription when a layer quantises its input and no batch was
                 *         observed.
                 */
                [[nodiscard]] Status fit() noexcept;

                /** @brief Reports whether every scale of the state is non-zero. */
                [[nodiscard]] Result<bool> fitted() const noexcept;

                /** @brief Returns how many fake quantised layers it fits. */
                [[nodiscard]] std::size_t layer_count() const noexcept;

            private:
                QuantizationCalibrator(ExecutionBackend& backend, NN::ModelState& state,
                                       const CalibrationOptions& options) noexcept;

                /** @brief Traces @p model, compiles the step and finds each weight's state. */
                [[nodiscard]] Status build(ExecutionBackend& backend, NN::ModelGraph& model,
                                           const Shape& batch_shape, DType dtype) noexcept;

                NN::ModelState* state_;
                CalibrationOptions options_;
                Graph::TensorPool pool_;
                NN::QuantizedPortList ports_;
                std::vector<Graph::StateID> weights_;
                std::vector<ValueHistogram> histograms_;
                std::unique_ptr<EvaluationStep> step_;
        };

    } // namespace Train
} // namespace SushiAI
