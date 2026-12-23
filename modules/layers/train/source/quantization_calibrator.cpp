/**************************************************************************/
/* quantization_calibrator.cpp                                            */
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
 * @file quantization_calibrator.cpp
 * @brief Runs the observing step of a calibration and fits the scales.
 * @author Mustafa Garip
 */

#include <SushiAI/train/quantization_calibrator.hpp>

#include <string>
#include <utility>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/nn/fake_quant_adapter.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Train
    {
        QuantizationCalibrator::QuantizationCalibrator(ExecutionBackend& backend,
                                                       NN::ModelState& state,
                                                       const CalibrationOptions& options)
            noexcept
            : state_(&state), options_(options), pool_(backend.engine())
        {

        }

        QuantizationCalibrator::~QuantizationCalibrator() = default;

        Result<std::unique_ptr<QuantizationCalibrator>> QuantizationCalibrator::make(
            ExecutionBackend& backend, NN::ModelGraph& model, NN::ModelState& state,
            const Shape& batch_shape, DType dtype, const CalibrationOptions& options) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::unique_ptr<QuantizationCalibrator>>
            {
                std::unique_ptr<QuantizationCalibrator> calibrator(
                    new QuantizationCalibrator(backend, state, options));
                SA_TRY(calibrator->build(backend, model, batch_shape, dtype));
                return Result<std::unique_ptr<QuantizationCalibrator>>(std::move(calibrator));
            });
        }

        Status QuantizationCalibrator::build(ExecutionBackend& backend, NN::ModelGraph& model,
                                             const Shape& batch_shape, DType dtype) noexcept
        {
            GraphOptions options;
            options.dtype = dtype;
            SA_TRY_ASSIGN(const TracedStep traced,
                          build_calibration_graph(model, batch_shape, ports_, options));
            SA_FAIL_IF(ports_.empty(), StatusCode::InvalidDescription,
                       "the model holds no fake quantised layer to calibrate");

            for (const NN::QuantizedPort& port : ports_)
            {
                Graph::StateID weight = Graph::K_NO_STATE;
                for (const NN::StateEntry& entry : state_->entries())
                {
                    if (traced.graph.state_leaf(entry.state) == port.weight)
                        weight = entry.state;
                }
                SA_FAIL_IF(weight == Graph::K_NO_STATE, StatusCode::InvalidDescription,
                           "a quantised weight is not part of the model state");
                weights_.push_back(weight);
            }
            histograms_.resize(ports_.size());

            SA_TRY_ASSIGN(step_, EvaluationStep::make(backend, traced, *state_, pool_));
            return Status();
        }

        Status QuantizationCalibrator::observe(const Data::Batch& batch) noexcept
        {
            SA_TRY(step_->run_batch(batch));
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                for (std::size_t i = 0; i < ports_.size(); ++i)
                {
                    if (ports_[i].adapter->options().activation_bits == 0)
                        continue;
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const read,
                                  step_->metric_value("port" + std::to_string(i)));
                    SA_TRY_ASSIGN(const std::vector<double> values, read_reals(*read));
                    histograms_[i].add(values);
                }

                return Status();
            });
        }

        Status QuantizationCalibrator::fit() noexcept
        {
            for (std::size_t i = 0; i < ports_.size(); ++i)
            {
                ValueRange range;
                if (ports_[i].adapter->options().activation_bits != 0)
                {
                    SA_FAIL_IF(histograms_[i].count() == 0, StatusCode::InvalidDescription,
                               "observe at least one batch before fitting the input scales");
                    range = histograms_[i].range(options_.method, options_.percentile);
                }
                SA_TRY(ports_[i].adapter->fit_scales(*state_, weights_[i], range.low,
                                                     range.high));
            }

            return Status();
        }

        std::size_t QuantizationCalibrator::layer_count() const noexcept
        {
            return ports_.size();
        }

        Result<bool> QuantizationCalibrator::fitted() const noexcept
        {
            for (const NN::QuantizedPort& port : ports_)
            {
                SA_TRY_ASSIGN(const bool scales, port.adapter->fitted(*state_));
                if (!scales)
                    return false;
            }

            return true;
        }

    } // namespace Train
} // namespace SushiAI
