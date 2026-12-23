/**************************************************************************/
/* quantization_setup.cpp                                                 */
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
 * @file quantization_setup.cpp
 * @brief Attaches a run's fake quantisation and calibrates the scales it starts from.
 * @author Mustafa Garip
 */

#include "quantization_setup.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/quantization_calibrator.hpp>
#include <SushiAI/train/quantization_plan.hpp>
#include <SushiAI/train/steps.hpp>

#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Reads the block of @p spec. */
            [[nodiscard]] Result<Train::QuantizationPlan> read_plan(const Config::TrainSpec& spec)
            {
                return Train::read_quantization_plan(spec.quantization,
                                                     "the quantization block");
            }

            /** @brief Returns the calibrator of @p source, as @p plan states. */
            [[nodiscard]] Result<std::unique_ptr<Train::QuantizationCalibrator>> make_calibrator(
                ExecutionBackend& backend, const Train::QuantizationPlan& plan,
                const CalibrationSource& source)
            {
                return Train::QuantizationCalibrator::make(backend, source.model, source.state,
                                                           source.batch, source.input_dtype,
                                                           plan.calibration);
            }

            /** @brief Observes the planned batches of @p dataset and fits every scale. */
            [[nodiscard]] Result<CalibratedScales> observe_and_fit(
                Train::QuantizationCalibrator& calibrator, const Data::Dataset& dataset,
                std::int64_t batches)
            {
                Data::Batch batch;
                Data::begin_run(dataset, 1);
                Data::begin_epoch(dataset, 0);
                const std::size_t count = std::min<std::size_t>(
                    static_cast<std::size_t>(batches), dataset.batch_count());
                for (std::size_t b = 0; b < count; ++b)
                {
                    SA_TRY(dataset.read(b, batch));
                    SA_TRY(calibrator.observe(batch));
                }

                SA_TRY(calibrator.fit());
                return CalibratedScales{calibrator.layer_count(), count};
            }
        } // namespace

        Status attach_stated_quantization(NN::ModelGraph& model,
                                          const Config::TrainSpec& spec) noexcept
        {
            if (spec.quantization.is_null())
                return Status();

            SA_TRY_ASSIGN(const Train::QuantizationPlan plan, read_plan(spec));
            return Train::attach_quantization(model, plan);
        }

        Status fit_unfitted_scales(ExecutionBackend& backend, const Config::TrainSpec& spec,
                                   TrainingSetup& setup) noexcept
        {
            if (spec.quantization.is_null())
                return Status();

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                SA_TRY_ASSIGN(const Train::QuantizationPlan plan, read_plan(spec));
                SA_TRY_ASSIGN(const Shape batch,
                              Train::batch_shape(setup.given().batch,
                                                 setup.given().input_sample));
                const CalibrationSource source{setup.model(), setup.state(), setup.dataset(),
                                               batch, setup.input_dtype()};
                SA_TRY_ASSIGN(const std::unique_ptr<Train::QuantizationCalibrator> calibrator,
                              make_calibrator(backend, plan, source));
                SA_TRY_ASSIGN(const bool fitted, calibrator->fitted());
                if (fitted)
                    return Status();

                SA_TRY_ASSIGN(const CalibratedScales counts,
                              observe_and_fit(*calibrator, source.dataset,
                                              plan.calibration.batches));
                static_cast<void>(counts);
                return Status();
            });
        }

        Result<CalibratedScales> calibrate_scales(ExecutionBackend& backend,
                                                  const Config::TrainSpec& spec,
                                                  const CalibrationSource& source) noexcept
        {
            SA_FAIL_IF(spec.quantization.is_null(), StatusCode::InvalidDescription,
                       "the training file states no \"quantization\" block");

            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<CalibratedScales>
            {
                SA_TRY_ASSIGN(const Train::QuantizationPlan plan, read_plan(spec));
                SA_TRY_ASSIGN(const std::unique_ptr<Train::QuantizationCalibrator> calibrator,
                              make_calibrator(backend, plan, source));
                return observe_and_fit(*calibrator, source.dataset, plan.calibration.batches);
            });
        }

        Result<InferenceHooks> quantized_inference_hooks(
            const std::filesystem::path& training) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<InferenceHooks>
            {
                SA_TRY_ASSIGN(const Config::TrainSpec spec, Config::load_train(training));
                SA_FAIL_IF(spec.quantization.is_null(), StatusCode::InvalidDescription,
                           "'{}' states no \"quantization\" block", training.string());

                InferenceHooks hooks;
                hooks.prepare_model = [spec](NN::ModelGraph& model)
                {
                    return attach_stated_quantization(model, spec);
                };
                hooks.check_state = [](NN::ModelGraph& model, NN::ModelState& state)
                {
                    return Train::check_quantization_fitted(model, state);
                };
                return std::move(hooks);
            });
        }
    } // namespace Apps
} // namespace SushiAI
