/**************************************************************************/
/* step_views.cpp                                                         */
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
 * @file step_views.cpp
 * @brief Implements the view detector and scorer over a compiled step.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include <SushiAI/vision/inference/step_views.hpp>

#include <utility>
#include <vector>

#include "step_image_runner.hpp"

#include <SushiAI/failure/check.hpp>
#include <SushiAI/train/output_stage.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        namespace
        {
            /**
             * @brief Traces and compiles @p model for images of @p size.
             * @param stage What the step publishes in place of the outputs; null for the outputs.
             * @return InvalidDescription for a model that does not read float32 [height,
             *         width, channels], or the failure of the trace or of the step.
             */
            [[nodiscard]] Result<std::unique_ptr<Detail::StepImageRunner>> make_view_runner(
                const ViewModel& model, Imaging::ImageSize size, const Train::OutputStage* stage)
            {
                SA_FAIL_IF(model.spec.input_shape.rank() != 3 ||
                               model.spec.input_dtype != DType::Float32 || model.batch < 1,
                           StatusCode::InvalidDescription,
                           "a view runs a model of float32 [height, width, channels] images; "
                           "the model declares the input {}",
                           model.spec.input_shape.to_string());

                const Shape sample{size.height, size.width, model.spec.input_shape[2]};
                SA_TRY_ASSIGN(const Shape batch, Train::batch_shape(model.batch, sample));
                Train::GraphOptions options;
                options.dtype = DType::Float32;
                options.resized_input = true;
                options.omit_training_results = true;
                options.precision = model.precision;
                options.narrow_parameters = model.precision != nullptr;
                options.output_stage = stage;
                SA_TRY_ASSIGN(std::unique_ptr<Detail::StepImageRunner> runner,
                              Detail::StepImageRunner::trace(model.backend, model.graph, batch,
                                                             options));
                SA_TRY(runner->compile(model.state));
                return std::move(runner);
            }

            /** @brief Returns the model file of @p model as it reads images of @p size. */
            [[nodiscard]] Config::ModelSpec resize_spec(const ViewModel& model,
                                                        Imaging::ImageSize size)
            {
                Config::ModelSpec spec = model.spec;
                spec.input_shape = Shape{size.height, size.width, model.spec.input_shape[2]};
                return spec;
            }

            /** @brief Decodes the boxes of a model compiled at one input size. */
            class StepViewDetector final : public ViewDetector
            {
                public:
                    /** @brief Stores the parts make_step_view_detector() binds. */
                    StepViewDetector(ExecutionBackend& backend, Imaging::ImageSize size,
                                     std::unique_ptr<Detail::StepImageRunner> runner,
                                     std::unique_ptr<DetectionDecoder> decoder,
                                     const DetectOptions& options) noexcept
                        : size_(size), runner_(std::move(runner)), readback_(backend),
                          decoder_(std::move(decoder)), options_(options)
                    {

                    }

                    /** @brief Binds the decoder to what the step publishes of @p spec. */
                    [[nodiscard]] Status bind(const Config::ModelSpec& spec, std::int64_t batch)
                    {
                        const std::vector<NN::ModelOutputs::Entry>& outputs = runner_->outputs();
                        return decoder_->bind(
                            spec,
                            SushiRuntime::span<const NN::ModelOutputs::Entry>(outputs.data(),
                                                                              outputs.size()),
                            runner_->step(), batch, readback_);
                    }

                    /** @brief Returns the size the step was compiled at. */
                    [[nodiscard]] Imaging::ImageSize input_size() const noexcept override
                    {
                        return size_;
                    }

                    /** @brief Runs the step and decodes its outputs. */
                    [[nodiscard]] Status detect(
                        SushiRuntime::span<const float> images,
                        std::vector<std::vector<float>>& rows) noexcept override
                    {
                        SA_TRY(runner_->run(images));
                        SA_TRY(readback_.refresh());
                        return decoder_->decode_raw(options_, rows);
                    }

                private:
                    /// @brief Rows and columns of the images.
                    Imaging::ImageSize size_;

                    /// @brief The compiled forward pass.
                    std::unique_ptr<Detail::StepImageRunner> runner_;

                    /// @brief The host copies of the outputs.
                    HostReadback readback_;

                    /// @brief Turns the outputs into boxes; declared after what it binds.
                    std::unique_ptr<DetectionDecoder> decoder_;

                    /// @brief The thresholds each run decodes with.
                    DetectOptions options_;
            };

            /** @brief Reads the logits of a model compiled at one input size. */
            class StepViewScorer final : public ViewScorer
            {
                public:
                    /** @brief Stores the parts make_step_view_scorer() binds. */
                    StepViewScorer(ExecutionBackend& backend, Imaging::ImageSize size,
                                   std::unique_ptr<Detail::StepImageRunner> runner) noexcept
                        : size_(size), runner_(std::move(runner)), readback_(backend)
                    {

                    }

                    /** @brief Binds @p output and reads the map and classes of its shape. */
                    [[nodiscard]] Status bind(std::string_view output, std::int64_t batch)
                    {
                        SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor,
                                      runner_->step().output(output));
                        const bool flat = tensor->rank == 2;
                        SA_FAIL_IF((!flat && tensor->rank != 4) || tensor->shape[0] != batch,
                                   StatusCode::InvalidDescription,
                                   "a scored output is [batch, classes] or [batch, height, "
                                   "width, classes]; '{}' has rank {}",
                                   output, tensor->rank);
                        map_ = flat ? Imaging::ImageSize{1, 1}
                                    : Imaging::ImageSize{
                                          static_cast<std::int32_t>(tensor->shape[1]),
                                          static_cast<std::int32_t>(tensor->shape[2])};
                        classes_ = static_cast<std::int32_t>(tensor->shape[tensor->rank - 1]);
                        SA_TRY_ASSIGN(values_, readback_.bind(*tensor));
                        return Status();
                    }

                    /** @brief Returns the size the step was compiled at. */
                    [[nodiscard]] Imaging::ImageSize input_size() const noexcept override
                    {
                        return size_;
                    }

                    /** @brief Returns the score map of one image. */
                    [[nodiscard]] Imaging::ImageSize map_size() const noexcept override
                    {
                        return map_;
                    }

                    /** @brief Returns the classes of each position. */
                    [[nodiscard]] std::int32_t classes() const noexcept override
                    {
                        return classes_;
                    }

                    /** @brief Runs the step and copies its logits out. */
                    [[nodiscard]] Status score(SushiRuntime::span<const float> images,
                                               std::vector<float>& logits) noexcept override
                    {
                        SA_TRY(runner_->run(images));
                        SA_TRY(readback_.refresh());
                        logits.assign(values_.begin(), values_.end());
                        return Status();
                    }

                private:
                    /// @brief Rows and columns of the images.
                    Imaging::ImageSize size_;

                    /// @brief The compiled forward pass.
                    std::unique_ptr<Detail::StepImageRunner> runner_;

                    /// @brief The host copy of the logits.
                    HostReadback readback_;

                    /// @brief The logits of one run, inside readback_.
                    SushiRuntime::span<const float> values_;

                    /// @brief The score map of one image.
                    Imaging::ImageSize map_;

                    /// @brief The classes of each position.
                    std::int32_t classes_ = 0;
            };
        } // namespace

        Result<std::unique_ptr<ViewDetector>> make_step_view_detector(
            const ViewModel& model, Imaging::ImageSize size,
            std::unique_ptr<DetectionDecoder> decoder, const DetectOptions& options) noexcept
        {
            SA_FAIL_IF(decoder == nullptr, StatusCode::InvalidDescription,
                       "a view detector needs a decoder");
            SA_FAIL_IF(model.spec.input_shape.rank() != 3, StatusCode::InvalidDescription,
                       "a view detector reads [height, width, channels] images; the model "
                       "declares the input {}",
                       model.spec.input_shape.to_string());
            const Config::ModelSpec spec = resize_spec(model, size);
            SA_TRY_ASSIGN(const std::unique_ptr<Train::OutputStage> stage,
                          decoder->make_output_stage(spec));
            SA_TRY_ASSIGN(std::unique_ptr<Detail::StepImageRunner> runner,
                          make_view_runner(model, size, stage.get()));
            auto made = std::make_unique<StepViewDetector>(
                model.backend, size, std::move(runner), std::move(decoder), options);
            SA_TRY(made->bind(spec, model.batch));
            return std::unique_ptr<ViewDetector>(std::move(made));
        }

        Result<std::unique_ptr<ViewScorer>> make_step_view_scorer(const ViewModel& model,
                                                                  Imaging::ImageSize size,
                                                                  std::string_view output) noexcept
        {
            SA_TRY_ASSIGN(std::unique_ptr<Detail::StepImageRunner> runner,
                          make_view_runner(model, size, nullptr));
            auto made = std::make_unique<StepViewScorer>(model.backend, size, std::move(runner));
            SA_TRY(made->bind(output, model.batch));
            return std::unique_ptr<ViewScorer>(std::move(made));
        }

    } // namespace Vision::Inference
} // namespace SushiAI
