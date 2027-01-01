/**************************************************************************/
/* vision_views.cpp                                                       */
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
 * @file vision_views.cpp
 * @brief Implements the augmented views of the detection and classification reports.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "Augmented views".
 */

#include "vision_views.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_merger_choice.hpp>
#include <SushiAI/vision/inference/step_views.hpp>
#include <SushiAI/vision/inference/test_time_augmentation.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            namespace Inference = Vision::Inference;

            /** @brief Holds the views of a detection run and how their boxes merge. */
            struct DetectionViews
            {
                std::vector<std::unique_ptr<Inference::ViewDetector>> detectors; /**< Per scale. */
                std::unique_ptr<Vision::Detect::BoxMerger> merger; /**< Merges the views. */
            };

            /** @brief Returns the config of the views of @p run, checked against its model. */
            [[nodiscard]] Result<Inference::TTAConfig> read_view_config(
                const PreparedInference& run)
            {
                SA_FAIL_IF(run.built_model == nullptr || run.state == nullptr ||
                               run.model.input_shape.rank() != 3,
                           StatusCode::InvalidDescription,
                           "--tta runs a built model of [height, width, channels] images; '{}' "
                           "is none",
                           run.model_path.string());
                Inference::TTAConfig config;
                config.scales = run.views->scales;
                SA_TRY(Inference::check_tta_config(config));
                return std::move(config);
            }

            /** @brief Returns what the views of @p run are traced and run from. */
            [[nodiscard]] Inference::ViewModel view_model(PreparedInference& run) noexcept
            {
                return Inference::ViewModel{run.backend, *run.built_model, *run.state, run.model,
                                            run.dataset.batch_size(), run.precision};
            }

            /** @brief Returns the view size of @p run at @p scale. */
            [[nodiscard]] Vision::Imaging::ImageSize view_size(
                const PreparedInference& run, const Inference::TTAConfig& config,
                float scale) noexcept
            {
                const Vision::Imaging::ImageSize base{
                    static_cast<std::int32_t>(run.model.input_shape[0]),
                    static_cast<std::int32_t>(run.model.input_shape[1])};
                return Inference::scaled_view_size(base, scale, config.stride);
            }

            /** @brief Copies the images of @p batch to @p pixels and describes them. */
            [[nodiscard]] Status read_images(const Data::Batch& batch, std::vector<float>& pixels,
                                             Inference::ImageBatch& images)
            {
                const SushiBLAS::Tensor& inputs = batch.inputs;
                SA_FAIL_IF(inputs.rank != 4 || inputs.dtype != DType::Float32,
                           StatusCode::InvalidDescription,
                           "--tta reads float32 [images, height, width, channels] batches");
                SA_TRY_ASSIGN(pixels, read_elements<float>(inputs));
                images.values = SushiRuntime::span<const float>(pixels.data(), pixels.size());
                images.count = inputs.shape[0];
                images.size = {static_cast<std::int32_t>(inputs.shape[1]),
                               static_cast<std::int32_t>(inputs.shape[2])};
                images.channels = static_cast<std::int32_t>(inputs.shape[3]);
                return Status();
            }
        } // namespace

        Result<DecodeDetections> make_detection_call(
            PreparedInference& run, Vision::Inference::DetectionDecoder& bound,
            Vision::Inference::HostReadback& readback, const DecoderMaker& make,
            const Vision::Inference::DetectOptions& options)
        {
            if (!run.views)
            {
                return DecodeDetections(
                    [&run, &bound, &readback, options](
                        const Data::Batch& batch,
                        std::vector<std::vector<float>>& detections) -> Status
                    {
                        SA_TRY(run.step.run_batch(batch));
                        SA_TRY(readback.refresh());
                        return bound.decode_raw(options, detections);
                    });
            }

            SA_TRY_ASSIGN(const Inference::TTAConfig config, read_view_config(run));
            const auto views = std::make_shared<DetectionViews>();
            for (const float scale : config.scales)
            {
                SA_TRY_ASSIGN(std::unique_ptr<Inference::ViewDetector> detector,
                              Inference::make_step_view_detector(
                                  view_model(run), view_size(run, config, scale), make(),
                                  options));
                views->detectors.push_back(std::move(detector));
            }
            views->merger = Vision::Detect::make_fusion_box_merger();

            return DecodeDetections(
                [views, config](const Data::Batch& batch,
                                std::vector<std::vector<float>>& detections) -> Status
                {
                    std::vector<float> pixels;
                    Inference::ImageBatch images;
                    SA_TRY(read_images(batch, pixels, images));
                    return Inference::detect_with_views(
                        config, images, {views->detectors.data(), views->detectors.size()},
                        *views->merger, detections);
                });
        }

        Result<BatchScores> make_view_scoring(PreparedInference& run, std::string_view output,
                                              bool publishes_probabilities)
        {
            SA_TRY_ASSIGN(const Inference::TTAConfig config, read_view_config(run));
            const auto scorers =
                std::make_shared<std::vector<std::unique_ptr<Inference::ViewScorer>>>();
            for (const float scale : config.scales)
            {
                SA_TRY_ASSIGN(std::unique_ptr<Inference::ViewScorer> scorer,
                              Inference::make_step_view_scorer(
                                  view_model(run), view_size(run, config, scale), output));
                scorers->push_back(std::move(scorer));
            }

            Inference::ScoreActivation activation = Inference::ScoreActivation::None;
            if (!publishes_probabilities)
            {
                activation = scorers->front()->classes() == 1
                                 ? Inference::ScoreActivation::Sigmoid
                                 : Inference::ScoreActivation::Softmax;
            }

            return BatchScores(
                [scorers, config, activation](const Data::Batch& batch,
                                              std::vector<float>& probabilities) -> Status
                {
                    std::vector<float> pixels;
                    Inference::ImageBatch images;
                    SA_TRY(read_images(batch, pixels, images));
                    return Inference::score_with_views(
                        config, images, {scorers->data(), scorers->size()}, activation,
                        Vision::Imaging::ImageSize{1, 1}, probabilities);
                });
        }

    } // namespace Apps
} // namespace SushiAI
