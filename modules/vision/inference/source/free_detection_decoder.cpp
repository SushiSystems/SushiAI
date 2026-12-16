/**************************************************************************/
/* free_detection_decoder.cpp                                             */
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
 * @file free_detection_decoder.cpp
 * @brief Implements FreeDetectionDecoder.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/free_detection_decoder.hpp>

#include <cstddef>
#include <optional>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/prediction_shape.hpp>
#include <SushiAI/vision/training/free_batch_decoder.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Entries of one decoded centre-size box: cx, cy, w, h. */
        constexpr std::size_t K_BOX_ENTRIES = 4;
    } // namespace

    /** @brief Holds the bound anchor-free facts, level spans and reusable decode buffers. */
    struct FreeDetectionDecoder::Impl
    {
        Training::FreeModelFacts facts{};
        std::vector<Training::FreeLevelLogits> levels;
        std::optional<Training::FreeBatchDecoder> decoder;
        std::int64_t batch_size = 0;
        std::vector<float> boxes;
        std::vector<float> scores;
    };

    FreeDetectionDecoder::FreeDetectionDecoder() : impl_(std::make_unique<Impl>())
    {

    }

    FreeDetectionDecoder::~FreeDetectionDecoder() = default;

    Status FreeDetectionDecoder::bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept
    {
        SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                   "anchor-free detection requires a rank-3 [H, W, C] input shape; got {}",
                   model.input_shape.to_string());
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "anchor-free detection batch size must be positive; got {}", batch_size);

        SA_TRY_ASSIGN(const Detect::Free::FreeTask parsed,
                      Detect::Free::read_free_task(model.task));

        std::vector<Train::OutputShape> shapes;
        shapes.reserve(outputs.size());
        for (const NN::ModelOutputs::Entry& output : outputs)
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, step.output(output.first));
            shapes.push_back(Train::OutputShape{
                output.first,
                Shape(SushiRuntime::span<const std::int64_t>(
                    tensor->shape.data(), static_cast<std::size_t>(tensor->rank)))});
        }

        SA_TRY_ASSIGN(Training::FreeModelFacts facts,
                      Training::derive_free_model_facts(model.input_shape, shapes));

        std::vector<Training::FreeLevelLogits> bound_levels;
        bound_levels.reserve(facts.levels.size());
        for (const Training::FreeLevelFacts& level : facts.levels)
        {
            Training::FreeLevelLogits bound;
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const box_tensor,
                          step.output(level.one_to_many.boxes));
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const score_tensor,
                          step.output(level.one_to_many.scores));
            SA_TRY_ASSIGN(bound.boxes, readback.bind(*box_tensor));
            SA_TRY_ASSIGN(bound.scores, readback.bind(*score_tensor));
            bound_levels.push_back(bound);
        }

        const std::size_t level_values = static_cast<std::size_t>(
            facts.levels.front().height * facts.levels.front().width * facts.classes);
        const std::size_t published_batch = bound_levels.front().scores.size() / level_values;
        SA_FAIL_IF(published_batch != static_cast<std::size_t>(batch_size),
                   StatusCode::InvalidDescription,
                   "anchor-free model publishes batches of {} images; expected {}", published_batch,
                   batch_size);

        SA_TRY_ASSIGN(Training::FreeBatchDecoder batch_decoder,
                      Training::FreeBatchDecoder::make(facts, batch_size));

        return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
        {
            task_ = parsed;
            impl_->facts = std::move(facts);
            impl_->levels = std::move(bound_levels);
            impl_->batch_size = batch_size;
            const auto anchors = static_cast<std::size_t>(batch_decoder.anchors());
            const auto images = static_cast<std::size_t>(batch_size);
            impl_->decoder.emplace(std::move(batch_decoder));
            impl_->boxes.resize(images * anchors * K_BOX_ENTRIES);
            impl_->scores.resize(images * anchors * static_cast<std::size_t>(impl_->facts.classes));
            return Status();
        });
    }

    Status FreeDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(!impl_->decoder.has_value(), StatusCode::InvalidDescription,
                   "FreeDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);

        {
            SA_ZONE("eval", "decode");
            SA_TRY(impl_->decoder->decode(
                SushiRuntime::span<const Training::FreeLevelLogits>(impl_->levels.data(),
                                                                    impl_->levels.size()),
                SushiRuntime::span<float>(impl_->boxes.data(), impl_->boxes.size()),
                SushiRuntime::span<float>(impl_->scores.data(), impl_->scores.size())));
        }

        Detect::NMSConfig config;
        config.confidence_threshold = confidence_floor;
        config.iou_threshold = suppression_threshold;
        config.label_mode = Detect::LabelMode::BestClass;
        config.class_mode = options.class_mode.value_or(Detect::ClassMode::ClassAware);
        config.max_detections =
            options.max_detections > 0 ? options.max_detections : Detect::K_MAX_DETECTIONS;
        config.criterion = task_.criterion;
        config.distance_exponent = task_.distance_exponent;

        SA_ZONE("eval", "nms");
        return Detect::select_nms_detections(
            impl_->boxes, impl_->scores,
            Detect::PredictionShape{impl_->batch_size, impl_->decoder->anchors(),
                                    impl_->facts.classes},
            config, detections);
    }

    std::string FreeDetectionDecoder::summary() const
    {
        return SushiLog::format_text("{} levels, {} classes, reg_max {}",
                                     impl_->facts.levels.size(), impl_->facts.classes,
                                     impl_->facts.reg_max);
    }

    std::unique_ptr<DetectionDecoder> make_free_detection_decoder()
    {
        return std::make_unique<FreeDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
