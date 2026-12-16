/**************************************************************************/
/* anchor_detection_decoder.cpp                                           */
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
 * @file anchor_detection_decoder.cpp
 * @brief Implements AnchorDetectionDecoder.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/prediction_shape.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Entries of one decoded centre-size box: cx, cy, w, h. */
        constexpr std::size_t K_BOX_ENTRIES = 4;
    } // namespace

    Status AnchorDetectionDecoder::bind(
        const Config::ModelSpec& model,
        SushiRuntime::span<const NN::ModelOutputs::Entry> /*outputs*/,
        const Train::EvaluationStep& step, std::int64_t batch_size,
        HostReadback& readback) noexcept
    {
        SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                   "anchor detection requires a rank-3 [H, W, C] input shape; got {}",
                   model.input_shape.to_string());
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "anchor detection batch size must be positive; got {}", batch_size);

        SA_TRY_ASSIGN(Detect::Anchor::AnchorTask parsed,
                      Detect::Anchor::read_anchor_task(model.task));

        std::vector<BoundHead> bound_heads;
        bound_heads.reserve(parsed.heads.size());
        std::size_t total_rows = 0;

        for (std::size_t k = 0; k < parsed.heads.size(); ++k)
        {
            const Detect::Anchor::AnchorTaskHead& head = parsed.heads[k];
            const auto index = static_cast<std::int64_t>(k);
            SA_TRY(Detect::Anchor::validate_head(head.options, parsed.layout, index));
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, step.output(head.output));

            const std::int64_t channels =
                Detect::Anchor::count_head_channels(head.options, parsed.layout, index);
            SA_FAIL_IF(tensor->rank != 4 || tensor->shape[3] != channels,
                       StatusCode::InvalidDescription,
                       "anchor head {} output '{}' has rank {}; expected [B, H, W, {}]", k,
                       head.output, tensor->rank, channels);
            SA_FAIL_IF(tensor->shape[0] != batch_size, StatusCode::InvalidDescription,
                       "anchor head {} output '{}' publishes batch {}, expected {}", k,
                       head.output, tensor->shape[0], batch_size);

            BoundHead bound;
            SA_TRY_ASSIGN(bound.values, readback.bind(*tensor));
            bound.shape = Detect::Anchor::HeadShape{tensor->shape[0], tensor->shape[1],
                                                    tensor->shape[2]};
            bound.rows = static_cast<std::size_t>(
                Detect::Anchor::count_head_rows(bound.shape, parsed.layout, index));
            total_rows += bound.rows;
            bound_heads.push_back(bound);
        }

        return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
        {
            task_ = std::move(parsed);
            input_shape_ = model.input_shape;
            batch_size_ = batch_size;
            total_rows_ = total_rows;
            heads_ = std::move(bound_heads);
            const auto images = static_cast<std::size_t>(batch_size_);
            const auto classes = static_cast<std::size_t>(task_.num_classes);
            boxes_.resize(images * total_rows_ * K_BOX_ENTRIES);
            scores_.resize(images * total_rows_ * classes);
            return Status();
        });
    }

    Status AnchorDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(heads_.empty(), StatusCode::InvalidDescription,
                   "AnchorDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);

        {
            SA_ZONE("eval", "decode");
            const auto classes = static_cast<std::size_t>(task_.num_classes);
            const float extents[] = {static_cast<float>(input_shape_[1]),
                                     static_cast<float>(input_shape_[0])};
            std::size_t first_row = 0;

            for (std::size_t k = 0; k < heads_.size(); ++k)
            {
                const BoundHead& head = heads_[k];
                const auto batch = static_cast<std::size_t>(head.shape.batch);
                head_boxes_.resize(batch * head.rows * K_BOX_ENTRIES);
                head_scores_.resize(batch * head.rows * classes);
                Detect::Anchor::decode_head(head.values, head.shape, task_.heads[k].options,
                                            task_.layout, static_cast<std::int64_t>(k), head_boxes_,
                                            head_scores_);

                for (std::size_t image = 0; image < batch; ++image)
                {
                    const std::size_t to = image * total_rows_ + first_row;
                    const std::size_t from = image * head.rows;
                    for (std::size_t at = 0; at < head.rows * K_BOX_ENTRIES; ++at)
                        boxes_[to * K_BOX_ENTRIES + at] =
                            head_boxes_[from * K_BOX_ENTRIES + at] * extents[at % 2];
                    for (std::size_t at = 0; at < head.rows * classes; ++at)
                        scores_[to * classes + at] = head_scores_[from * classes + at];
                }
                first_row += head.rows;
            }
        }

        Detect::NMSConfig config;
        config.confidence_threshold = confidence_floor;
        config.iou_threshold = suppression_threshold;
        config.class_mode = options.class_mode.value_or(Detect::ClassMode::ClassAware);
        config.max_detections =
            options.max_detections > 0 ? options.max_detections : Detect::K_MAX_DETECTIONS;
        config.criterion = task_.criterion;
        config.distance_exponent = task_.distance_exponent;

        SA_ZONE("eval", "nms");
        return Detect::select_nms_detections(
            boxes_, scores_,
            Detect::PredictionShape{batch_size_, static_cast<std::int64_t>(total_rows_),
                                    task_.num_classes},
            config, detections);
    }

    std::string AnchorDetectionDecoder::summary() const
    {
        return SushiLog::format_text("{} heads, {} classes", heads_.size(), task_.num_classes);
    }

    std::unique_ptr<DetectionDecoder> make_anchor_detection_decoder()
    {
        return std::make_unique<AnchorDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
