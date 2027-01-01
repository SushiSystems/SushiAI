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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/detections_topk.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/labelled_boxes.hpp>

#include "decoded_outputs.hpp"
#include "free_output_stage.hpp"
#include "labelled_levels.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Returns the logistic of @p logit. */
        [[nodiscard]] float logistic(float logit) noexcept
        {
            return 1.0f / (1.0f + std::exp(-logit));
        }

        /**
         * @brief Returns a logit no larger than any whose logistic exceeds @p floor: the logit of
         *        the floor, lowered by four roundoffs.
         */
        [[nodiscard]] float lowest_logit_above(float floor) noexcept
        {
            constexpr double K_ROUNDOFF = std::numeric_limits<float>::epsilon();
            const double lowered = static_cast<double>(floor) * (1.0 - 4.0 * K_ROUNDOFF);
            if (!(lowered > 0.0))
                return -std::numeric_limits<float>::infinity();

            const double logit = std::log(lowered / (1.0 - std::min(lowered, 1.0)));
            return std::nextafter(static_cast<float>(logit),
                                  -std::numeric_limits<float>::infinity());
        }

        /** @brief Refuses an input shape that is not [H, W, C]. */
        [[nodiscard]] Status check_input(const Config::ModelSpec& model) noexcept
        {
            SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                       "anchor-free detection requires a rank-3 [H, W, C] input shape; got {}",
                       model.input_shape.to_string());
            return Status();
        }

        /** @brief Holds the rows the device chose of a one-to-one copy. */
        struct ChosenRows
        {
            std::vector<SushiRuntime::span<const float>> boxes; /**< Per level, `[B * cells, 4]`. */
            SushiRuntime::span<const std::int64_t> rows;        /**< `[B, K]` of `[B * A]`. */
            SushiRuntime::span<const float> logits;             /**< `[B, K, C]`. */
            std::size_t batch = 0;                              /**< Images B. */
            std::size_t anchors = 0;                            /**< Anchors A of an image. */

            /** @brief Returns the rows chosen per image, K. */
            [[nodiscard]] std::size_t kept() const noexcept { return rows.size() / batch; }

            /** @brief Returns the classes of a row, C. */
            [[nodiscard]] std::size_t classes() const noexcept
            {
                return logits.size() / rows.size();
            }

            /** @brief Returns the box of anchor @p anchor of image @p image. */
            [[nodiscard]] const float* box(std::size_t image, std::size_t anchor) const noexcept
            {
                std::size_t level = 0;
                std::size_t cells = boxes[0].size() / (Detect::K_BOX_VALUES * batch);
                while (anchor >= cells)
                {
                    anchor -= cells;
                    ++level;
                    cells = boxes[level].size() / (Detect::K_BOX_VALUES * batch);
                }
                return boxes[level].data() + (image * cells + anchor) * Detect::K_BOX_VALUES;
            }

            /** @brief Binds the outputs of @p step for batches of @p images. */
            [[nodiscard]] Status bind(SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::size_t images,
                                      HostReadback& readback)
            {
                // The stage publishes the boxes of each level, then the rows and their scores.
                SA_FAIL_IF(outputs.size() < 3, StatusCode::InvalidDescription,
                           "a one-to-one decode publishes boxes, rows and scores; got {} outputs",
                           outputs.size());
                batch = images;
                std::size_t values = 0;
                for (std::size_t k = 0; k + 2 < outputs.size(); ++k)
                {
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor,
                                  step.output(Detail::decoded_name(Detail::K_DECODED_LEVEL, k,
                                                                   Detail::K_DECODED_BOXES)));
                    SA_TRY_ASSIGN(const SushiRuntime::span<const float> bound,
                                  readback.bind(*tensor));
                    boxes.push_back(bound);
                    values += bound.size();
                }
                anchors = values / (Detect::K_BOX_VALUES * batch);

                SA_TRY_ASSIGN(const SushiBLAS::Tensor* const chosen,
                              step.output(Detail::K_DECODED_ROWS));
                SA_TRY_ASSIGN(const SushiBLAS::Tensor* const scores,
                              step.output(Detail::K_DECODED_SCORES));
                SA_FAIL_IF(chosen->shape[0] != static_cast<std::int64_t>(batch),
                           StatusCode::InvalidDescription,
                           "anchor-free model publishes batches of {} images; expected {}",
                           chosen->shape[0], batch);
                SA_TRY_ASSIGN(rows, readback.bind_indices(*chosen));
                SA_TRY_ASSIGN(logits, readback.bind(*scores));
                return Status();
            }

            /** @brief Returns InvalidDescription naming the first value that is not finite. */
            [[nodiscard]] Status check_finite() const
            {
                for (std::size_t k = 0; k < boxes.size(); ++k)
                {
                    const std::int64_t bad = Detect::first_non_finite(boxes[k]);
                    SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                               "level {} box value {} is not finite; every output must be finite",
                               k, bad);
                }
                const std::int64_t bad = Detect::first_non_finite(logits);
                SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                           "score {} of the chosen rows is not finite; every output must be finite",
                           bad);
                return Status();
            }

            /** @brief Writes every class of the chosen rows whose score exceeds @p floor. */
            void collect(float floor, Detect::LabelledBoxes& found) const
            {
                found.counts.assign(batch, 0);
                found.boxes.clear();
                found.scores.clear();
                found.classes.clear();

                const float limit = lowest_logit_above(floor);
                const std::size_t labels = classes();
                const std::size_t places = kept();
                for (std::size_t at = 0; at < rows.size(); ++at)
                {
                    const std::size_t image = at / places;
                    const float* const line = logits.data() + at * labels;
                    for (std::size_t label = 0; label < labels; ++label)
                    {
                        if (!(line[label] > limit) || !(logistic(line[label]) > floor))
                            continue;

                        const float* const sides =
                            box(image, static_cast<std::size_t>(rows[at]) - image * anchors);
                        found.boxes.insert(found.boxes.end(), sides,
                                           sides + Detect::K_BOX_VALUES);
                        found.scores.push_back(logistic(line[label]));
                        found.classes.push_back(static_cast<std::int64_t>(label));
                        ++found.counts[image];
                    }
                }
            }
        };
    } // namespace

    /** @brief Holds the bound outputs, those of one kind of head, and the reusable rows. */
    struct FreeDetectionDecoder::Impl
    {
        bool is_bound = false;         /**< Whether bind() succeeded. */
        bool is_one_to_one = false;    /**< Whether chosen, not levels, is bound. */
        Detail::LabelledLevels levels; /**< The best class of every anchor. */
        ChosenRows chosen;             /**< The best anchors of every image. */
        Detect::LabelledBoxes rows;    /**< The rows above the floor. */
    };

    FreeDetectionDecoder::FreeDetectionDecoder() : impl_(std::make_unique<Impl>())
    {

    }

    FreeDetectionDecoder::~FreeDetectionDecoder() = default;

    Result<std::unique_ptr<Train::OutputStage>> FreeDetectionDecoder::make_output_stage(
        const Config::ModelSpec& model) const noexcept
    {
        SA_TRY(check_input(model));
        SA_TRY(Detect::Free::read_free_task(model.task).status());
        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<Train::OutputStage>(
                std::make_unique<Detail::FreeOutputStage>(model.input_shape));
        });
    }

    Status FreeDetectionDecoder::bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept
    {
        SA_TRY(check_input(model));
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "anchor-free detection batch size must be positive; got {}", batch_size);
        SA_TRY_ASSIGN(const Detect::Free::FreeTask parsed,
                      Detect::Free::read_free_task(model.task));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            auto made = std::make_unique<Impl>();
            made->is_one_to_one =
                std::any_of(outputs.begin(), outputs.end(),
                            [](const NN::ModelOutputs::Entry& output)
                            { return output.first == Detail::K_DECODED_ROWS; });
            if (made->is_one_to_one)
            {
                SA_TRY(made->chosen.bind(outputs, step, static_cast<std::size_t>(batch_size),
                                         readback));
            }
            else
            {
                SA_TRY(made->levels.bind(outputs, step, batch_size, readback));
            }

            made->is_bound = true;
            task_ = parsed;
            impl_ = std::move(made);
            return Status();
        });
    }

    Status FreeDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(!impl_->is_bound, StatusCode::InvalidDescription,
                   "FreeDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);
        const std::int64_t max_detections =
            options.max_detections > 0 ? options.max_detections : Detect::K_MAX_DETECTIONS;

        if (impl_->is_one_to_one)
        {
            const std::size_t kept = impl_->chosen.kept();
            SA_FAIL_IF(static_cast<std::size_t>(max_detections) > kept
                           && kept < impl_->chosen.anchors,
                       StatusCode::InvalidDescription,
                       "a one-to-one head keeps its best {} rows per image; {} detections were "
                       "asked for",
                       kept, max_detections);
            {
                SA_ZONE("eval", "decode");
                SA_TRY(impl_->chosen.check_finite());
                impl_->chosen.collect(confidence_floor, impl_->rows);
            }
            SA_ZONE("eval", "topk");
            return Detect::select_top_detections(impl_->rows, max_detections, detections);
        }

        {
            SA_ZONE("eval", "decode");
            SA_TRY(impl_->levels.check_finite());
            impl_->levels.collect(lowest_logit_above(confidence_floor), impl_->rows);
            for (float& score : impl_->rows.scores)
                score = logistic(score);
        }

        Detect::NMSConfig config;
        config.confidence_threshold = confidence_floor;
        config.iou_threshold = suppression_threshold;
        config.class_mode = options.class_mode.value_or(Detect::ClassMode::ClassAware);
        config.max_detections = max_detections;
        config.criterion = task_.criterion;
        config.distance_exponent = task_.distance_exponent;

        SA_ZONE("eval", "nms");
        return Detect::select_nms_detections(impl_->rows, config, detections);
    }

    std::string FreeDetectionDecoder::summary() const
    {
        const bool chosen = impl_->is_one_to_one;
        return SushiLog::format_text(
            "{} levels, {} anchors, {}",
            chosen ? impl_->chosen.boxes.size() : impl_->levels.size(),
            chosen ? impl_->chosen.anchors : impl_->levels.rows_per_image(),
            chosen ? "one-to-one, no suppression" : "one-to-many, suppressed");
    }

    std::unique_ptr<DetectionDecoder> make_free_detection_decoder()
    {
        return std::make_unique<FreeDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
