/**************************************************************************/
/* free_batch_decoder.cpp                                                 */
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
 * @file free_batch_decoder.cpp
 * @brief Implements the decode of one batch of anchor-free head outputs.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_batch_decoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/free/box_coding.hpp>
#include <SushiAI/vision/detect/free/distribution_expectation.hpp>
#include <SushiAI/vision/detect/level_rows.hpp>

#include "logistic.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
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

        /** @brief Returns whether one of @p count @p logits exceeds @p limit. */
        [[nodiscard]] bool any_above(const float* logits, std::size_t count, float limit) noexcept
        {
            unsigned found = 0;
            for (std::size_t at = 0; at < count; ++at)
                found |= logits[at] > limit ? 1u : 0u;
            return found != 0;
        }

        /** @brief Names the classes `[first, last)` of one anchor. */
        struct LabelRange
        {
            std::size_t first = 0; /**< The first class. */
            std::size_t last = 0;  /**< One behind the last class. */
        };

        /** @brief Returns the classes of the @p count @p logits that @p labels lets in. */
        [[nodiscard]] LabelRange offered_labels(const float* logits, std::size_t count,
                                                Detect::LabelMode labels) noexcept
        {
            if (labels == Detect::LabelMode::MultiLabel)
                return LabelRange{0, count};

            const auto best =
                static_cast<std::size_t>(std::max_element(logits, logits + count) - logits);
            return LabelRange{best, best + 1};
        }
    } // namespace

    Result<FreeBatchDecoder> FreeBatchDecoder::make(const FreeModelFacts& facts,
                                                    std::int64_t batch) noexcept
    {
        SA_FAIL_IF(facts.levels.empty() || facts.reg_max < 1 || facts.classes < 1 || batch < 1,
                   StatusCode::InvalidDescription,
                   "a decoder needs a level, a positive reg_max, classes and batch; got {} "
                   "levels, reg_max {}, {} classes, batch {}",
                   facts.levels.size(), facts.reg_max, facts.classes, batch);

        FreeBatchDecoder decoder(facts, batch);
        SA_TRY(decoder.prepare_anchors());

        return Result<FreeBatchDecoder>(std::move(decoder));
    }

    FreeBatchDecoder::FreeBatchDecoder(const FreeModelFacts& facts, std::int64_t batch)
        : reg_max_(facts.reg_max), classes_(facts.classes), batch_(batch)
    {
        levels_.reserve(facts.levels.size());
        for (const FreeLevelFacts& level : facts.levels)
            levels_.push_back(Detect::Free::FeatureLevel{level.height, level.width,
                                                         static_cast<float>(level.stride)});

    }

    Status FreeBatchDecoder::prepare_anchors()
    {
        SA_TRY_ASSIGN(anchors_, Detect::Free::count_anchors(levels_));
        const auto anchors = static_cast<std::size_t>(anchors_);
        points_.resize(anchors * Detect::Free::K_POINT_VALUES);
        strides_.resize(anchors);
        SA_TRY(Detect::Free::make_anchors(levels_, points_, strides_));

        const std::size_t rows = static_cast<std::size_t>(batch_) * anchors;
        bin_logits_.resize(rows * Detect::K_BOX_VALUES * static_cast<std::size_t>(reg_max_));
        distances_.resize(rows * Detect::K_BOX_VALUES);
        return Status();
    }

    std::int64_t FreeBatchDecoder::anchors() const noexcept
    {
        return anchors_;
    }

    std::size_t FreeBatchDecoder::bins_per_anchor() const noexcept
    {
        return Detect::K_BOX_VALUES * static_cast<std::size_t>(reg_max_);
    }

    Status FreeBatchDecoder::check_level(std::size_t k, const FreeLevelLogits& level) const
    {
        const std::int64_t bad_box = Detect::first_non_finite(level.boxes);
        SA_FAIL_IF(bad_box >= 0, StatusCode::InvalidDescription,
                   "level {} box output {} is {}; every output must be finite", k, bad_box,
                   level.boxes[static_cast<std::size_t>(bad_box)]);
        const std::int64_t bad_score = Detect::first_non_finite(level.scores);
        SA_FAIL_IF(bad_score >= 0, StatusCode::InvalidDescription,
                   "level {} score {} is {}; every score must be finite", k, bad_score,
                   level.scores[static_cast<std::size_t>(bad_score)]);

        const auto rows = static_cast<std::size_t>(batch_ * levels_[k].height * levels_[k].width);
        SA_FAIL_IF(level.boxes.size() != rows * bins_per_anchor()
                       || level.scores.size() != rows * static_cast<std::size_t>(classes_),
                   StatusCode::InvalidDescription,
                   "level {} publishes {} anchors of {} box outputs and {} scores; got {} and {} "
                   "values",
                   k, rows, bins_per_anchor(), classes_, level.boxes.size(), level.scores.size());
        return Status();
    }

    Status FreeBatchDecoder::decode(SushiRuntime::span<const FreeLevelLogits> levels,
                                    SushiRuntime::span<float> boxes,
                                    SushiRuntime::span<float> scores) noexcept
    {
        const auto rows = static_cast<std::size_t>(batch_ * anchors_);
        SA_FAIL_IF(levels.size() != levels_.size() || boxes.size() != distances_.size()
                       || scores.size() != rows * static_cast<std::size_t>(classes_),
                   StatusCode::InvalidDescription,
                   "a batch decode reads {} levels into [{}, {}, 4] boxes and [{}, {}, {}] "
                   "scores; got {} levels, {} box and {} score values",
                   levels_.size(), batch_, anchors_, batch_, anchors_, classes_,
                   levels.size(), boxes.size(), scores.size());

        const std::int64_t box_channels = static_cast<std::int64_t>(bins_per_anchor());
        std::int64_t offset = 0;
        for (std::size_t k = 0; k < levels_.size(); ++k)
        {
            const std::int64_t level_anchors = levels_[k].height * levels_[k].width;
            SA_TRY(check_level(k, levels[k]));
            SA_TRY(Detect::join_level(
                levels[k].boxes,
                Detect::LevelPlacement{batch_, anchors_, box_channels, offset,
                                             level_anchors},
                bin_logits_));
            SA_TRY(Detect::join_level(
                levels[k].scores,
                Detect::LevelPlacement{batch_, anchors_, classes_, offset, level_anchors},
                scores));
            offset += level_anchors;
        }

        SA_TRY(Detect::Free::expect_distances(bin_logits_, reg_max_, distances_));
        Detect::Free::decode_xywh(distances_, points_, boxes);
        Detect::Free::scale_boxes(boxes, strides_, boxes);
        for (float& score : scores)
            score = Detail::logistic(score);

        return Status();
    }

    void FreeBatchDecoder::append_row(std::size_t anchor, const float* sides, std::int64_t label,
                                      float score, Detect::LabelledBoxes& rows)
    {
        const float* const point = points_.data() + anchor * Detect::Free::K_POINT_VALUES;
        row_bins_.insert(row_bins_.end(), sides, sides + bins_per_anchor());
        row_points_.insert(row_points_.end(), point, point + Detect::Free::K_POINT_VALUES);
        row_strides_.push_back(strides_[anchor]);
        rows.scores.push_back(score);
        rows.classes.push_back(label);
    }

    Status FreeBatchDecoder::decode_row_boxes(std::vector<float>& boxes)
    {
        boxes.resize(row_strides_.size() * Detect::K_BOX_VALUES);
        row_distances_.resize(boxes.size());
        if (boxes.empty())
            return Status();

        SA_TRY(Detect::Free::expect_distances(row_bins_, reg_max_, row_distances_));
        Detect::Free::decode_xywh(row_distances_, row_points_, boxes);
        Detect::Free::scale_boxes(boxes, row_strides_, boxes);
        return Status();
    }

    Status FreeBatchDecoder::decode_rows(SushiRuntime::span<const FreeLevelLogits> levels,
                                         float floor, Detect::LabelMode labels,
                                         Detect::LabelledBoxes& rows) noexcept
    {
        SA_FAIL_IF(levels.size() != levels_.size(), StatusCode::InvalidDescription,
                   "a batch decode reads {} levels; got {}", levels_.size(), levels.size());
        for (std::size_t k = 0; k < levels_.size(); ++k)
            SA_TRY(check_level(k, levels[k]));

        rows.counts.assign(static_cast<std::size_t>(batch_), 0);
        rows.scores.clear();
        rows.classes.clear();
        row_bins_.clear();
        row_points_.clear();
        row_strides_.clear();

        const auto classes = static_cast<std::size_t>(classes_);
        const std::size_t bins = bins_per_anchor();
        const float limit = lowest_logit_above(floor);
        for (std::size_t image = 0; image < rows.counts.size(); ++image)
        {
            const std::size_t before = rows.scores.size();
            std::size_t anchor = 0;
            for (std::size_t k = 0; k < levels_.size(); ++k)
            {
                const auto cells = static_cast<std::size_t>(levels_[k].height * levels_[k].width);
                const float* logits = levels[k].scores.data() + image * cells * classes;
                const float* sides = levels[k].boxes.data() + image * cells * bins;
                for (std::size_t cell = 0; cell < cells;
                     ++cell, ++anchor, logits += classes, sides += bins)
                {
                    if (!any_above(logits, classes, limit))
                        continue;

                    const LabelRange range = offered_labels(logits, classes, labels);
                    for (std::size_t label = range.first; label < range.last; ++label)
                    {
                        const float score = Detail::logistic(logits[label]);
                        if (score > floor)
                            append_row(anchor, sides, static_cast<std::int64_t>(label), score,
                                       rows);
                    }
                }
            }
            rows.counts[image] = static_cast<std::int64_t>(rows.scores.size() - before);
        }

        return decode_row_boxes(rows.boxes);
    }
} // namespace SushiAI::Vision::Training
