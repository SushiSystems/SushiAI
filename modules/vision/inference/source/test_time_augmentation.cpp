/**************************************************************************/
/* test_time_augmentation.cpp                                             */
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
 * @file test_time_augmentation.cpp
 * @brief Implements the merging of boxes and probabilities over augmented views.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include <SushiAI/vision/inference/test_time_augmentation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        namespace
        {
            /** @brief Refuses views that do not match the scales of @p config. */
            template<typename View>
            [[nodiscard]] Status check_views(
                const TTAConfig& config, Imaging::ImageSize base,
                SushiRuntime::span<const std::unique_ptr<View>> views)
            {
                SA_TRY(check_tta_config(config));
                SA_FAIL_IF(views.size() != config.scales.size(), StatusCode::InvalidDescription,
                           "{} scales need one view each; got {} views", config.scales.size(),
                           views.size());
                for (std::size_t at = 0; at < views.size(); ++at)
                {
                    const Imaging::ImageSize expected =
                        scaled_view_size(base, config.scales[at], config.stride);
                    SA_FAIL_IF(views[at] == nullptr || !(views[at]->input_size() == expected),
                               StatusCode::InvalidDescription,
                               "the view of scale {} must read {} by {}", config.scales[at],
                               expected.height, expected.width);
                }
                return Status();
            }

            /** @brief Turns the logits of each position into probabilities, in place. */
            void activate(std::vector<float>& values, std::int32_t classes,
                          ScoreActivation activation) noexcept
            {
                if (activation == ScoreActivation::None)
                    return;

                for (std::size_t first = 0; first < values.size(); first += classes)
                {
                    float* const row = values.data() + first;
                    if (activation == ScoreActivation::Sigmoid)
                    {
                        for (std::int32_t k = 0; k < classes; ++k)
                            row[k] = 1.0f / (1.0f + std::exp(-row[k]));
                        continue;
                    }

                    const float largest = *std::max_element(row, row + classes);
                    double sum = 0.0;
                    for (std::int32_t k = 0; k < classes; ++k)
                    {
                        row[k] = std::exp(row[k] - largest);
                        sum += row[k];
                    }
                    for (std::int32_t k = 0; k < classes; ++k)
                        row[k] = static_cast<float>(row[k] / sum);
                }
            }

            /** @brief Adds the probabilities of one view of every image to @p sum. */
            [[nodiscard]] Status add_view_scores(
                const std::vector<float>& logits, const ViewScorer& scorer, std::int64_t count,
                bool flipped, ScoreActivation activation, Imaging::ImageSize map,
                std::vector<float>& sum)
            {
                const Imaging::ImageSize from = scorer.map_size();
                const std::int32_t classes = scorer.classes();
                const std::size_t each =
                    static_cast<std::size_t>(from.height) * from.width * classes;
                SA_FAIL_IF(logits.size() != each * static_cast<std::size_t>(count),
                           StatusCode::InvalidDescription,
                           "a scorer returned {} logits for {} maps of {} by {} with {} classes",
                           logits.size(), count, from.height, from.width, classes);

                std::vector<float> restored;
                const std::size_t slot = sum.size() / static_cast<std::size_t>(count);
                for (std::int64_t n = 0; n < count; ++n)
                {
                    restore_view_map(
                        SushiRuntime::span<const float>(logits.data() + n * each, each), from,
                        classes, map, flipped, restored);
                    activate(restored, classes, activation);
                    for (std::size_t at = 0; at < slot; ++at)
                        sum[n * slot + at] += restored[at];
                }
                return Status();
            }
        } // namespace

        Status detect_with_views(
            const TTAConfig& config, const ImageBatch& images,
            SushiRuntime::span<const std::unique_ptr<ViewDetector>> detectors,
            const Detect::BoxMerger& merger, std::vector<std::vector<float>>& rows) noexcept
        {
            SA_TRY(check_views(config, images.size, detectors));

            std::vector<std::vector<std::vector<float>>> found(
                static_cast<std::size_t>(images.count));
            std::vector<float> view;
            std::vector<std::vector<float>> of_view;
            for (std::size_t at = 0; at < detectors.size(); ++at)
            {
                const Imaging::ImageSize size = detectors[at]->input_size();
                for (const bool flipped : {false, true})
                {
                    if (flipped && !config.horizontal_flip)
                        continue;

                    SA_TRY(make_view(images, size, flipped, view));
                    SA_TRY(detectors[at]->detect(
                        SushiRuntime::span<const float>(view.data(), view.size()), of_view));
                    SA_FAIL_IF(of_view.size() != found.size(), StatusCode::InvalidDescription,
                               "a detector returned {} row lists for {} images", of_view.size(),
                               found.size());
                    for (std::size_t n = 0; n < found.size(); ++n)
                    {
                        restore_view_rows(of_view[n], size, images.size, flipped);
                        found[n].push_back(of_view[n]);
                    }
                }
            }

            rows.resize(found.size());
            for (std::size_t n = 0; n < found.size(); ++n)
            {
                SA_TRY(merger.merge(
                    SushiRuntime::span<const std::vector<float>>(found[n].data(),
                                                                 found[n].size()),
                    rows[n]));
            }
            return Status();
        }

        Status score_with_views(const TTAConfig& config, const ImageBatch& images,
                                SushiRuntime::span<const std::unique_ptr<ViewScorer>> scorers,
                                ScoreActivation activation, Imaging::ImageSize map,
                                std::vector<float>& probabilities) noexcept
        {
            SA_TRY(check_views(config, images.size, scorers));
            SA_FAIL_IF(!Imaging::is_valid_size(map), StatusCode::InvalidDescription,
                       "a score map of {} by {} is not a size", map.height, map.width);
            const std::int32_t classes = scorers[0]->classes();
            for (const std::unique_ptr<ViewScorer>& scorer : scorers)
            {
                SA_FAIL_IF(scorer->classes() != classes || classes < 1,
                           StatusCode::InvalidDescription,
                           "the views score {} and {} classes", classes, scorer->classes());
            }

            probabilities.assign(static_cast<std::size_t>(images.count) * map.height * map.width
                                     * classes,
                                 0.0f);
            std::vector<float> view;
            std::vector<float> logits;
            for (const std::unique_ptr<ViewScorer>& scorer : scorers)
            {
                for (const bool flipped : {false, true})
                {
                    if (flipped && !config.horizontal_flip)
                        continue;

                    SA_TRY(make_view(images, scorer->input_size(), flipped, view));
                    SA_TRY(scorer->score(
                        SushiRuntime::span<const float>(view.data(), view.size()), logits));
                    SA_TRY(add_view_scores(logits, *scorer, images.count, flipped, activation,
                                           map, probabilities));
                }
            }

            const float share = 1.0f / static_cast<float>(count_views(config));
            for (float& value : probabilities)
                value *= share;
            return Status();
        }

    } // namespace Vision::Inference
} // namespace SushiAI
