/**************************************************************************/
/* test_test_time_augmentation.cpp                                        */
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
 * @file test_test_time_augmentation.cpp
 * @brief Tests the merging of boxes and probabilities over views with host detectors.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/box_merger_choice.hpp>
#include <SushiAI/vision/inference/test_time_augmentation.hpp>

using namespace SushiAI;
using Vision::Imaging::ImageSize;
using Vision::Inference::ImageBatch;
using Vision::Inference::ScoreActivation;
using Vision::Inference::TTAConfig;
using Vision::Inference::ViewDetector;
using Vision::Inference::ViewScorer;

namespace
{
    /** @brief Boxes the pixels of value 1 of each one-channel image with score 0.8. */
    class BrightDetector final : public ViewDetector
    {
        public:
            /** @brief Reads images of 4 by 8. */
            ImageSize input_size() const noexcept override { return {4, 8}; }

            /** @brief Writes the bounding box of the bright pixels of each image. */
            Status detect(SushiRuntime::span<const float> images,
                          std::vector<std::vector<float>>& rows) noexcept override
            {
                rows.assign(images.size() / 32, {});
                for (std::size_t n = 0; n < rows.size(); ++n)
                {
                    float box[4] = {8, 4, 0, 0};
                    for (int at = 0; at < 32; ++at)
                    {
                        if (images[n * 32 + at] < 0.5f)
                            continue;
                        box[0] = std::min(box[0], static_cast<float>(at % 8));
                        box[1] = std::min(box[1], static_cast<float>(at / 8));
                        box[2] = std::max(box[2], static_cast<float>(at % 8 + 1));
                        box[3] = std::max(box[3], static_cast<float>(at / 8 + 1));
                    }
                    rows[n] = {box[0], box[1], box[2], box[3], 0.8f, 0};
                }
                return Status();
            }
    };

    /** @brief Returns the next of its stated row lists at every call. */
    class ListedDetector final : public ViewDetector
    {
        public:
            /** @brief Takes one row list per call. */
            explicit ListedDetector(std::vector<std::vector<float>> calls)
                : calls_(std::move(calls))
            {

            }

            /** @brief Reads images of 4 by 8. */
            ImageSize input_size() const noexcept override { return {4, 8}; }

            /** @brief Writes the next list as the rows of the one image. */
            Status detect(SushiRuntime::span<const float>,
                          std::vector<std::vector<float>>& rows) noexcept override
            {
                rows = {calls_[next_++]};
                return Status();
            }

        private:
            std::vector<std::vector<float>> calls_; /**< One row list per call. */
            std::size_t next_ = 0;                  /**< The call that comes. */
    };

    /** @brief Scores each pixel of a 1 by 2 image as one class of one image. */
    class PixelScorer final : public ViewScorer
    {
        public:
            /** @brief Publishes a 1 by 2 map of one class, or two classes at one position. */
            explicit PixelScorer(bool dense) noexcept : dense_(dense) {}

            /** @brief Reads images of 1 by 2. */
            ImageSize input_size() const noexcept override { return {1, 2}; }

            /** @brief Returns the map of the stated kind. */
            ImageSize map_size() const noexcept override
            {
                return dense_ ? ImageSize{1, 2} : ImageSize{1, 1};
            }

            /** @brief Returns 1 class for a map and 2 for a classifier. */
            std::int32_t classes() const noexcept override { return dense_ ? 1 : 2; }

            /** @brief Returns the pixels as logits. */
            Status score(SushiRuntime::span<const float> images,
                         std::vector<float>& logits) noexcept override
            {
                logits.assign(images.begin(), images.end());
                return Status();
            }

        private:
            bool dense_; /**< Whether the pixels are a map. */
    };

    /** @brief Returns the merged rows of @p detector over the views of @p config. */
    std::vector<float> detect(const TTAConfig& config, std::unique_ptr<ViewDetector> detector,
                              const std::vector<float>& pixels)
    {
        std::vector<std::unique_ptr<ViewDetector>> detectors;
        detectors.push_back(std::move(detector));
        const ImageBatch images{SushiRuntime::span<const float>(pixels.data(), pixels.size()), 1,
                                ImageSize{4, 8}, 1};
        std::vector<std::vector<float>> rows;
        SA_EXPECT_OK(Vision::Inference::detect_with_views(
            config, images, {detectors.data(), detectors.size()},
            *Vision::Detect::make_fusion_box_merger(), rows));
        return rows.empty() ? std::vector<float>{} : rows.front();
    }

    /** @brief Returns the probabilities of @p pixels averaged over both mirrorings. */
    std::vector<float> score(bool dense, ScoreActivation activation,
                             const std::vector<float>& pixels)
    {
        std::vector<std::unique_ptr<ViewScorer>> scorers;
        scorers.push_back(std::make_unique<PixelScorer>(dense));
        const ImageBatch images{SushiRuntime::span<const float>(pixels.data(), pixels.size()), 1,
                                ImageSize{1, 2}, 1};
        std::vector<float> probabilities;
        SA_EXPECT_OK(Vision::Inference::score_with_views(
            TTAConfig{}, images, {scorers.data(), scorers.size()}, activation,
            dense ? ImageSize{1, 2} : ImageSize{1, 1}, probabilities));
        return probabilities;
    }

    /** @brief Checks @p actual against @p expected value by value. */
    void expect_near(const std::vector<float>& actual, const std::vector<float>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t at = 0; at < expected.size(); ++at)
            EXPECT_NEAR(actual[at], expected[at], 1e-5f) << "value " << at;
    }

    /** @brief Returns a 4 by 8 image bright in columns 1 and 2 of rows 1 and 2. */
    std::vector<float> bright_block()
    {
        std::vector<float> pixels(32, 0.0f);
        pixels[9] = pixels[10] = pixels[17] = pixels[18] = 1.0f;
        return pixels;
    }
} // namespace

/** @brief Tests that one view returns its boxes unchanged. */
TEST(Small_TestTimeAugmentation, OneViewReturnsItsBoxesUnchanged)
{
    TTAConfig config;
    config.horizontal_flip = false;

    expect_near(detect(config, std::make_unique<BrightDetector>(), bright_block()),
                {1, 1, 3, 3, 0.8f, 0});
}

/** @brief Tests that a view and its mirror restore to the same box and fuse into it. */
TEST(Small_TestTimeAugmentation, AViewAndItsMirrorFuseIntoTheSameBox)
{
    expect_near(detect(TTAConfig{}, std::make_unique<BrightDetector>(), bright_block()),
                {1, 1, 3, 3, 0.8f, 0});
}

/** @brief Tests the fusion of two differing views against the host reference. */
TEST(Small_TestTimeAugmentation, DifferingViewsFuseByScore)
{
    auto detector = std::make_unique<ListedDetector>(std::vector<std::vector<float>>{
        {1, 1, 3, 3, 0.8f, 0}, {4.5f, 1, 6.5f, 3, 0.6f, 0}});

    const float x1 = (0.8f * 1.0f + 0.6f * 1.5f) / 1.4f;
    const float x2 = (0.8f * 3.0f + 0.6f * 3.5f) / 1.4f;
    expect_near(detect(TTAConfig{}, std::move(detector), bright_block()),
                {x1, 1, x2, 3, 0.7f, 0});
}

/** @brief Tests that the softmax of a view and of its mirror are averaged. */
TEST(Small_TestTimeAugmentation, ClassProbabilitiesAreAveraged)
{
    const std::vector<float> pixels = {0.0f, std::log(3.0f)};

    expect_near(score(false, ScoreActivation::Softmax, pixels), {0.5f, 0.5f});
}

/** @brief Tests that a mirrored map is mirrored back before the average. */
TEST(Small_TestTimeAugmentation, DenseMapsAreAveragedInImagePositions)
{
    const std::vector<float> pixels = {0.0f, std::log(3.0f)};

    expect_near(score(true, ScoreActivation::Sigmoid, pixels), {0.5f, 0.75f});
}

/** @brief Tests that views that do not match the scales are refused. */
TEST(Small_TestTimeAugmentation, RefusesViewsThatDoNotMatchTheScales)
{
    const std::vector<float> pixels(32, 0.0f);
    const ImageBatch images{SushiRuntime::span<const float>(pixels.data(), pixels.size()), 1,
                            ImageSize{4, 8}, 1};
    std::vector<std::vector<float>> rows;

    SA_EXPECT_FAILURE(Vision::Inference::detect_with_views(
                          TTAConfig{}, images, {}, *Vision::Detect::make_fusion_box_merger(),
                          rows),
                      StatusCode::InvalidDescription, "one view each");
}
