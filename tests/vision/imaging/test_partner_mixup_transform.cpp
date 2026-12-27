/**************************************************************************/
/* test_partner_mixup_transform.cpp                                       */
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
 * @file test_partner_mixup_transform.cpp
 * @brief Tests the blend weight, the letterboxed partner and the joined labels of MixUp.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/dataset_partners.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>
#include <support/imaging_images.hpp>
#include "partner_fixtures.hpp"
#include "transform_fixtures.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;
using SushiAI::Test::count_bytes;
using SushiAI::Test::FlatSource;
using SushiAI::Test::make_flat_image;
using SushiAI::Test::NextPartners;
using SushiAI::Test::require_value;

namespace
{
    /** @brief Returns a flat 16 by 16 canvas of a level with one box of class 1. */
    SampleCanvas flat_canvas(std::uint8_t level)
    {
        SampleCanvas canvas;
        canvas.image = make_flat_image({16, 16}, 3, level);
        canvas.labels.add(1, PixelBox{1.0f, 1.0f, 5.0f, 4.0f});
        canvas.original_size = {16, 16};
        canvas.loaded_size = {16, 16};
        return canvas;
    }

    /** @brief Returns the middle one of three uniform draws. */
    double middle_of_three(Random& random)
    {
        std::array<float, 3> draws{random.uniform(), random.uniform(), random.uniform()};
        std::sort(draws.begin(), draws.end());
        return draws[1];
    }

    /** @brief Returns round(weight * sample + (1 - weight) * partner). */
    std::uint8_t blend_of(double weight, double sample, double partner)
    {
        return static_cast<std::uint8_t>(
            std::floor(weight * sample + (1.0 - weight) * partner + 0.5));
    }

    /** @brief Returns settings with a shape. */
    PartnerMixUpSettings with_shape(std::int32_t shape)
    {
        PartnerMixUpSettings settings;
        settings.shape = shape;
        return settings;
    }

    /** @brief Holds one shape that make() refuses. */
    struct ShapeRow
    {
        const char* name;   /**< The parameter's name. */
        std::int32_t shape; /**< The shape. */
    };

    /** @brief Runs each shape outside [1, 256]. */
    class Small_PartnerMixUpShape : public ::testing::TestWithParam<ShapeRow>
    {
    };
} // namespace

/** @brief Tests that the partner's objects follow the sample's, both unchanged in size. */
TEST(Small_PartnerMixUpTransform, BothImagesKeepTheirBoxes)
{
    auto transform = require_value(PartnerMixUpTransform::make(PartnerMixUpSettings{}));
    const FlatSource source;
    NextPartners partners;
    SampleCanvas canvas = flat_canvas(220);
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, PartnerContext{source, nullptr, partners, 0}, random));

    EXPECT_EQ(canvas.labels.classes(), (std::vector<std::int32_t>{1, 2}));
    EXPECT_EQ(canvas.labels.boxes()[0].x2, 5.0f);
    EXPECT_EQ(canvas.labels.boxes()[1].x1, 0.0f);
    EXPECT_EQ(canvas.labels.boxes()[1].x2, 16.0f);
}

/** @brief Tests that the default weight is the middle one of three draws after the partners. */
TEST(Small_PartnerMixUpTransform, TheDefaultWeightIsTheMiddleOfThreeDraws)
{
    auto transform = require_value(PartnerMixUpTransform::make(PartnerMixUpSettings{}));
    const FlatSource source;
    const std::unique_ptr<DatasetPartners> partners = require_value(DatasetPartners::make(8));
    SampleCanvas canvas = flat_canvas(220);
    Random random(11);
    Random replay(11);

    SA_EXPECT_OK(transform->apply(canvas, PartnerContext{source, nullptr, *partners, 0}, random));

    const std::uint32_t partner = replay.index(8);
    static_cast<void>(replay.index(8));
    static_cast<void>(replay.index(8));
    const double weight = middle_of_three(replay);
    EXPECT_EQ(random, replay);
    EXPECT_EQ(count_bytes(canvas.image, blend_of(weight, 220.0, 20.0 + partner)),
              canvas.image.byte_count());
}

/** @brief Tests that a shape of 1 takes one draw as the weight. */
TEST(Small_PartnerMixUpTransform, AShapeOfOneTakesOneDrawAsTheWeight)
{
    auto transform = require_value(PartnerMixUpTransform::make(with_shape(1)));
    const FlatSource source;
    NextPartners partners;
    SampleCanvas canvas = flat_canvas(220);
    Random random(5);
    Random replay(5);

    SA_EXPECT_OK(transform->apply(canvas, PartnerContext{source, nullptr, partners, 0}, random));

    const double weight = replay.uniform();
    EXPECT_EQ(random, replay);
    EXPECT_EQ(count_bytes(canvas.image, blend_of(weight, 220.0, 21.0)), canvas.image.byte_count());
}

/** @brief Tests that a partner of another shape is letterboxed and its labels move with it. */
TEST(Small_PartnerMixUpTransform, APartnerOfAnotherShapeIsLetterboxedWithItsLabels)
{
    PartnerMixUpSettings settings;
    settings.fill_value = 40;
    auto transform = require_value(PartnerMixUpTransform::make(settings));
    FileLabels labels;
    labels.add(6, NormalizedBox{0.5f, 0.5f, 1.0f, 1.0f},
               Polygon{Point{0.0f, 0.0f}, Point{1.0f, 0.0f}, Point{0.5f, 1.0f}});
    InMemorySampleSource source;
    source.add(make_flat_image({8, 16}, 3, 200), labels);
    const std::unique_ptr<DatasetPartners> partners = require_value(DatasetPartners::make(1));
    SampleCanvas canvas = flat_canvas(100);
    Random random(5);
    Random replay(5);

    SA_EXPECT_OK(transform->apply(canvas, PartnerContext{source, nullptr, *partners, 0}, random));

    // An 8 by 16 partner on a 16 by 16 canvas leaves four rows above it and four below.
    static_cast<void>(replay.index(1));
    static_cast<void>(replay.index(1));
    static_cast<void>(replay.index(1));
    const double weight = middle_of_three(replay);
    EXPECT_EQ(canvas.image.row(3)[0], blend_of(weight, 100.0, 40.0));
    EXPECT_EQ(canvas.image.row(4)[0], blend_of(weight, 100.0, 200.0));
    EXPECT_EQ(canvas.image.row(11)[0], blend_of(weight, 100.0, 200.0));
    EXPECT_EQ(canvas.image.row(12)[0], blend_of(weight, 100.0, 40.0));
    ASSERT_EQ(canvas.labels.size(), 2u);
    EXPECT_EQ(canvas.labels.boxes()[1].y1, 4.0f);
    EXPECT_EQ(canvas.labels.boxes()[1].y2, 12.0f);
    ASSERT_EQ(canvas.labels.outlines()[1][0].size(), 3u);
    EXPECT_EQ(canvas.labels.outlines()[1][0][2].x, 8.0f);
    EXPECT_EQ(canvas.labels.outlines()[1][0][2].y, 12.0f);
}

/** @brief Tests that a sample with a mask is refused before a draw. */
TEST(Small_PartnerMixUpTransform, ASampleWithAMaskIsRefused)
{
    auto transform = require_value(PartnerMixUpTransform::make(PartnerMixUpSettings{}));
    const FlatSource source;
    NextPartners partners;
    SampleCanvas canvas = flat_canvas(220);
    Image mask = make_flat_image({16, 16}, 1, 3);
    canvas.mask = &mask;
    Random random(5);
    SampleContent boxes;
    boxes.boxes = true;
    SampleContent masks;
    masks.masks = true;

    SA_EXPECT_FAILURE(
        transform->apply(canvas, PartnerContext{source, nullptr, partners, 0}, random),
        StatusCode::Unsupported, "PartnerMixUpTransform", "mask");
    EXPECT_EQ(random, Random(5));
    SA_EXPECT_FAILURE(transform->check_content(masks), StatusCode::Unsupported, "mask");
    SA_EXPECT_OK(transform->check_content(boxes));
}

/** @brief Tests that a shape outside [1, 256] is refused. */
TEST_P(Small_PartnerMixUpShape, AShapeOutsideItsRangeIsRefused)
{
    SA_EXPECT_FAILURE(PartnerMixUpTransform::make(with_shape(GetParam().shape)),
                      StatusCode::InvalidDescription, "PartnerMixUpTransform", "shape");
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_PartnerMixUpShape,
                         ::testing::Values(ShapeRow{"Zero", 0}, ShapeRow{"Negative", -1},
                                           ShapeRow{"AboveTheLargest", 257}),
                         [](const ::testing::TestParamInfo<ShapeRow>& info)
                         {
                             return info.param.name;
                         });

/** @brief Tests that the default shape is 2 and the largest shape is taken. */
TEST(Small_PartnerMixUpTransform, TheDefaultShapeIsTwoAndTheLargestIsTaken)
{
    EXPECT_EQ(PartnerMixUpSettings{}.shape, 2);
    SA_EXPECT_OK(PartnerMixUpTransform::make(with_shape(256)));
}
