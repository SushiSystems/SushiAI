/**************************************************************************/
/* test_mosaic_transform.cpp                                              */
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
 * @file test_mosaic_transform.cpp
 * @brief Tests that the mosaic stage joins the sample, its boxes and its mask with partners.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/in_memory_mask_source.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/imaging/mosaic_transform.hpp>
#include <support/imaging_images.hpp>
#include "partner_fixtures.hpp"
#include "transform_fixtures.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;
using SushiAI::Test::boxed_canvas;
using SushiAI::Test::copy_of;
using SushiAI::Test::count_bytes;
using SushiAI::Test::counted_image;
using SushiAI::Test::expect_same_image;
using SushiAI::Test::make_flat_image;
using SushiAI::Test::require_value;
using SushiAI::Test::FlatSource;
using SushiAI::Test::NextPartners;

/** @brief Tests that a certain mosaic keeps the image size and gathers partner boxes. */
TEST(Small_MosaicTransform, ACertainMosaicHoldsBoxesOfItsPartners)
{
    MosaicSettings settings;
    settings.probability = 1.0f;
    auto transform = require_value(MosaicTransform::make(settings, {16, 16}));
    const FlatSource source;
    NextPartners partners;
    const PartnerContext context{source, nullptr, partners, 0};
    SampleCanvas canvas;
    canvas.image = make_flat_image({16, 16}, 3, 20);
    canvas.labels.add(2, PixelBox{0.0f, 0.0f, 16.0f, 16.0f});
    canvas.original_size = {16, 16};
    canvas.loaded_size = {16, 16};
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, context, random));

    EXPECT_GE(canvas.labels.size(), 1u);
    EXPECT_LE(canvas.labels.size(), 4u);
}

/** @brief Tests that inside each box of a mosaic the mask holds the class of the box. */
TEST(Small_MosaicTransform, AMosaicMaskFollowsTheBoxes)
{
    MosaicSettings settings;
    settings.probability = 1.0f;
    auto transform = require_value(MosaicTransform::make(settings, {16, 16}));
    InMemorySampleSource source;
    InMemoryMaskSource masks;
    for (std::uint8_t class_id = 0; class_id < 4; ++class_id)
    {
        source.add(make_flat_image({16, 16}, 3, 20),
                   FileLabels({class_id}, {NormalizedBox{0.5f, 0.5f, 1.0f, 1.0f}}));
        masks.add(make_flat_image({16, 16}, 1, class_id));
    }
    NextPartners partners;
    const PartnerContext context{source, &masks, partners, 0};
    SampleCanvas canvas;
    canvas.image = make_flat_image({16, 16}, 3, 20);
    canvas.labels.add(0, PixelBox{0.0f, 0.0f, 16.0f, 16.0f});
    Image mask = make_flat_image({16, 16}, 1, 0);
    canvas.mask = &mask;
    canvas.mask_void_value = 255;
    canvas.original_size = {16, 16};
    canvas.loaded_size = {16, 16};
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, context, random));

    ASSERT_EQ(mask.size(), canvas.image.size());
    std::size_t compared = 0;
    for (std::size_t object = 0; object < canvas.labels.size(); ++object)
    {
        const PixelBox& box = canvas.labels.boxes()[object];
        for (auto y = static_cast<std::int32_t>(std::ceil(box.y1)); y + 1.0f <= box.y2; ++y)
            for (auto x = static_cast<std::int32_t>(std::ceil(box.x1)); x + 1.0f <= box.x2;
                 ++x, ++compared)
                EXPECT_EQ(mask.row(y)[x], canvas.labels.classes()[object])
                    << "pixel " << y << ", " << x;
    }
    EXPECT_GT(compared, 0u);
}
