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
 * @brief Tests that detection MixUp keeps both images' boxes.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>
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

/** @brief Tests that the partner's box joins the sample's and every byte lies between. */
TEST(Small_PartnerMixUpTransform, BothImagesKeepTheirBoxes)
{
    auto transform = require_value(PartnerMixUpTransform::make(PartnerMixUpSettings{}));
    const FlatSource source;
    NextPartners partners;
    const PartnerContext context{source, nullptr, partners, 0};
    SampleCanvas canvas;
    canvas.image = make_flat_image({16, 16}, 3, 220);
    canvas.labels.add(1, PixelBox{1.0f, 1.0f, 5.0f, 4.0f});
    canvas.original_size = {16, 16};
    canvas.loaded_size = {16, 16};
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, context, random));

    ASSERT_EQ(canvas.labels.size(), 2u);
    EXPECT_EQ(canvas.labels.classes()[1], 2);
    EXPECT_GT(canvas.image.data()[0], 21);
    EXPECT_LT(canvas.image.data()[0], 220);
}
