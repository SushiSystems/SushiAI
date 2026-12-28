/**************************************************************************/
/* test_mosaic9_transform.cpp                                             */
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
 * @file test_mosaic9_transform.cpp
 * @brief Tests that the nine-tile mosaic keeps the size and its boxes inside.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/mosaic9_transform.hpp>
#include <SushiAI/vision/imaging/partner_source.hpp>
#include <SushiAI/vision/imaging/random.hpp>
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

namespace
{
    /** @brief Counts how often a transform asks for partners. */
    class CountingPartners final : public PartnerSource
    {
        public:
            [[nodiscard]] MosaicPartners choose(std::size_t, Random&) override
            {
                ++calls;
                return {1, 2, 3};
            }

            /** @brief Counts the calls of choose(). */
            int calls = 0;
    };
} // namespace

/** @brief Tests that a closed gate is the one draw and asks for no partner. */
TEST(Small_Mosaic9Transform, AClosedGateDrawsOnceAndAsksForNoPartner)
{
    MosaicSettings settings;
    settings.probability = 0.0f;
    auto transform = require_value(Mosaic9Transform::make(settings, {16, 16}));
    const FlatSource source;
    CountingPartners partners;
    const PartnerContext context{source, nullptr, partners, 0};
    SampleCanvas canvas = boxed_canvas({16, 16});
    Random random(7);
    Random gate(7);

    SA_EXPECT_OK(transform->apply(canvas, context, random));

    static_cast<void>(gate.bernoulli(0.0f));
    EXPECT_EQ(random, gate);
    EXPECT_EQ(partners.calls, 0);
    EXPECT_EQ(canvas.image.size(), (ImageSize{16, 16}));
}

/** @brief Tests that nine tiles give one image of twice each side, boxes inside it. */
TEST(Small_Mosaic9Transform, TheOutputIsTwiceEachSideAndBoxesInside)
{
    MosaicSettings settings;
    settings.probability = 1.0f;
    auto transform = require_value(Mosaic9Transform::make(settings, {16, 16}));
    const FlatSource source;
    NextPartners partners;
    const PartnerContext context{source, nullptr, partners, 0};
    SampleCanvas canvas = boxed_canvas({16, 16});
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, context, random));

    EXPECT_EQ(canvas.image.size(), (ImageSize{32, 32}));
    EXPECT_TRUE(SushiAI::Test::boxes_inside(canvas));
}
