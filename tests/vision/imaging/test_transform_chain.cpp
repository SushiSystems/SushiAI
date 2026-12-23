/**************************************************************************/
/* test_transform_chain.cpp                                               */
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
 * @file test_transform_chain.cpp
 * @brief Tests the gates of the transform chain.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>
#include <SushiAI/vision/imaging/vertical_flip_transform.hpp>
#include <support/imaging_images.hpp>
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

/** @brief Returns a chain of one certain vertical flip under @p gate. */
TransformChain flip_chain(const StageGate& gate)
{
    TransformChain chain(StreamPolicy::Shared);
    auto flip = require_value(VerticalFlipTransform::make(1.0f));
    SA_EXPECT_OK(
        chain.add(AnyTransform(std::unique_ptr<SpatialTransform>(std::move(flip))), gate));
    return chain;
}

/** @brief Tests that a stage past its end epoch does not run. */
TEST(Small_TransformChain, AStagePastItsEndEpochDoesNotRun)
{
    StageGate gate;
    gate.end_epoch = 2;
    TransformChain chain = flip_chain(gate);
    SampleCanvas canvas = boxed_canvas({8, 8});
    const Image before = copy_of(canvas.image);
    SampleDraw draw;
    draw.epoch = 5;

    SA_EXPECT_OK(chain.apply(canvas, nullptr, draw));

    expect_same_image(canvas.image, before);
}
