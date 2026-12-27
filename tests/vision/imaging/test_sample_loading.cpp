/**************************************************************************/
/* test_sample_loading.cpp                                                */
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
 * @file test_sample_loading.cpp
 * @brief Tests the decode and resize an image, its labels and its mask are loaded through.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/in_memory_mask_source.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>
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

/** @brief Tests that a sample reports its size on disk and fits within the asked size. */
TEST(Small_SampleLoading, ASampleReportsItsOriginalSize)
{
    const FlatSource source;
    LoadBuffers buffers;
    Image loaded;

    SA_ASSERT_OK_AND_ASSIGN(const LoadedSample sample,
                            load_resized_sample(source, 0, {8, 8}, buffers, loaded, "test"));

    EXPECT_EQ(sample.original_size, (ImageSize{16, 16}));
    EXPECT_EQ(loaded.size(), (ImageSize{8, 8}));
    EXPECT_EQ(sample.labels.size(), 1u);
}

/** @brief Tests that a one-channel image loads as RGB with three equal channels. */
TEST(Small_SampleLoading, AGrayImageLoadsAsRGB)
{
    InMemorySampleSource source;
    source.add(make_flat_image({8, 8}, 1, 77), FileLabels{});
    LoadBuffers buffers;
    Image loaded;

    SA_EXPECT_OK(load_resized_sample(source, 0, {8, 8}, buffers, loaded, "test"));

    ASSERT_EQ(loaded.channels(), K_RGB_CHANNELS);
    EXPECT_EQ(count_bytes(loaded, 77), loaded.byte_count());
}

/** @brief Tests that an image of neither one nor three channels is refused with its index. */
TEST(Small_SampleLoading, AnImageOfFourChannelsIsRefused)
{
    InMemorySampleSource source;
    source.add(make_flat_image({8, 8}, 4, 9), FileLabels{});
    LoadBuffers buffers;
    Image loaded;

    SA_EXPECT_FAILURE(load_resized_sample(source, 0, {8, 8}, buffers, loaded, "test"),
                      StatusCode::InvalidFile, "test", "4 channels", "image 0");
}

/** @brief Tests that a polygon keeps its vertices, in the pixels of the loaded image. */
TEST(Small_SampleLoading, APolygonIsCarriedAndGivesTheBox)
{
    InMemorySampleSource source;
    FileLabels labels;
    labels.add(5, NormalizedBox{0.5f, 0.5f, 0.5f, 0.5f},
               Polygon{Point{0.25f, 0.25f}, Point{0.75f, 0.25f}, Point{0.5f, 0.75f}});
    source.add(make_flat_image({32, 32}, 3, 1), labels);
    LoadBuffers buffers;
    Image loaded;

    SA_ASSERT_OK_AND_ASSIGN(const LoadedSample sample,
                            load_resized_sample(source, 0, {32, 32}, buffers, loaded, "test"));

    ASSERT_EQ(sample.labels.size(), 1u);
    EXPECT_EQ(sample.labels.classes()[0], 5);
    EXPECT_EQ(sample.labels.boxes()[0].x1, 8.0f);
    EXPECT_EQ(sample.labels.boxes()[0].y1, 8.0f);
    EXPECT_EQ(sample.labels.boxes()[0].x2, 24.0f);
    EXPECT_EQ(sample.labels.boxes()[0].y2, 24.0f);
    ASSERT_EQ(sample.labels.outlines()[0][0].size(), 3u);
    EXPECT_EQ(sample.labels.outlines()[0][0][0].x, 8.0f);
    EXPECT_EQ(sample.labels.outlines()[0][0][0].y, 8.0f);
    EXPECT_EQ(sample.labels.outlines()[0][0][1].x, 24.0f);
    EXPECT_EQ(sample.labels.outlines()[0][0][1].y, 8.0f);
    EXPECT_EQ(sample.labels.outlines()[0][0][2].x, 16.0f);
    EXPECT_EQ(sample.labels.outlines()[0][0][2].y, 24.0f);
}

/** @brief Tests that a mask with several channels is refused. */
TEST(Small_SampleLoading, AMaskOfSeveralChannelsIsRefused)
{
    InMemoryMaskSource masks;
    masks.add(make_flat_image({8, 8}, K_RGB_CHANNELS, 0));
    Image decoded;
    Image mask;

    SA_EXPECT_FAILURE(load_resized_mask(masks, 0, {8, 8}, decoded, mask, "test"),
                      StatusCode::Incompatible, "test", "3 channels");
}

/** @brief Tests that a mask that fails to load returns the failure of its source. */
TEST(Small_SampleLoading, AMaskThatCannotBeLoadedIsTheSourcesFailure)
{
    InMemoryMaskSource masks;
    masks.add(make_flat_image({8, 8}, 1, 0));
    masks.fail_load_of(0, Status::from_message(StatusCode::InvalidFile, []()
    {
        return std::string("mask 0 is unreadable");
    }));
    Image decoded;
    Image mask;

    SA_EXPECT_FAILURE(load_resized_mask(masks, 0, {8, 8}, decoded, mask, "test"),
                      StatusCode::InvalidFile, "mask 0 is unreadable");
}
