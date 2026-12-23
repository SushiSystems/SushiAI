/**************************************************************************/
/* test_multi_scale_section.cpp                                           */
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
 * @file test_multi_scale_section.cpp
 * @brief Tests the "multi_scale" section and the size each batch of a run is trained at.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/training/multi_scale_section.hpp>

using namespace SushiAI;
using Vision::Training::count_batches_per_size;
using Vision::Training::draw_size_index;
using Vision::Training::MultiScaleSchedule;
using Vision::Training::read_multi_scale_section;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the section @p text states. */
    Config::Value section_of(const std::string& text)
    {
        return SaTest::require_value(Config::parse_json(text, "<test>"));
    }

    /** @brief Returns a schedule of three sizes that draws again every three batches. */
    MultiScaleSchedule three_sizes()
    {
        MultiScaleSchedule schedule;
        schedule.sizes = {{64, 64}, {96, 96}, {128, 128}};
        schedule.every = 3;
        return schedule;
    }
} // namespace

/** @brief Tests that the sizes are read in order and "every" defaults to 10. */
TEST(Small_MultiScaleSection, ReadsTheSizesAndDefaultsEveryToTen)
{
    const std::optional<MultiScaleSchedule> schedule = SaTest::require_value(
        read_multi_scale_section(section_of(R"({"sizes": [[320, 320], [256, 384]]})")));

    ASSERT_TRUE(schedule.has_value());
    ASSERT_EQ(schedule->sizes.size(), 2u);
    EXPECT_EQ(schedule->sizes[1].height, 256);
    EXPECT_EQ(schedule->sizes[1].width, 384);
    EXPECT_EQ(schedule->every, 10);
}

/** @brief Tests that a null section states no schedule. */
TEST(Small_MultiScaleSection, ReadsNothingFromANullSection)
{
    const std::optional<MultiScaleSchedule> schedule =
        SaTest::require_value(read_multi_scale_section(Config::Value()));

    EXPECT_FALSE(schedule.has_value());
}

/** @brief Tests that a size stated twice is refused. */
TEST(Small_MultiScaleSection, RefusesARepeatedSize)
{
    SA_EXPECT_FAILURE(
        read_multi_scale_section(section_of(R"({"sizes": [[64, 64], [64, 64]]})")),
        StatusCode::InvalidDescription, "64 by 64 twice");
}

/** @brief Tests that a section without a size is refused. */
TEST(Small_MultiScaleSection, RefusesNoSize)
{
    SA_EXPECT_FAILURE(read_multi_scale_section(section_of(R"({"sizes": []})")),
                      StatusCode::InvalidDescription, "names no size");
}

/** @brief Tests that a size of three extents is refused. */
TEST(Small_MultiScaleSection, RefusesASizeOfThreeExtents)
{
    SA_EXPECT_FAILURE(read_multi_scale_section(section_of(R"({"sizes": [[64, 64, 3]]})")),
                      StatusCode::InvalidDescription, "[height, width]");
}

/** @brief Tests that an "every" under 1 is refused. */
TEST(Small_MultiScaleSection, RefusesAnEveryOfZero)
{
    SA_EXPECT_FAILURE(
        read_multi_scale_section(section_of(R"({"sizes": [[64, 64]], "every": 0})")),
        StatusCode::InvalidDescription, "at least 1");
}

/** @brief Tests that the batches of one block draw one size. */
TEST(Small_MultiScaleSection, DrawsOneSizeForTheBatchesOfOneBlock)
{
    const MultiScaleSchedule schedule = three_sizes();

    for (std::uint64_t block = 0; block < 8; ++block)
    {
        const std::size_t first = draw_size_index(schedule, 7, block * 3);
        EXPECT_EQ(draw_size_index(schedule, 7, block * 3 + 2), first) << "block " << block;
    }
}

/** @brief Tests that the counts of a run are the draws of its batches. */
TEST(Small_MultiScaleSection, CountsTheBatchesEachSizeWasDrawnFor)
{
    const MultiScaleSchedule schedule = three_sizes();
    std::vector<std::uint64_t> drawn(3, 0);
    for (std::uint64_t batch = 0; batch < 20; ++batch)
        ++drawn[draw_size_index(schedule, 7, batch)];

    const std::vector<std::uint64_t> counted =
        SaTest::require_value(count_batches_per_size(schedule, 7, 20));

    EXPECT_EQ(counted, drawn);
}
