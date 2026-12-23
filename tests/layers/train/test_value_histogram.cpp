/**************************************************************************/
/* test_value_histogram.cpp                                               */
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
 * @file test_value_histogram.cpp
 * @brief Tests the ranges a calibration reads from its activation counts.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/train/value_histogram.hpp>

using namespace SushiAI;
using Train::RangeMethod;

namespace
{
    /** @brief Returns the whole numbers from @p first to @p last. */
    std::vector<double> whole(int first, int last)
    {
        std::vector<double> values;
        for (int i = first; i <= last; ++i)
            values.push_back(i);
        return values;
    }
} // namespace

/** @brief Tests that the minimum and maximum hold over batches that widen the range. */
TEST(Small_ValueHistogram, KeepsTheExtremesOfEveryBatch)
{
    Train::ValueHistogram histogram;
    histogram.add(whole(0, 10));
    histogram.add(whole(-30, 4));

    const Train::ValueRange range = histogram.range(RangeMethod::MinMax, 100.0);

    EXPECT_EQ(range.low, -30.0);
    EXPECT_EQ(range.high, 10.0);
    EXPECT_EQ(histogram.count(), 46);
}

/** @brief Tests that a percentile leaves outliers beyond the range. */
TEST(Small_ValueHistogram, APercentileLeavesTheOutliersOut)
{
    Train::ValueHistogram histogram;
    std::vector<double> values = whole(0, 999);
    values.push_back(100000.0);
    histogram.add(values);

    const Train::ValueRange range = histogram.range(RangeMethod::Percentile, 99.0);

    // The bins are 48.8 wide once the outlier widens them; 1 percent of 1001 is 10 values.
    EXPECT_NEAR(range.high, 990.0, 50.0);
    EXPECT_LT(range.low, 50.0);
}
