/**************************************************************************/
/* test_metric_sink.cpp                                                   */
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
 * @file test_metric_sink.cpp
 * @brief Tests the names a record of an epoch carries and what a default record holds.
 * @author Mustafa Garip
 * @see tests/layers/train/test_metric_sink.md
 */

#include <gtest/gtest.h>

#include <SushiAI/train/metric_sink.hpp>

using namespace SushiAI;

/** @brief Tests that the splits and the loss are named as a sink file spells them. */
TEST(Small_MetricSink, TheSplitsAndTheLossAreNamedAsAFileSpellsThem)
{
    EXPECT_EQ(Train::K_TRAIN_SPLIT, "train");
    EXPECT_EQ(Train::K_VALIDATION_SPLIT, "validation");
    EXPECT_EQ(Train::K_LOSS_COLUMN, "loss");
}

/** @brief Tests that a default record carries no loss and no metric. */
TEST(Small_MetricSink, ADefaultRecordCarriesNoLossAndNoMetric)
{
    const Train::MetricRecord record;

    EXPECT_FALSE(record.loss.has_value());
    EXPECT_TRUE(record.metrics.empty());
    EXPECT_EQ(record.epoch, 0);
    EXPECT_EQ(record.updates, 0);
}
