/**************************************************************************/
/* test_calibration_error.cpp                                             */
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
 * @file test_calibration_error.cpp
 * @brief Tests that the names of calibration_error.hpp are those of layers/train.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/language/training/calibration_error.hpp>

using namespace SushiAI;

/** @brief Tests that the deprecated language names are the train functions and constants. */
TEST(Small_LanguageTrainingCalibrationErrorNames, TheLanguageNamesAreTheTrainNames)
{
    EXPECT_EQ(Language::Training::K_CALIBRATION_BINS, Train::K_CALIBRATION_BINS);
    EXPECT_TRUE(&Language::Training::expected_calibration_error ==
                &Train::expected_calibration_error);
}
