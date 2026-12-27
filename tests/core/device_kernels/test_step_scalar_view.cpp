/**************************************************************************/
/* test_step_scalar_view.cpp                                              */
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
 * @file test_step_scalar_view.cpp
 * @brief Tests that a kernel reads each step scalar in its own element type.
 * @author Mustafa Garip
 */

#include <array>

#include <gtest/gtest.h>

#include <SushiAI/device_kernels/step_scalar_view.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Holds two scalars float32 has to round. */
            constexpr std::array<double, 2> K_PRECISE{0.1, 0.999};

            /** @brief Holds the same scalars rounded to float32. */
            constexpr std::array<float, 2> K_SINGLE{0.1f, 0.999f};
        } // namespace

        TEST(Small_StepScalarView, ADoubleReadGivesTheScalarAsItWasGiven)
        {
            const StepScalarView view(K_SINGLE.data(), K_PRECISE.data());

            EXPECT_EQ(view.at<double>(0), 0.1);
            EXPECT_EQ(view.at<double>(1), 0.999);
        }

        TEST(Small_StepScalarView, AFloatReadGivesTheRoundedScalarWithoutTheFloat64Copy)
        {
            const StepScalarView view(K_SINGLE.data(), nullptr);

            EXPECT_EQ(view.at<float>(0), 0.1f);
            EXPECT_EQ(view.at<float>(1), 0.999f);
        }
    } // namespace DeviceKernels
} // namespace SushiAI
