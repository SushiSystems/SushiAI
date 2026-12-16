/**************************************************************************/
/* test_host_readback.cpp                                                 */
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
 * @file test_host_readback.cpp
 * @brief Unit tests for Vision::Inference::HostReadback initial state and empty refresh.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/vision/inference/host_readback.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        TEST(Small_VisionHostReadback, DefaultConstructedRefreshesAndClearsCleanly)
        {
            HostReadback readback;
            EXPECT_TRUE(readback.refresh().is_ok());
            readback.clear();
            EXPECT_TRUE(readback.refresh().is_ok());
        }
    } // namespace
} // namespace SushiAI::Vision::Inference
