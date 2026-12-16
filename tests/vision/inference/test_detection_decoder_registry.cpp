/**************************************************************************/
/* test_detection_decoder_registry.cpp                                    */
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
 * @file test_detection_decoder_registry.cpp
 * @brief Unit tests for DetectionDecoderRegistry registration and lookup.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/vision/inference/detection_decoder_registry.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        TEST(Small_DetectionDecoderRegistry, RegistersBuiltInDetectionDecoders)
        {
            DetectionDecoderRegistry registry;
            ASSERT_TRUE(register_detection_decoders(registry).is_ok());

            EXPECT_NE(registry.find("anchor_detection"), nullptr);
            EXPECT_NE(registry.find("anchor_free_detection"), nullptr);
            EXPECT_NE(registry.find("yolox_detection"), nullptr);

            auto yolox = registry.create("yolox_detection");
            ASSERT_TRUE(yolox.has_value());
            EXPECT_NE(yolox.value(), nullptr);

            auto missing = registry.create("no_such_decoder");
            EXPECT_FALSE(missing.has_value());
        }

        TEST(Small_DetectionDecoderRegistry, RefusesDuplicateRegistration)
        {
            DetectionDecoderRegistry registry;
            ASSERT_TRUE(register_detection_decoders(registry).is_ok());
            EXPECT_FALSE(register_detection_decoders(registry).is_ok());
        }

    } // namespace
} // namespace SushiAI::Vision::Inference
