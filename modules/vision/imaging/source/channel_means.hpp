/**************************************************************************/
/* channel_means.hpp                                                      */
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
 * @file channel_means.hpp
 * @brief Declares the rounded mean byte of each channel of an image.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Returns the rounded mean of every channel; entries past the channels are 0. */
    [[nodiscard]] std::array<std::uint8_t, K_MAX_CHANNELS> channel_means(ImageView source) noexcept;
} // namespace SushiAI::Vision::Imaging::Detail
