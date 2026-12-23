/**************************************************************************/
/* jpeg_compression_transform.hpp                                         */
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
 * @file jpeg_compression_transform.hpp
 * @brief Declares the in-memory JPEG re-encoding of an image at a random quality.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Codecs
{
    /** @brief Holds the range of the encoder's quality. */
    struct JpegCompressionSettings
    {
        std::int32_t quality_min = 40; /**< Smallest quality, in [1, 100]. */
        std::int32_t quality_max = 95; /**< Largest quality, at most 100. */
    };

    /**
     * @brief Encodes an image to JPEG in memory and decodes it back into its own pixels.
     *
     * The compressed bytes reuse one buffer; libjpeg allocates its own state per call.
     */
    class JpegCompressionTransform final : public Imaging::PixelTransform
    {
        public:
            /**
             * @brief Builds the re-encoding.
             * @return The transform; InvalidDescription for a quality range outside [1, 100].
             */
            [[nodiscard]] static Result<std::unique_ptr<JpegCompressionTransform>> make(
                const JpegCompressionSettings& settings) noexcept;

            /** @brief Re-encodes a gray or RGB image; Incompatible for other channels. */
            [[nodiscard]] Status apply(Imaging::Image& image,
                                       Imaging::Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit JpegCompressionTransform(const JpegCompressionSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            JpegCompressionSettings settings_;

            /// @brief Holds the compressed bytes of the last image.
            std::vector<unsigned char> compressed_;
    };
} // namespace SushiAI::Vision::Codecs
