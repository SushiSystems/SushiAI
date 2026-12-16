/**************************************************************************/
/* image_preprocessor.hpp                                                 */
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
 * @file image_preprocessor.hpp
 * @brief Declares ImagePreprocessor for fitting and normalising raw 8-bit frames.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/input_normalise.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/imaging/fit_transform.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/inference/frame_view.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Selects how a source frame is fitted to a model's input size. */
    enum class FitMode : std::uint8_t
    {
        Resize = 0,           /**< Stretches each axis independently. */
        Letterbox = 1,        /**< Aspect-preserving resize with centred 114 padding. */
        DarknetLetterbox = 2, /**< Darknet aspect-preserving resize with 128 padding. */
    };

    /**
     * @brief Fits a strided 8-bit frame to a model's input dimensions and writes normalised
     *        float32 NHWC values into a caller-supplied buffer.
     *
     * Reuses internal 8-bit scratch buffers across calls so steady-state video frames perform no
     * heap allocations.
     */
    class ImagePreprocessor final
    {
        public:
            /**
             * @brief Constructs a preprocessor for @p target, @p channels, @p fit and @p normalise.
             * @return The preprocessor, or InvalidDescription when @p target, @p channels or
             *         @p fit is invalid.
             */
            [[nodiscard]] static Result<ImagePreprocessor> make(
                Imaging::ImageSize target, std::int32_t channels, FitMode fit,
                const Config::InputNormalise& normalise = {}) noexcept;

            /**
             * @brief Constructs a preprocessor from the input fields of @p model.
             * @return The preprocessor, or InvalidDescription when @p model does not declare a
             *         valid `[H, W, C]` image input or names an unknown fit.
             */
            [[nodiscard]] static Result<ImagePreprocessor> from_model(
                const Config::ModelSpec& model) noexcept;

            /**
             * @brief Fits @p frame and writes `[H, W, C]` float32 values into @p output.
             * @param output Must hold exactly target.height * target.width * channels floats.
             * @return The FitTransform mapping fitted pixels back to @p frame, or
             *         InvalidDescription for null data, mismatched channels, invalid stride or
             *         output size.
             */
            [[nodiscard]] Result<Imaging::FitTransform> preprocess(
                const FrameView& frame, SushiRuntime::span<float> output) noexcept;

            /** @brief Returns the target model input height and width. */
            [[nodiscard]] Imaging::ImageSize target_size() const noexcept { return target_; }

            /** @brief Returns the expected channel count. */
            [[nodiscard]] std::int32_t channels() const noexcept { return channels_; }

            /** @brief Returns the element count required in the float32 output buffer. */
            [[nodiscard]] std::size_t output_elements() const noexcept;

        private:
            /** @brief Number of 8-bit pixel levels. */
            static constexpr std::size_t K_LEVELS = 256;

            /** @brief Stores validated parameters and builds the per-channel lookup tables. */
            ImagePreprocessor(Imaging::ImageSize target, std::int32_t channels, FitMode fit,
                              const Config::InputNormalise& normalise) noexcept;

            /** @brief Target height and width in pixels. */
            Imaging::ImageSize target_{};

            /** @brief Expected channel count. */
            std::int32_t channels_ = 0;

            /** @brief Selected image fit mode. */
            FitMode fit_ = FitMode::Letterbox;

            /** @brief Target channel order and scale/mean/deviation. */
            Config::InputNormalise normalise_{};

            /** @brief Lookup table per output channel: (level * scale - mean) / deviation. */
            std::array<std::array<float, K_LEVELS>, Config::K_NORMALISE_CHANNELS> tables_{};

            /** @brief Reusable tightly-packed staging buffer for strided inputs. */
            Imaging::Image packed_;

            /** @brief Reusable fitted 8-bit image before float conversion. */
            Imaging::Image fitted_;
    };

} // namespace SushiAI::Vision::Inference
