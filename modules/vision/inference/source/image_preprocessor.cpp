/**************************************************************************/
/* image_preprocessor.cpp                                                 */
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
 * @file image_preprocessor.cpp
 * @brief Implements ImagePreprocessor.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/image_preprocessor.hpp>

#include <algorithm>
#include <cstring>

#include <SushiAI/vision/imaging/darknet_letterbox.hpp>
#include <SushiAI/vision/imaging/letterbox.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Channel count for colour-swappable RGB/BGR frames. */
        constexpr std::int32_t K_COLOUR_CHANNELS = 3;

        /** @brief Parses a model's input_fit string into a FitMode. */
        [[nodiscard]] Result<FitMode> parse_fit_mode(std::string_view fit) noexcept
        {
            if (fit.empty() || fit == Config::K_FIT_LETTERBOX)
                return FitMode::Letterbox;
            if (fit == Config::K_FIT_RESIZE)
                return FitMode::Resize;
            if (fit == Config::K_FIT_DARKNET_LETTERBOX)
                return FitMode::DarknetLetterbox;
            return Status::from_message(StatusCode::InvalidDescription, [&]()
            {
                return std::string("unknown model input fit '") + std::string(fit) + "'";
            });
        }
    } // namespace

    ImagePreprocessor::ImagePreprocessor(Imaging::ImageSize target, std::int32_t channels,
                                         FitMode fit,
                                         const Config::InputNormalise& normalise) noexcept
        : target_(target), channels_(channels), fit_(fit), normalise_(normalise)
    {
        for (std::size_t c = 0; c < Config::K_NORMALISE_CHANNELS; ++c)
        {
            for (std::size_t level = 0; level < K_LEVELS; ++level)
            {
                const double scaled = static_cast<double>(level) * normalise_.scale;
                tables_[c][level] =
                    static_cast<float>((scaled - normalise_.mean[c]) / normalise_.deviation[c]);
            }
        }
    }

    Result<ImagePreprocessor> ImagePreprocessor::make(
        Imaging::ImageSize target, std::int32_t channels, FitMode fit,
        const Config::InputNormalise& normalise) noexcept
    {
        SA_FAIL_IF(!Imaging::is_valid_size(target), StatusCode::InvalidDescription,
                   "preprocessor target {} by {} is outside image bounds", target.height,
                   target.width);
        SA_FAIL_IF(!Imaging::is_valid_channel_count(channels), StatusCode::InvalidDescription,
                   "preprocessor channels {} must be in [1, {}]", channels,
                   Imaging::K_MAX_CHANNELS);
        SA_FAIL_IF(channels != K_COLOUR_CHANNELS && normalise.colours_differ(),
                   StatusCode::InvalidDescription,
                   "preprocessor has {} channels; colour normalisation requires {}", channels,
                   K_COLOUR_CHANNELS);
        return ImagePreprocessor(target, channels, fit, normalise);
    }

    Result<ImagePreprocessor> ImagePreprocessor::from_model(const Config::ModelSpec& model) noexcept
    {
        SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                   "vision inference requires a rank-3 [H, W, C] input shape; got {}",
                   model.input_shape.to_string());
        SA_TRY_ASSIGN(const FitMode fit, parse_fit_mode(model.input_fit));
        const Imaging::ImageSize target{static_cast<std::int32_t>(model.input_shape[0]),
                                        static_cast<std::int32_t>(model.input_shape[1])};
        const auto channels = static_cast<std::int32_t>(model.input_shape[2]);
        const Config::InputNormalise normalise =
            model.input_normalise.value_or(Config::InputNormalise{});
        return make(target, channels, fit, normalise);
    }

    std::size_t ImagePreprocessor::output_elements() const noexcept
    {
        return static_cast<std::size_t>(target_.height) * static_cast<std::size_t>(target_.width) *
               static_cast<std::size_t>(channels_);
    }

    Result<Imaging::FitTransform> ImagePreprocessor::preprocess(
        const FrameView& frame, SushiRuntime::span<float> output) noexcept
    {
        SA_FAIL_IF(frame.data == nullptr, StatusCode::InvalidDescription,
                   "frame data pointer is null");
        SA_FAIL_IF(!Imaging::is_valid_size(frame.size()), StatusCode::InvalidDescription,
                   "frame size {} by {} is outside image bounds", frame.height, frame.width);
        SA_FAIL_IF(frame.channels != channels_, StatusCode::Incompatible,
                   "frame has {} channels; model expects {}", frame.channels, channels_);
        const std::size_t packed_row = frame.packed_row_bytes();
        const std::size_t stride = frame.effective_stride();
        SA_FAIL_IF(stride < packed_row, StatusCode::InvalidDescription,
                   "frame row stride {} is smaller than packed row bytes {}", stride, packed_row);
        SA_FAIL_IF(output.size() != output_elements(), StatusCode::Incompatible,
                   "output buffer holds {} floats; preprocessor requires {}", output.size(),
                   output_elements());

        Imaging::ImageView source;
        if (stride == packed_row)
        {
            source = Imaging::ImageView(frame.data, frame.size(), frame.channels);
        }
        else
        {
            packed_.reset(frame.size(), frame.channels);
            for (std::int32_t y = 0; y < frame.height; ++y)
            {
                std::memcpy(packed_.row(y), frame.data + static_cast<std::size_t>(y) * stride,
                            packed_row);
            }
            source = packed_.view();
        }

        Imaging::FitTransform transform;
        if (fit_ == FitMode::Resize)
        {
            SA_TRY(Imaging::resize_bilinear(source, target_, fitted_));
            transform = Imaging::resize_transform(source.size(), target_);
        }
        else if (fit_ == FitMode::Letterbox)
        {
            const Imaging::LetterboxSettings settings{};
            SA_TRY_ASSIGN(const Imaging::LetterboxPlan plan,
                          Imaging::plan_letterbox(settings, source.size(), target_));
            Imaging::apply_letterbox(source, plan, fitted_);
            transform = Imaging::letterbox_transform(plan);
        }
        else
        {
            SA_TRY_ASSIGN(const Imaging::DarknetLetterboxPlan plan,
                          Imaging::plan_darknet_letterbox(source.size(), target_));
            Imaging::apply_darknet_letterbox(source, plan, fitted_);
            transform = Imaging::darknet_letterbox_transform(plan);
        }

        const bool source_is_bgr =
            (channels_ == K_COLOUR_CHANNELS && frame.format == PixelFormat::Bgr8);
        const bool target_is_bgr =
            (channels_ == K_COLOUR_CHANNELS && normalise_.channels == Config::ChannelOrder::Bgr);
        const bool swap_rb = (source_is_bgr != target_is_bgr);

        std::array<std::size_t, Imaging::K_MAX_CHANNELS> source_channel{};
        for (std::size_t c = 0; c < static_cast<std::size_t>(channels_); ++c)
            source_channel[c] = swap_rb ? (Config::K_NORMALISE_CHANNELS - 1 - c) : c;

        const std::size_t pixels =
            static_cast<std::size_t>(target_.height) * static_cast<std::size_t>(target_.width);
        const auto ch = static_cast<std::size_t>(channels_);
        const std::uint8_t* bytes = fitted_.data();
        float* dst = output.data();

        for (std::size_t p = 0; p < pixels; ++p)
        {
            for (std::size_t c = 0; c < ch; ++c)
            {
                const std::size_t table = std::min(c, Config::K_NORMALISE_CHANNELS - 1);
                dst[c] = tables_[table][bytes[source_channel[c]]];
            }
            bytes += ch;
            dst += ch;
        }

        return transform;
    }

} // namespace SushiAI::Vision::Inference
