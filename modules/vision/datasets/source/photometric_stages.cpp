/**************************************************************************/
/* photometric_stages.cpp                                                 */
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
 * @file photometric_stages.cpp
 * @brief Implements the compose rows of the colour, blur, noise, tone and compression transforms.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <utility>

#include <SushiAI/vision/codecs/jpeg_compression_transform.hpp>
#include <SushiAI/vision/imaging/clahe_transform.hpp>
#include <SushiAI/vision/imaging/color_jitter_transform.hpp>
#include <SushiAI/vision/imaging/gaussian_blur_transform.hpp>
#include <SushiAI/vision/imaging/grayscale_transform.hpp>
#include <SushiAI/vision/imaging/motion_blur_transform.hpp>
#include <SushiAI/vision/imaging/sensor_noise_transform.hpp>
#include <SushiAI/vision/imaging/sharpness_transform.hpp>
#include <SushiAI/vision/imaging/tone_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        [[nodiscard]] Result<Imaging::AnyTransform> make_color_jitter(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::ColorJitterSettings settings;
            SA_TRY_ASSIGN(settings.brightness, params.real("brightness", settings.brightness));
            SA_TRY_ASSIGN(settings.contrast, params.real("contrast", settings.contrast));
            SA_TRY_ASSIGN(settings.saturation, params.real("saturation", settings.saturation));
            SA_TRY_ASSIGN(settings.hue, params.real("hue", settings.hue));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ColorJitterTransform> made,
                          Imaging::ColorJitterTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_gaussian_blur(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::GaussianBlurSettings settings;
            SA_TRY_ASSIGN(settings.sigma_min, params.real("sigma_min", settings.sigma_min));
            SA_TRY_ASSIGN(settings.sigma_max, params.real("sigma_max", settings.sigma_max));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::GaussianBlurTransform> made,
                          Imaging::GaussianBlurTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_motion_blur(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::MotionBlurSettings settings;
            SA_TRY_ASSIGN(settings.length_max,
                          params.whole("length_max", settings.length_max));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::MotionBlurTransform> made,
                          Imaging::MotionBlurTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_sensor_noise(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::SensorNoiseSettings settings;
            SA_TRY_ASSIGN(settings.gaussian_max,
                          params.real("gaussian_max", settings.gaussian_max));
            SA_TRY_ASSIGN(settings.shot_max, params.real("shot_max", settings.shot_max));
            SA_TRY_ASSIGN(settings.salt_pepper_max,
                          params.real("salt_pepper_max", settings.salt_pepper_max));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::SensorNoiseTransform> made,
                          Imaging::SensorNoiseTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        /** @brief Builds a tone curve of one operation, reading the ranges every curve has. */
        [[nodiscard]] Result<Imaging::AnyTransform> make_tone(const StageRequest& request,
                                                              Imaging::ToneOperation operation)
        {
            const StageParams params(request.section, request.context);
            Imaging::ToneSettings settings;
            settings.operation = operation;
            SA_TRY_ASSIGN(settings.gamma_min, params.real("gamma_min", settings.gamma_min));
            SA_TRY_ASSIGN(settings.gamma_max, params.real("gamma_max", settings.gamma_max));
            SA_TRY_ASSIGN(settings.bits_min, params.whole("bits_min", settings.bits_min));
            SA_TRY_ASSIGN(settings.threshold, params.whole("threshold", settings.threshold));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ToneTransform> made,
                          Imaging::ToneTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_gamma(const StageRequest& request)
        {
            return make_tone(request, Imaging::ToneOperation::Gamma);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_auto_contrast(const StageRequest& request)
        {
            return make_tone(request, Imaging::ToneOperation::AutoContrast);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_equalize(const StageRequest& request)
        {
            return make_tone(request, Imaging::ToneOperation::Equalize);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_posterize(const StageRequest& request)
        {
            return make_tone(request, Imaging::ToneOperation::Posterize);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_solarize(const StageRequest& request)
        {
            return make_tone(request, Imaging::ToneOperation::Solarize);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_clahe(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::ClaheSettings settings;
            SA_TRY_ASSIGN(settings.tiles, params.whole("tiles", settings.tiles));
            SA_TRY_ASSIGN(settings.clip_max, params.real("clip_max", settings.clip_max));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ClaheTransform> made,
                          Imaging::ClaheTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_sharpness(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::SharpnessSettings settings;
            SA_TRY_ASSIGN(settings.strength, params.real("strength", settings.strength));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::SharpnessTransform> made,
                          Imaging::SharpnessTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_grayscale(const StageRequest&)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::GrayscaleTransform> made,
                          Imaging::GrayscaleTransform::make());
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_jpeg(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Codecs::JpegCompressionSettings settings;
            SA_TRY_ASSIGN(settings.quality_min,
                          params.whole("quality_min", settings.quality_min));
            SA_TRY_ASSIGN(settings.quality_max,
                          params.whole("quality_max", settings.quality_max));

            SA_TRY_ASSIGN(std::unique_ptr<Codecs::JpegCompressionTransform> made,
                          Codecs::JpegCompressionTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        constexpr std::string_view K_JITTER_KEYS[] = {"brightness", "contrast", "saturation",
                                                      "hue"};
        constexpr std::string_view K_BLUR_KEYS[] = {"sigma_min", "sigma_max"};
        constexpr std::string_view K_MOTION_KEYS[] = {"length_max"};
        constexpr std::string_view K_NOISE_KEYS[] = {"gaussian_max", "shot_max",
                                                     "salt_pepper_max"};
        constexpr std::string_view K_GAMMA_KEYS[] = {"gamma_min", "gamma_max"};
        constexpr std::string_view K_POSTERIZE_KEYS[] = {"bits_min"};
        constexpr std::string_view K_SOLARIZE_KEYS[] = {"threshold"};
        constexpr std::string_view K_CLAHE_KEYS[] = {"tiles", "clip_max"};
        constexpr std::string_view K_SHARPNESS_KEYS[] = {"strength"};
        constexpr std::string_view K_JPEG_KEYS[] = {"quality_min", "quality_max"};
    } // namespace

    SushiRuntime::span<const TransformEntry> photometric_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"color_jitter", &make_color_jitter, {K_JITTER_KEYS, std::size(K_JITTER_KEYS)}},
            {"gaussian_blur", &make_gaussian_blur, {K_BLUR_KEYS, std::size(K_BLUR_KEYS)}},
            {"motion_blur", &make_motion_blur, {K_MOTION_KEYS, std::size(K_MOTION_KEYS)}},
            {"sensor_noise", &make_sensor_noise, {K_NOISE_KEYS, std::size(K_NOISE_KEYS)}},
            {"gamma", &make_gamma, {K_GAMMA_KEYS, std::size(K_GAMMA_KEYS)}},
            {"autocontrast", &make_auto_contrast, {}},
            {"equalize", &make_equalize, {}},
            {"posterize", &make_posterize, {K_POSTERIZE_KEYS, std::size(K_POSTERIZE_KEYS)}},
            {"solarize", &make_solarize, {K_SOLARIZE_KEYS, std::size(K_SOLARIZE_KEYS)}},
            {"clahe", &make_clahe, {K_CLAHE_KEYS, std::size(K_CLAHE_KEYS)}},
            {"sharpness", &make_sharpness, {K_SHARPNESS_KEYS, std::size(K_SHARPNESS_KEYS)}},
            {"grayscale", &make_grayscale, {}},
            {"jpeg_compression", &make_jpeg, {K_JPEG_KEYS, std::size(K_JPEG_KEYS)}},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
