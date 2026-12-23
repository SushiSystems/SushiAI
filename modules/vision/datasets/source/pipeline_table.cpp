/**************************************************************************/
/* pipeline_table.cpp                                                     */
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
 * @file pipeline_table.cpp
 * @brief Implements the table that maps the name of a pipeline to what builds it.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/pipeline_table.hpp>

#include <cstddef>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/augment_pipeline.hpp>
#include <SushiAI/vision/datasets/compose_recipe.hpp>
#include <SushiAI/vision/datasets/darknet_pipeline.hpp>
#include <SushiAI/vision/datasets/fit_pipeline.hpp>
#include <SushiAI/vision/datasets/preset_recipe.hpp>
#include <SushiAI/vision/imaging/darknet_augment.hpp>
#include <SushiAI/vision/imaging/image.hpp>

#include "disk.hpp"
#include "section_keys.hpp"
#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_TABLE = "pipeline_table";

        /** @brief Names the key of a pipeline object that names a preset. */
        constexpr std::string_view K_PRESET_KEY = "preset";

        /** @brief Holds the keys a preset object of the reference transforms has. */
        constexpr std::string_view K_PRESET_KEYS[] = {
            "preset", "close_mosaic", "mosaic",  "scale", "translate", "degrees", "shear",
            "perspective", "hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud"};

        /** @brief Holds the keys of a preset object that takes no override. */
        constexpr std::string_view K_PRESET_ONLY_KEYS[] = {"preset"};

        /** @brief Holds the keys of a compose object. */
        constexpr std::string_view K_COMPOSE_KEYS[] = {"type", "stages"};

        /** @brief Returns the pipeline object of a section, or null for a name or nothing. */
        [[nodiscard]] const Config::Value* pipeline_object_of(const Config::Value& section,
                                                              const Config::Value& absent)
        {
            const Config::Value& stated = section.at_or(Detail::K_PIPELINE_KEY, absent);
            return stated.kind() == Config::Kind::Object ? &stated : nullptr;
        }

        /** @brief Refuses a key of a pipeline object outside @p allowed. */
        [[nodiscard]] Status check_object_keys(const Config::Value& section,
                                               std::string_view context,
                                               Config::KeySpan allowed)
        {
            const Config::Value absent;
            const Config::Value* const object = pipeline_object_of(section, absent);
            if (object == nullptr)
                return Status();

            const std::string where = Config::member_of(context, Detail::K_PIPELINE_KEY);
            return object->reject_unknown_keys(where, allowed);
        }

        /** @brief Refuses a preset object with an override, for a preset that has none. */
        [[nodiscard]] Status check_preset_only(const Config::Value& section,
                                               std::string_view context)
        {
            return check_object_keys(section, context,
                                     Config::KeySpan(K_PRESET_ONLY_KEYS,
                                                     std::size(K_PRESET_ONLY_KEYS)));
        }

        /** @brief Reads the overrides of a preset object; a bare name keeps the defaults. */
        [[nodiscard]] Result<PresetSettings> read_preset_settings(const Config::Value& section,
                                                                  std::string_view context)
        {
            PresetSettings settings;
            const Config::Value absent;
            const Config::Value* const object = pipeline_object_of(section, absent);
            if (object == nullptr)
                return settings;

            const std::string where = Config::member_of(context, Detail::K_PIPELINE_KEY);
            const Detail::StageParams params(*object, where);
            SA_TRY_ASSIGN(settings.close_mosaic,
                          params.whole("close_mosaic", settings.close_mosaic));
            SA_TRY_ASSIGN(settings.mosaic.probability,
                          params.real("mosaic", settings.mosaic.probability));
            Imaging::FullAffineSettings& affine = settings.affine;
            SA_TRY_ASSIGN(affine.affine.scale, params.real("scale", affine.affine.scale));
            SA_TRY_ASSIGN(affine.affine.translate,
                          params.real("translate", affine.affine.translate));
            SA_TRY_ASSIGN(affine.degrees, params.real("degrees", affine.degrees));
            SA_TRY_ASSIGN(affine.shear, params.real("shear", affine.shear));
            SA_TRY_ASSIGN(affine.perspective, params.real("perspective", affine.perspective));
            SA_TRY_ASSIGN(settings.hsv.hue_gain, params.real("hsv_h", settings.hsv.hue_gain));
            SA_TRY_ASSIGN(settings.hsv.saturation_gain,
                          params.real("hsv_s", settings.hsv.saturation_gain));
            SA_TRY_ASSIGN(settings.hsv.value_gain,
                          params.real("hsv_v", settings.hsv.value_gain));
            SA_TRY_ASSIGN(settings.flip.probability,
                          params.real("fliplr", settings.flip.probability));
            SA_TRY_ASSIGN(settings.vertical_flip,
                          params.real("flipud", settings.vertical_flip));
            return settings;
        }

        /** @brief Checks a preset object of the reference transforms. */
        [[nodiscard]] Status check_preset(const Config::Value& section, std::string_view context)
        {
            SA_TRY(check_object_keys(section, context,
                                     Config::KeySpan(K_PRESET_KEYS, std::size(K_PRESET_KEYS))));
            SA_TRY_ASSIGN(const PresetSettings settings, read_preset_settings(section, context));
            return validate_preset(settings);
        }

        /** @brief Reads and builds the stages of the compose object of a section. */
        [[nodiscard]] Result<std::unique_ptr<const ComposeRecipe>> read_compose(
            const Config::Value& section, std::string_view context)
        {
            const Config::Value absent;
            const Config::Value* const object = pipeline_object_of(section, absent);
            SA_FAIL_IF(object == nullptr, StatusCode::InvalidDescription,
                       "{} is '{}' without stages; write {{\"type\": \"{}\", \"stages\": "
                       "[...]}}",
                       Config::member_of(context, Detail::K_PIPELINE_KEY), K_PIPELINE_COMPOSE,
                       K_PIPELINE_COMPOSE);

            return ComposeRecipe::make(*object,
                                       Config::member_of(context, Detail::K_PIPELINE_KEY));
        }

        /** @brief Checks the compose object of a section. */
        [[nodiscard]] Status check_compose(const Config::Value& section, std::string_view context)
        {
            SA_TRY(check_object_keys(section, context,
                                     Config::KeySpan(K_COMPOSE_KEYS,
                                                     std::size(K_COMPOSE_KEYS))));
            SA_TRY_ASSIGN(const std::unique_ptr<const ComposeRecipe> recipe,
                          read_compose(section, context));
            (void)recipe;
            return Status();
        }

        /** @brief Refuses an input of another channel count than the transforms make. */
        [[nodiscard]] Status check_rgb(const PipelineRequest& request, std::string_view name)
        {
            SA_FAIL_IF(request.channels != Imaging::K_RGB_CHANNELS,
                       StatusCode::InvalidDescription,
                       "the pipeline '{}' makes samples of {} channels; the input has {}", name,
                       Imaging::K_RGB_CHANNELS, request.channels);
            return Status();
        }

        /** @brief Builds an AugmentPipeline of a recipe; null is the default. */
        [[nodiscard]] Result<std::unique_ptr<const SamplePipeline>> make_chain_pipeline(
            const PipelineRequest& request, std::shared_ptr<const ChainRecipe> recipe)
        {
            AugmentOptions options;
            options.image_size = request.fit.size;
            options.seed = request.seed;
            options.source = request.source;
            options.decode_masks = request.decode_masks;
            options.recipe = std::move(recipe);

            SA_TRY_ASSIGN(std::unique_ptr<AugmentPipeline> pipeline,
                          AugmentPipeline::make(options));

            return std::unique_ptr<const SamplePipeline>(std::move(pipeline));
        }

        /** @brief Builds the pipeline of the stages a section lists. */
        [[nodiscard]] Result<std::unique_ptr<const SamplePipeline>> make_compose_pipeline(
            const PipelineRequest& request)
        {
            SA_TRY(check_rgb(request, K_PIPELINE_COMPOSE));
            SA_TRY_ASSIGN(std::unique_ptr<const ComposeRecipe> recipe,
                          read_compose(request.section, request.context));
            return make_chain_pipeline(request, std::move(recipe));
        }

        /** @brief Builds the pipeline that fits and draws nothing. */
        [[nodiscard]] Result<std::unique_ptr<const SamplePipeline>> make_fit_pipeline(
            const PipelineRequest& request)
        {
            SA_TRY_ASSIGN(std::unique_ptr<FitPipeline> pipeline,
                          FitPipeline::make(request.fit, request.channels, request.source,
                                            request.decode_masks));

            return std::unique_ptr<const SamplePipeline>(std::move(pipeline));
        }

        /**
         * @brief Builds the reference transforms with a preset object's overrides.
         * @return The pipeline; InvalidDescription for an input of another channel count than
         *         three and for an override the preset refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<const SamplePipeline>> make_augment_pipeline(
            const PipelineRequest& request)
        {
            SA_TRY(check_rgb(request, K_PIPELINE_DEFAULT));
            const Config::Value absent;
            if (pipeline_object_of(request.section, absent) == nullptr)
                return make_chain_pipeline(request, nullptr);

            SA_TRY_ASSIGN(const PresetSettings settings,
                          read_preset_settings(request.section, request.context));
            return Detail::at_boundary(K_TABLE, [&]()
            {
                return make_chain_pipeline(request,
                                           std::make_shared<const PresetRecipe>(settings));
            });
        }

        /** @brief Lists the keys the darknet row reads. */
        constexpr std::string_view K_DARKNET_KEYS[] = {
            K_DARKNET_JITTER_KEY, K_DARKNET_HUE_KEY, K_DARKNET_SATURATION_KEY,
            K_DARKNET_EXPOSURE_KEY,
        };

        /** @brief Reads one float32 key of the section, or returns @p fallback when it is absent. */
        [[nodiscard]] Result<float> read_darknet_key(const Config::Value& section,
                                                     std::string_view context,
                                                     std::string_view key, float fallback)
        {
            const Config::Value stated = Config::float32_value(fallback);
            return Config::read_float32(section.at_or(key, stated),
                                        Config::member_of(context, key));
        }

        /**
         * @brief Reads the darknet keys of the section; an absent key keeps its identity value.
         * @return The settings; InvalidDescription for a key that is no number float32 holds.
         */
        [[nodiscard]] Result<Imaging::DarknetAugmentSettings> read_darknet_settings(
            const Config::Value& section, std::string_view context)
        {
            const Imaging::DarknetAugmentSettings identity;
            Imaging::DarknetAugmentSettings settings;
            SA_TRY_ASSIGN(settings.jitter, read_darknet_key(section, context, K_DARKNET_JITTER_KEY,
                                                            identity.jitter));
            SA_TRY_ASSIGN(settings.hue,
                          read_darknet_key(section, context, K_DARKNET_HUE_KEY, identity.hue));
            SA_TRY_ASSIGN(settings.saturation,
                          read_darknet_key(section, context, K_DARKNET_SATURATION_KEY,
                                           identity.saturation));
            SA_TRY_ASSIGN(settings.exposure, read_darknet_key(section, context,
                                                              K_DARKNET_EXPOSURE_KEY,
                                                              identity.exposure));
            return settings;
        }

        /**
         * @brief Checks the darknet keys of the section as the darknet factory would.
         * @return Ok; InvalidDescription for a key that is no number float32 holds and for
         *         settings validate_darknet_settings refuses.
         */
        [[nodiscard]] Status check_darknet_keys(const Config::Value& section,
                                                std::string_view context)
        {
            SA_TRY(check_preset_only(section, context));
            SA_TRY_ASSIGN(const Imaging::DarknetAugmentSettings settings,
                          read_darknet_settings(section, context));
            return validate_darknet_settings(settings);
        }

        /**
         * @brief Builds the pipeline of Darknet's crop and colour distortion.
         * @return The pipeline; InvalidDescription for a key that is no number float32 holds,
         *         for settings Imaging::validate_darknet_augment refuses and for a channel count
         *         outside [1, Imaging::K_MAX_CHANNELS].
         */
        [[nodiscard]] Result<std::unique_ptr<const SamplePipeline>> make_darknet_pipeline(
            const PipelineRequest& request)
        {
            DarknetOptions options;
            options.size = request.fit.size;
            options.channels = request.channels;
            options.seed = request.seed;
            options.source = request.source;
            SA_TRY_ASSIGN(options.augment, read_darknet_settings(request.section, request.context));

            SA_TRY_ASSIGN(std::unique_ptr<DarknetPipeline> pipeline,
                          DarknetPipeline::make(options));

            return std::unique_ptr<const SamplePipeline>(std::move(pipeline));
        }
    } // namespace

    SushiRuntime::span<const PipelineEntry> pipeline_table() noexcept
    {
        // The rows hold spans, so they are built on the first call; the first row is the default.
        static const PipelineEntry K_PIPELINES[] = {
            PipelineEntry{K_PIPELINE_NONE, &make_fit_pipeline, {}, &check_preset_only},
            PipelineEntry{K_PIPELINE_DEFAULT, &make_augment_pipeline, {}, &check_preset},
            PipelineEntry{K_PIPELINE_DARKNET, &make_darknet_pipeline,
                          SushiRuntime::span<const std::string_view>(K_DARKNET_KEYS,
                                                                     std::size(K_DARKNET_KEYS)),
                          &check_darknet_keys},
            PipelineEntry{K_PIPELINE_COMPOSE, &make_compose_pipeline, {}, &check_compose},
        };

        return SushiRuntime::span<const PipelineEntry>(K_PIPELINES, std::size(K_PIPELINES));
    }

    Result<std::string> pipeline_name_of(const Config::Value& stated,
                                         std::string_view context) noexcept
    {
        return Detail::at_boundary(K_TABLE, [&]() -> Result<std::string>
        {
            if (stated.kind() != Config::Kind::Object)
            {
                SA_TRY_ASSIGN(const std::string& name, stated.as_string(context));
                return std::string(name);
            }

            const bool is_preset = stated.has(K_PRESET_KEY);
            SA_FAIL_IF(is_preset == stated.has("type"), StatusCode::InvalidDescription,
                       "{} is an object; it states exactly one of 'preset' and 'type'", context);
            const std::string_view key = is_preset ? K_PRESET_KEY : std::string_view("type");
            SA_TRY_ASSIGN(const Config::Value& named, stated.at(key, context));
            SA_TRY_ASSIGN(const std::string& name,
                          named.as_string(Config::member_of(context, key)));
            SA_FAIL_IF(!is_preset && name != K_PIPELINE_COMPOSE,
                       StatusCode::InvalidDescription, "{} is '{}'; the one type is '{}'",
                       Config::member_of(context, key), name, K_PIPELINE_COMPOSE);
            return std::string(name);
        });
    }

    const PipelineEntry* find_pipeline(std::string_view name) noexcept
    {
        for (const PipelineEntry& row : pipeline_table())
        {
            if (row.name == name)
                return &row;
        }

        return nullptr;
    }
} // namespace SushiAI::Vision::Datasets
