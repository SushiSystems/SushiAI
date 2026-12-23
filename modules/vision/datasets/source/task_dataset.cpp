/**************************************************************************/
/* task_dataset.cpp                                                       */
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
 * @file task_dataset.cpp
 * @brief Implements the two dataset builders the rows of the task table point at.
 * @author Mustafa Garip
 */

#include "task_dataset.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiAI/config/input_normalise.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/sampler_config.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/datasets/collator.hpp>
#include <SushiAI/vision/datasets/fit_pipeline.hpp>
#include <SushiAI/vision/datasets/fit_sample.hpp>
#include <SushiAI/vision/datasets/pipeline_table.hpp>
#include <SushiAI/vision/datasets/reader_dataset.hpp>
#include <SushiAI/vision/datasets/sample.hpp>
#include <SushiAI/vision/datasets/sample_cache.hpp>
#include <SushiAI/vision/datasets/sample_pipeline.hpp>
#include <SushiAI/vision/datasets/table_dataset.hpp>
#include <SushiAI/vision/datasets/weighted_collator.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

#include "disk.hpp"
#include "sample_weights.hpp"
#include "section_count.hpp"
#include "section_keys.hpp"
#include "section_seed.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        /** @brief Counts the entries of "input": the height, then the width. */
        constexpr std::size_t K_INPUT_ENTRIES = 2;

        /** @brief Holds the samples a reader listed and the class count of their collator. */
        struct ListedSamples
        {
            SampleList list;              /**< Holds what the reader returned. */
            std::int32_t class_count = 0; /**< Counts the classes the collator is built with. */
        };

        /**
         * @brief Returns the class count the collator is built with.
         * @return The count the section states, else the count of the list; InvalidDescription
         *         when the section states fewer classes than the list holds.
         */
        [[nodiscard]] Result<std::int32_t> resolve_class_count(const ReaderRequest& request,
                                                               const SampleList& list,
                                                               std::string_view context)
        {
            if (request.class_count == 0)
                return list.class_count;

            SA_FAIL_IF(request.class_count < list.class_count, StatusCode::InvalidDescription,
                       "{} is {}, but the samples of '{}' name {} classes",
                       named(context, K_CLASSES_KEY), request.class_count,
                       request.root.generic_string(), list.class_count);

            return request.class_count;
        }

        /** @brief Calls the reader of a row and resolves the class count of what it lists. */
        [[nodiscard]] Result<ListedSamples> read_samples(const ReaderEntry& reader,
                                                         const ReaderRequest& request,
                                                         std::string_view context)
        {
            ListedSamples listed;
            SA_TRY_ASSIGN(listed.list, reader.read(request));
            SA_TRY_ASSIGN(listed.class_count,
                          resolve_class_count(request, listed.list, context));
            return Result<ListedSamples>(std::move(listed));
        }

        /** @brief Fills the list's weights from the file the section states. */
        [[nodiscard]] Status apply_sample_weights(const Config::Value& section,
                                                  std::string_view context,
                                                  const ReaderRequest& request, SampleList& list)
        {
            const std::string where = named(context, K_SAMPLE_WEIGHTS_KEY);
            SA_TRY_ASSIGN(const Config::Value& stated,
                          section.at(K_SAMPLE_WEIGHTS_KEY, context));
            SA_TRY_ASSIGN(const std::string& name, stated.as_string(where));

            return at_boundary("sample_weights", [&]() -> Status
            {
                const std::filesystem::path path(name);
                const std::filesystem::path file = path.is_relative() ? request.root / path : path;
                const FileSystemSource disk;
                const ByteSource& source =
                    request.storage.source != nullptr ? *request.storage.source : disk;
                return read_sample_weights(request.root, file, source, list);
            });
        }

        /** @brief Wraps @p collator so it writes the weights of a list that has them. */
        [[nodiscard]] Status weigh_collator(const SampleList& list,
                                            std::unique_ptr<const Collator>& collator)
        {
            if (list.weights.empty())
                return Status();

            SA_TRY_ASSIGN(collator, WeightedCollator::make(std::move(collator)));
            return Status();
        }

        /** @brief Reads "input" as [height, width], each at least 1. */
        [[nodiscard]] Result<Imaging::ImageSize> read_input_size(const Config::Value& section,
                                                                 std::string_view context)
        {
            SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_INPUT_KEY, context));
            SA_TRY_ASSIGN(const std::vector<Config::Value>& entries,
                          stated.as_array(named(context, K_INPUT_KEY)));
            SA_FAIL_IF(entries.size() != K_INPUT_ENTRIES, StatusCode::InvalidDescription,
                       "{} holds {} entries; it is [height, width]",
                       named(context, K_INPUT_KEY), entries.size());

            Imaging::ImageSize size;
            SA_TRY_ASSIGN(size.height, read_section_count(entries[0], "input[0]", context, 1));
            SA_TRY_ASSIGN(size.width, read_section_count(entries[1], "input[1]", context, 1));
            return size;
        }

        /** @brief Reads "batch_size", or returns @p fallback when the section states none. */
        [[nodiscard]] Result<std::int64_t> read_batch_size(const Config::Value& section,
                                                           std::string_view context,
                                                           std::int64_t fallback)
        {
            const Config::Value batch_size = Config::Value::integer(fallback);
            return section.at_or(K_BATCH_SIZE_KEY, batch_size)
                .as_int(named(context, K_BATCH_SIZE_KEY));
        }

        /** @brief Pairs the name a section gives a fit with that fit. */
        struct FitName
        {
            std::string_view name; /**< Holds the name the section writes. */
            SampleFit fit;         /**< Holds the fit the name selects. */
        };

        /** @brief Lists the fits a section may name. */
        constexpr FitName K_FIT_NAMES[] = {
            {Config::K_FIT_RESIZE, SampleFit::Resize},
            {Config::K_FIT_LETTERBOX, SampleFit::Letterbox},
            {Config::K_FIT_DARKNET_LETTERBOX, SampleFit::DarknetLetterbox},
        };

        /**
         * @brief Reads "fit"; @p fallback when the section states none.
         * @return The fit; InvalidDescription, with the names of the fits, for a name the list
         *         lacks.
         */
        [[nodiscard]] Result<SampleFit> read_fit(const Config::Value& section,
                                                 std::string_view context, SampleFit fallback)
        {
            if (!section.has(K_FIT_KEY))
                return fallback;

            SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_FIT_KEY, context));
            SA_TRY_ASSIGN(const std::string& name, stated.as_string(named(context, K_FIT_KEY)));

            const FitName* found = nullptr;
            std::string listed;
            for (const FitName& known : K_FIT_NAMES)
            {
                if (known.name == name)
                    found = &known;

                listed.append(listed.empty() ? "'" : ", '").append(known.name).append("'");
            }

            SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                       "{} is '{}', which is no fit; a fit is one of {}",
                       named(context, K_FIT_KEY), name, listed);
            return found->fit;
        }

        /**
         * @brief Reads "normalise"; the default conversion when the section states none.
         * @return The normalisation; what Config::parse_input_normalise refuses.
         */
        [[nodiscard]] Result<Config::InputNormalise> read_normalise(
            const Config::Value& section, std::string_view context)
        {
            if (!section.has(K_NORMALISE_KEY))
                return Config::InputNormalise();

            SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_NORMALISE_KEY, context));
            return Config::parse_input_normalise(stated, named(context, K_NORMALISE_KEY));
        }

        /** @brief Holds the largest value a padding byte takes. */
        constexpr std::int64_t K_MAX_PADDING = 255;

        /**
         * @brief Reads "letterbox_padding" and "letterbox_scale_up"; the defaults of
         *        Imaging::LetterboxSettings when the section states neither.
         * @return The settings; InvalidDescription for a padding outside [0, 255] and for
         *         either key stated under a fit other than the letterbox.
         */
        [[nodiscard]] Result<Imaging::LetterboxSettings> read_letterbox(
            const Config::Value& section, std::string_view context, SampleFit fit)
        {
            const bool is_stated = section.has(K_LETTERBOX_PADDING_KEY) ||
                                   section.has(K_LETTERBOX_SCALE_UP_KEY);
            SA_FAIL_IF(is_stated && fit != SampleFit::Letterbox, StatusCode::InvalidDescription,
                       "{} and {} set the letterbox, but the fit of {} is not '{}'",
                       named(context, K_LETTERBOX_PADDING_KEY),
                       named(context, K_LETTERBOX_SCALE_UP_KEY), context, Config::K_FIT_LETTERBOX);

            Imaging::LetterboxSettings settings;
            const Config::Value padding = Config::Value::integer(settings.padding_value);
            SA_TRY_ASSIGN(const std::int64_t stated_padding,
                          section.at_or(K_LETTERBOX_PADDING_KEY, padding)
                              .as_int(named(context, K_LETTERBOX_PADDING_KEY)));
            SA_FAIL_IF(stated_padding < 0 || stated_padding > K_MAX_PADDING,
                       StatusCode::InvalidDescription, "{} is {}; a padding byte is in [0, {}]",
                       named(context, K_LETTERBOX_PADDING_KEY), stated_padding, K_MAX_PADDING);
            settings.padding_value = static_cast<std::uint8_t>(stated_padding);

            const Config::Value scale_up = Config::Value::boolean(settings.scale_up);
            SA_TRY_ASSIGN(settings.scale_up,
                          section.at_or(K_LETTERBOX_SCALE_UP_KEY, scale_up)
                              .as_bool(named(context, K_LETTERBOX_SCALE_UP_KEY)));
            return settings;
        }

        /** @brief Reads the input size, the channels and the batch size; the task gives the fit. */
        [[nodiscard]] Result<ReaderDatasetOptions> read_image_options(
            const Config::Value& section, std::string_view context, const TaskEntry& task)
        {
            ReaderDatasetOptions options;
            SA_TRY_ASSIGN(options.fit.fit, read_fit(section, context, task.fit));
            SA_TRY_ASSIGN(options.fit.size, read_input_size(section, context));
            SA_TRY_ASSIGN(options.fit.letterbox, read_letterbox(section, context, options.fit.fit));

            const Config::Value channels = Config::Value::integer(options.channels);
            SA_TRY_ASSIGN(options.channels,
                          read_section_count(section.at_or(K_CHANNELS_KEY, channels),
                                             K_CHANNELS_KEY, context, 1));

            SA_TRY_ASSIGN(options.batch_size,
                          read_batch_size(section, context, options.batch_size));

            const Config::Value shuffle = Config::Value::boolean(options.shuffle);
            SA_TRY_ASSIGN(options.shuffle,
                          section.at_or(K_SHUFFLE_KEY, shuffle)
                              .as_bool(named(context, K_SHUFFLE_KEY)));

            SA_TRY_ASSIGN(options.seed, read_section_seed(section, context));
            return options;
        }

        /** @brief Returns what the samples of @p list carry to a pipeline. */
        [[nodiscard]] Imaging::SampleContent content_of(const SampleList& list,
                                                        bool decodes_masks) noexcept
        {
            Imaging::SampleContent content;
            for (const Sample& sample : list.samples)
            {
                content.boxes = content.boxes || !sample.objects.is_empty();
                content.masks = content.masks || (decodes_masks && sample.mask.has_value());
            }

            return content;
        }

        /**
         * @brief Reads "pipeline" and returns its row; the first row when it is absent.
         * @return The row, never null; InvalidDescription, with the names of the rows, for
         *         a name the table lacks.
         */
        [[nodiscard]] Result<const PipelineEntry*> read_pipeline_row(
            const Config::Value& section, std::string_view context)
        {
            const SushiRuntime::span<const PipelineEntry> rows = pipeline_table();
            if (!section.has(K_PIPELINE_KEY))
                return rows.data();

            SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_PIPELINE_KEY, context));
            SA_TRY_ASSIGN(const std::string name,
                          pipeline_name_of(stated, named(context, K_PIPELINE_KEY)));
            const PipelineEntry* const row = find_pipeline(name);

            std::string listed;
            for (const PipelineEntry& known : rows)
                listed.append(listed.empty() ? "'" : ", '").append(known.name).append("'");

            SA_FAIL_IF(row == nullptr, StatusCode::InvalidDescription,
                       "{} is '{}', which is no pipeline; this build has: {}",
                       named(context, K_PIPELINE_KEY), name, listed);
            return row;
        }

        /**
         * @brief Reads "cache" and "cache_side".
         * @return The options, or nothing for a section without "cache"; InvalidDescription
         *         for a "cache_side" below 0 or stated without "cache".
         */
        [[nodiscard]] Result<std::optional<SampleCacheOptions>> read_cache_options(
            const Config::Value& section, std::string_view context, std::int32_t channels)
        {
            SA_FAIL_IF(!section.has(K_CACHE_KEY) && section.has(K_CACHE_SIDE_KEY),
                       StatusCode::InvalidDescription,
                       "{} is stated without {}, the directory it applies to",
                       named(context, K_CACHE_SIDE_KEY), named(context, K_CACHE_KEY));

            if (!section.has(K_CACHE_KEY))
                return std::optional<SampleCacheOptions>();

            SampleCacheOptions options;
            SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_CACHE_KEY, context));
            SA_TRY_ASSIGN(options.directory, stated.as_string(named(context, K_CACHE_KEY)));
            options.layout = FitPipeline::layout_of(channels);

            const Config::Value side = Config::Value::integer(options.longest_side);
            SA_TRY_ASSIGN(options.longest_side,
                          read_section_count(section.at_or(K_CACHE_SIDE_KEY, side),
                                             K_CACHE_SIDE_KEY, context, 0));
            return std::optional<SampleCacheOptions>(std::move(options));
        }

        /** @brief Writes the cache files a list lacks and points the list at the cache. */
        [[nodiscard]] Status cache_samples(const SampleCacheOptions& cache, SampleList& list,
                                           DatasetStorage storage)
        {
            SA_TRY(write_sample_cache(list, cache, storage));
            SA_TRY_ASSIGN(list, use_sample_cache(std::move(list), cache, storage.source));
            return Status();
        }
    } // namespace

    namespace
    {
        /** @brief Builds the sampler "sampler" states over the classes of the listed samples. */
        [[nodiscard]] Result<std::shared_ptr<const Data::IndexSampler>> read_sampler(
            const Config::Value& section, std::string_view context, const ListedSamples& listed,
            const ReaderDatasetOptions& options)
        {
            const std::string where = named(context, Data::K_SAMPLER_KEY);
            SA_FAIL_IF(section.has(K_SHUFFLE_KEY) && !options.shuffle,
                       StatusCode::InvalidDescription,
                       "{} draws a shuffled epoch, and {} is false", where,
                       named(context, K_SHUFFLE_KEY));
            SA_TRY_ASSIGN(const Config::Value& stated, section.at(Data::K_SAMPLER_KEY, context));

            SA_TRY_ASSIGN(const Data::SampleCategories categories,
                          SushiAI::Detail::guard_value(
                              SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                Data::SampleCategories made;
                made.count = listed.class_count;
                made.of.reserve(listed.list.samples.size());
                for (const Sample& sample : listed.list.samples)
                {
                    std::vector<std::int32_t> of = sample.objects.classes();
                    if (sample.class_index.has_value())
                        of.push_back(*sample.class_index);
                    made.of.push_back(std::move(of));
                }
                return made;
            }));

            SA_TRY_ASSIGN(std::unique_ptr<Data::IndexSampler> sampler,
                          Data::make_sampler(stated, where, categories, options.seed));
            return std::shared_ptr<const Data::IndexSampler>(std::move(sampler));
        }
    } // namespace

    Result<std::unique_ptr<Data::Dataset>> build_image_dataset(
        SushiBLAS::Engine& engine, const Config::Value& section, std::string_view context,
        const TaskEntry& task, const ReaderEntry& reader, const ReaderRequest& request)
    {
        SA_TRY_ASSIGN(ReaderDatasetOptions options, read_image_options(section, context, task));
        options.name = std::string(reader.name);
        options.source = request.storage.source;

        SA_TRY_ASSIGN(const PipelineEntry* const pipeline_row,
                      read_pipeline_row(section, context));
        if (pipeline_row->check != nullptr)
            SA_TRY(pipeline_row->check(section, context));
        SA_TRY_ASSIGN(const std::optional<SampleCacheOptions> cache,
                      read_cache_options(section, context, options.channels));

        SA_TRY_ASSIGN(ListedSamples listed, read_samples(reader, request, context));
        SA_FAIL_IF(!listed.list.table.values.empty(), StatusCode::InvalidDescription,
                   "{} is '{}', which reads images; the reader '{}' lists rows of numbers",
                   named(context, K_TASK_KEY), task.name, reader.name);

        // Matched by name, so before a cache replaces the file names.
        if (section.has(K_SAMPLE_WEIGHTS_KEY))
            SA_TRY(apply_sample_weights(section, context, request, listed.list));

        if (cache.has_value())
            SA_TRY(cache_samples(*cache, listed.list, request.storage));

        if (section.has(Data::K_SAMPLER_KEY))
        {
            SA_TRY_ASSIGN(options.sampler, read_sampler(section, context, listed, options));
            options.shuffle = true;
        }

        SA_TRY_ASSIGN(const Config::InputNormalise normalise, read_normalise(section, context));
        SA_TRY_ASSIGN(std::unique_ptr<const Collator> collator,
                      task.make_collator(section, context,
                                         CollatorRequest{listed.list, listed.class_count,
                                                         options.fit.size, normalise}));
        SA_TRY(weigh_collator(listed.list, collator));
        SA_TRY_ASSIGN(std::unique_ptr<const SamplePipeline> pipeline,
                      pipeline_row->make(
                          PipelineRequest{options.fit, options.channels, options.seed,
                                          request.storage.source, collator->reads_mask(),
                                          section, std::string(context)}));
        SA_TRY(SA_ANNOTATE(
            pipeline->check_content(content_of(listed.list, collator->reads_mask())), "{}",
            named(context, K_PIPELINE_KEY)));
        SA_TRY_ASSIGN(std::unique_ptr<ReaderDataset> dataset,
                      ReaderDataset::make(engine, std::move(listed.list), std::move(collator),
                                          std::move(pipeline), std::move(options)));

        return std::unique_ptr<Data::Dataset>(std::move(dataset));
    }

    Result<std::unique_ptr<Data::Dataset>> build_table_dataset(
        SushiBLAS::Engine& engine, const Config::Value& section, std::string_view context,
        const TaskEntry& task, const ReaderEntry& reader, const ReaderRequest& request)
    {
        for (std::string_view key : K_IMAGE_KEYS)
        {
            SA_FAIL_IF(section.has(key), StatusCode::InvalidDescription,
                       "{} is stated, and {} is '{}', which reads rows of numbers and no image",
                       named(context, key), named(context, K_TASK_KEY), task.name);
        }

        TableDatasetOptions options;
        SA_TRY_ASSIGN(options.batch_size, read_batch_size(section, context, options.batch_size));
        options.name = std::string(reader.name);

        SA_TRY_ASSIGN(ListedSamples listed, read_samples(reader, request, context));
        SA_FAIL_IF(listed.list.table.values.empty(), StatusCode::InvalidDescription,
                   "{} is '{}', which reads rows of numbers; the reader '{}' lists none",
                   named(context, K_TASK_KEY), task.name, reader.name);

        SA_TRY_ASSIGN(std::unique_ptr<const Collator> collator,
                      task.make_collator(section, context,
                                         CollatorRequest{listed.list, listed.class_count,
                                                         Imaging::ImageSize{}}));
        SA_TRY(weigh_collator(listed.list, collator));
        SA_TRY_ASSIGN(std::unique_ptr<TableDataset> dataset,
                      TableDataset::make(engine, std::move(listed.list), std::move(collator),
                                         std::move(options)));

        return std::unique_ptr<Data::Dataset>(std::move(dataset));
    }
} // namespace SushiAI::Vision::Datasets::Detail
