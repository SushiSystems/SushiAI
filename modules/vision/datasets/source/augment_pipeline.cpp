/**************************************************************************/
/* augment_pipeline.cpp                                                   */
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
 * @file augment_pipeline.cpp
 * @brief Implements the worker pool and the load, chain and fit of each sample.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/augment_pipeline.hpp>

#include <cstddef>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/fit_mask.hpp>
#include <SushiAI/vision/datasets/preset_recipe.hpp>
#include <SushiAI/vision/imaging/aspect_pad_transform.hpp>
#include <SushiAI/vision/imaging/dataset_partners.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/mosaic.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>

#include "disk.hpp"
#include "list_sources.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_PIPELINE = "AugmentPipeline";

        /** @brief Holds the largest epoch the chain can be told of. */
        constexpr std::int32_t K_EPOCH_LIMIT = std::numeric_limits<std::int32_t>::max();

        /** @brief Holds the largest sample count Imaging::DatasetPartners draws from. */
        constexpr std::size_t K_SAMPLE_LIMIT = std::numeric_limits<std::uint32_t>::max();

        /** @brief Returns what a message calls the mask file of a sample that has a mask. */
        [[nodiscard]] std::string mask_name(const SampleList& list, const Sample& record)
        {
            if (*record.mask < list.files.size())
                return Detail::display_of(list.files[*record.mask]);

            return SushiLog::format_text("mask file {}", *record.mask);
        }
    } // namespace

    struct AugmentPipeline::Worker
    {
        Imaging::TransformChain chain;                        /**< The stages. */
        std::unique_ptr<Imaging::AspectPadTransform> fit;     /**< Fits a chain's output. */
        Imaging::SampleCanvas canvas{};                       /**< The sample in flight. */
        Imaging::LoadBuffers buffers{};                       /**< The decoder's scratch. */
        Imaging::Image decoded_mask{};                        /**< The mask before its resize. */
        Imaging::Image mask{};                                /**< The mask in flight. */

        /** @brief Loads, transforms and fits one sample. */
        [[nodiscard]] Status make(const SampleList& list, std::size_t sample,
                                  Imaging::ImageSize size, const Imaging::SampleDraw& draw,
                                  const Imaging::SampleSource& images,
                                  const Imaging::MaskSource& masks,
                                  Imaging::PartnerSource& partners, bool decode_masks,
                                  FittedSample& fitted);
    };

    Status AugmentPipeline::Worker::make(const SampleList& list, std::size_t sample,
                                         Imaging::ImageSize size, const Imaging::SampleDraw& draw,
                                         const Imaging::SampleSource& images,
                                         const Imaging::MaskSource& masks,
                                         Imaging::PartnerSource& partners, bool decode_masks,
                                         FittedSample& fitted)
    {
        const Sample& record = list.samples[sample];
        const bool has_mask = decode_masks && record.mask.has_value();

        SA_TRY_ASSIGN(Imaging::LoadedSample own,
                      Imaging::load_resized_sample(images, sample, size, buffers, canvas.image,
                                                   K_PIPELINE));
        canvas.labels = std::move(own.labels);
        canvas.original_size = own.original_size;
        canvas.loaded_size = canvas.image.size();
        canvas.mask = nullptr;
        canvas.mask_void_value = K_MASK_VOID;

        if (has_mask)
        {
            SA_TRY(SA_ANNOTATE(Imaging::load_resized_mask(masks, sample, size, decoded_mask,
                                                          mask, K_PIPELINE),
                               "'{}'", mask_name(list, record)));
            SA_FAIL_IF(mask.size() != canvas.loaded_size, StatusCode::Incompatible,
                       "'{}': {}: the mask of image {} is loaded at {}x{}; its image at {}x{}",
                       mask_name(list, record), K_PIPELINE, sample, mask.height(), mask.width(),
                       canvas.loaded_size.height, canvas.loaded_size.width);
            canvas.mask = &mask;
        }

        const Imaging::PartnerContext context{images, has_mask ? &masks : nullptr, partners,
                                              sample};
        const Status applied = chain.apply(canvas, &context, draw);
        if (!applied.is_ok() && has_mask)
            return SA_ANNOTATE(applied, "'{}'", mask_name(list, record));
        SA_TRY(applied);

        if (canvas.image.size() != size)
        {
            Imaging::Random unused(0);
            SA_TRY(fit->apply(canvas, unused));
        }

        std::swap(fitted.image, canvas.image);
        fitted.objects = std::move(canvas.labels);
        if (has_mask)
            std::swap(fitted.mask, mask);

        Imaging::clip_labels(fitted.objects, fitted.image.size());
        Imaging::remove_empty_boxes(fitted.objects);
        fitted.file = record.file;
        fitted.class_index = record.class_index;
        return Status();
    }

    class AugmentPipeline::Lease final
    {
        public:
            /** @brief Takes over a worker of @p pipeline. */
            Lease(const AugmentPipeline& pipeline, std::unique_ptr<Worker> worker) noexcept
                : pipeline_(&pipeline), worker_(std::move(worker))
            {

            }

            /** @brief Returns the worker to the pool; frees it when the pool cannot grow. */
            ~Lease()
            {
                const std::lock_guard<std::mutex> lock(pipeline_->mutex_);
                try
                {
                    pipeline_->idle_.push_back(std::move(worker_));
                }
                catch (const std::bad_alloc&)
                {
                    worker_.reset();
                }
            }

            Lease(const Lease&) = delete;
            Lease& operator=(const Lease&) = delete;

            /** @brief Returns the worker. */
            [[nodiscard]] Worker& worker() noexcept { return *worker_; }

        private:
            /// @brief Points at the pool's owner.
            const AugmentPipeline* pipeline_;

            /// @brief Holds the worker.
            std::unique_ptr<Worker> worker_;
    };

    Result<std::unique_ptr<AugmentPipeline>> AugmentPipeline::make(
        const AugmentOptions& options) noexcept
    {
        SA_FAIL_IF(!Imaging::validate_mosaic_size(options.image_size).is_ok(),
                   StatusCode::InvalidDescription,
                   "{}: a training size of {}x{} has a side outside [1, {}]", K_PIPELINE,
                   options.image_size.height, options.image_size.width,
                   Imaging::K_MAX_MOSAIC_IMAGE_SIZE);
        SA_FAIL_IF(options.mosaic_epochs < 0, StatusCode::InvalidDescription,
                   "{}: {} epochs of mosaic; the count is not below zero", K_PIPELINE,
                   options.mosaic_epochs);
        SA_FAIL_IF(options.recipe != nullptr && options.mosaic_epochs != K_EPOCH_LIMIT,
                   StatusCode::InvalidDescription,
                   "{}: mosaic_epochs applies to the default recipe; the recipe given states "
                   "its own",
                   K_PIPELINE);

        return Detail::at_boundary(K_PIPELINE, [&]() -> Result<std::unique_ptr<AugmentPipeline>>
        {
            std::shared_ptr<const ChainRecipe> recipe = options.recipe;
            if (recipe == nullptr)
            {
                PresetSettings preset;
                preset.mosaic_epochs = options.mosaic_epochs;
                recipe = std::make_shared<const PresetRecipe>(preset);
            }

            std::unique_ptr<AugmentPipeline> pipeline(
                new AugmentPipeline(options, std::move(recipe)));
            SA_TRY_ASSIGN(std::unique_ptr<Worker> first, pipeline->make_worker());
            pipeline->idle_.push_back(std::move(first));
            return Result<std::unique_ptr<AugmentPipeline>>(std::move(pipeline));
        });
    }

    AugmentPipeline::AugmentPipeline(const AugmentOptions& options,
                                     std::shared_ptr<const ChainRecipe> recipe) noexcept
        : image_size_(options.image_size), seed_(options.seed), recipe_(std::move(recipe)),
          source_(options.source != nullptr ? options.source : &Detail::file_system()),
          decode_masks_(options.decode_masks)
    {

    }

    AugmentPipeline::~AugmentPipeline() = default;

    std::string_view AugmentPipeline::name() const noexcept
    {
        return recipe_->name();
    }

    Status AugmentPipeline::check_content(const Imaging::SampleContent& content) const noexcept
    {
        SA_TRY_ASSIGN(const Imaging::TransformChain chain, recipe_->build(image_size_));
        return chain.check_content(content);
    }

    void AugmentPipeline::begin_run(std::int64_t epochs) const noexcept
    {
        const bool is_stated = epochs > 0 && epochs < K_EPOCH_LIMIT;
        run_epochs_.store(is_stated ? static_cast<std::int32_t>(epochs) : 0);
    }

    Result<std::unique_ptr<AugmentPipeline::Worker>> AugmentPipeline::make_worker() const noexcept
    {
        return Detail::at_boundary(K_PIPELINE, [&]() -> Result<std::unique_ptr<Worker>>
        {
            SA_TRY_ASSIGN(Imaging::TransformChain chain, recipe_->build(image_size_));
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::AspectPadTransform> fit,
                          Imaging::AspectPadTransform::make({}, image_size_));
            return std::unique_ptr<Worker>(new Worker{std::move(chain), std::move(fit)});
        });
    }

    Status AugmentPipeline::produce(const SampleList& list,
                                    SushiRuntime::span<const std::size_t> samples,
                                    std::int64_t epoch,
                                    SushiRuntime::span<FittedSample> fitted) const
    {
        return produce_copies(list, samples, {}, epoch, fitted);
    }

    Status AugmentPipeline::produce_copies(const SampleList& list,
                                           SushiRuntime::span<const std::size_t> samples,
                                           SushiRuntime::span<const std::uint32_t> copies,
                                           std::int64_t epoch,
                                           SushiRuntime::span<FittedSample> fitted) const
    {
        SA_FAIL_IF(samples.size() != fitted.size() ||
                       (!copies.empty() && copies.size() != samples.size()),
                   StatusCode::InvalidDescription,
                   "{}: {} samples and {} copies were asked for into {} fitted samples",
                   K_PIPELINE, samples.size(), copies.size(), fitted.size());
        SA_FAIL_IF(epoch < 0 || epoch >= K_EPOCH_LIMIT, StatusCode::InvalidDescription,
                   "{}: epoch {} is outside [0, {})", K_PIPELINE, epoch, K_EPOCH_LIMIT);
        SA_FAIL_IF(list.samples.empty() || list.samples.size() > K_SAMPLE_LIMIT,
                   StatusCode::InvalidDescription,
                   "{}: a list of {} samples; partners are drawn from 1 to {}", K_PIPELINE,
                   list.samples.size(), K_SAMPLE_LIMIT);

        const Detail::ListImages images(list, *source_);
        const Detail::ListMasks masks(list, *source_);

        return Detail::at_boundary(K_PIPELINE, [&]() -> Status
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::DatasetPartners> partners,
                          Imaging::DatasetPartners::make(list.samples.size()));

            std::unique_ptr<Worker> taken;
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                if (!idle_.empty())
                {
                    taken = std::move(idle_.back());
                    idle_.pop_back();
                }
            }
            if (taken == nullptr)
            {
                SA_TRY_ASSIGN(taken, make_worker());
            }

            Lease lease(*this, std::move(taken));
            for (std::size_t row = 0; row < samples.size(); ++row)
            {
                const std::size_t sample = samples[row];
                SA_FAIL_IF(sample >= list.samples.size(), StatusCode::InvalidDescription,
                           "{}: sample {} is outside a list of {} samples", K_PIPELINE, sample,
                           list.samples.size());

                // Copy 0 draws as a plain read does; each further copy has a key of its own.
                const std::size_t copy = copies.empty() ? 0 : copies[row];
                const Imaging::SampleDraw draw{seed_, static_cast<std::int32_t>(epoch),
                                               sample + copy * list.samples.size(),
                                               run_epochs_.load()};
                lease.worker().canvas.copy = static_cast<std::uint32_t>(copy);
                SA_TRY(lease.worker().make(list, sample, image_size_, draw, images, masks,
                                           *partners, decode_masks_, fitted[row]));
            }

            return Status();
        });
    }
} // namespace SushiAI::Vision::Datasets
