/**************************************************************************/
/* test_preset_recipe.cpp                                                 */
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
 * @file test_preset_recipe.cpp
 * @brief Tests the preset's refusals and that its chain composes the reference order.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/datasets/preset_recipe.hpp>
#include <SushiAI/vision/imaging/affine.hpp>
#include <SushiAI/vision/imaging/affine_nearest.hpp>
#include <SushiAI/vision/imaging/dataset_partners.hpp>
#include <SushiAI/vision/imaging/flip.hpp>
#include <SushiAI/vision/imaging/hsv.hpp>
#include <SushiAI/vision/imaging/in_memory_mask_source.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/imaging/mosaic.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/random.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::require_value;

namespace
{
    /** @brief Holds the class written where no mask pixel lands. */
    constexpr std::uint8_t K_VOID = 255;

    /** @brief Holds the sizes of the four images, so that mosaic resizes each another way. */
    constexpr Imaging::ImageSize K_SIZES[] = {{40, 30}, {30, 40}, {32, 32}, {20, 40}};

    /** @brief Returns an image whose bytes follow @p salt and their position. */
    Imaging::Image patterned(Imaging::ImageSize size, std::int32_t channels, std::uint32_t salt,
                             std::uint32_t values)
    {
        Imaging::Image image(size, channels);
        std::uint8_t* const bytes = image.data();
        for (std::size_t i = 0; i < image.byte_count(); ++i)
            bytes[i] = static_cast<std::uint8_t>((i * 7 + salt * 31) % values);
        return image;
    }

    /** @brief Returns one object of class @p class_id with a square polygon at the middle. */
    Imaging::FileLabels square_object(std::int32_t class_id)
    {
        Imaging::FileLabels labels;
        labels.add(class_id, Imaging::NormalizedBox{0.5f, 0.5f, 0.5f, 0.5f},
                   Imaging::Polygon{{0.25f, 0.25f}, {0.75f, 0.25f}, {0.75f, 0.75f},
                                    {0.25f, 0.75f}});
        return labels;
    }

    /** @brief Returns whether two images hold one size and the same bytes. */
    bool are_equal(const Imaging::Image& a, const Imaging::Image& b)
    {
        return a.size() == b.size() && a.channels() == b.channels() &&
               std::equal(a.data(), a.data() + a.byte_count(), b.data());
    }

    /** @brief Expects two label sets of the same classes, boxes and polygons, bit for bit. */
    void expect_same_labels(const Imaging::Labels& held, const Imaging::Labels& wanted)
    {
        ASSERT_EQ(held.size(), wanted.size());
        for (std::size_t i = 0; i < held.size(); ++i)
        {
            EXPECT_EQ(held.classes()[i], wanted.classes()[i]) << i;
            const Imaging::PixelBox a = held.boxes()[i];
            const Imaging::PixelBox b = wanted.boxes()[i];
            EXPECT_EQ(std::vector<float>({a.x1, a.y1, a.x2, a.y2}),
                      std::vector<float>({b.x1, b.y1, b.x2, b.y2}))
                << i;
            ASSERT_EQ(held.outlines()[i].size(), wanted.outlines()[i].size()) << i;
            for (std::size_t part = 0; part < held.outlines()[i].size(); ++part)
            {
                const Imaging::Polygon& one = held.outlines()[i][part];
                const Imaging::Polygon& other = wanted.outlines()[i][part];
                ASSERT_EQ(one.size(), other.size()) << i;
                for (std::size_t k = 0; k < one.size(); ++k)
                {
                    EXPECT_EQ(one[k].x, other[k].x) << i;
                    EXPECT_EQ(one[k].y, other[k].y) << i;
                }
            }
        }
    }

    /** @brief Holds the image, the labels and the mask of one composed sample. */
    struct Composed
    {
        Imaging::Image image;
        Imaging::Labels labels;
        Imaging::Image mask;
    };

    /** @brief Holds the seams and the size every patch of a sample is loaded through. */
    struct Patches
    {
        const Imaging::SampleSource& images;
        const Imaging::MaskSource& masks;
        Imaging::ImageSize size;
    };

    /** @brief Loads one image and its mask within the size, as a stage of the chain does. */
    Composed load_patch(const Patches& patches, std::size_t index)
    {
        Composed patch;
        Imaging::LoadBuffers buffers;
        Imaging::Image decoded;
        auto own = require_value(Imaging::load_resized_sample(
            patches.images, index, patches.size, buffers, patch.image, "test"));
        patch.labels = std::move(own.labels);
        SA_EXPECT_OK(Imaging::load_resized_mask(patches.masks, index, patches.size, decoded,
                                                patch.mask, "test"));
        return patch;
    }

    /** @brief Returns the mosaic of @p own and the partners of @p draw. */
    Composed compose_mosaic(const Patches& patches, const Imaging::MosaicSettings& settings,
                            const Imaging::MosaicDraw& draw, Composed own)
    {
        std::array<Composed, Imaging::K_MOSAIC_PATCHES> loaded;
        loaded[0] = std::move(own);
        for (std::size_t i = 1; i < Imaging::K_MOSAIC_PATCHES; ++i)
            loaded[i] = load_patch(patches, draw.partners[i - 1]);

        std::array<Imaging::ImageSize, Imaging::K_MOSAIC_PATCHES> sizes;
        std::array<Imaging::ImageView, Imaging::K_MOSAIC_PATCHES> views;
        std::array<Imaging::ImageView, Imaging::K_MOSAIC_PATCHES> mask_views;
        std::array<Imaging::Labels, Imaging::K_MOSAIC_PATCHES> labels;
        for (std::size_t i = 0; i < Imaging::K_MOSAIC_PATCHES; ++i)
        {
            sizes[i] = loaded[i].image.size();
            views[i] = loaded[i].image.view();
            mask_views[i] = loaded[i].mask.view();
            labels[i] = loaded[i].labels;
        }

        Imaging::MosaicPlan plan =
            require_value(Imaging::plan_mosaic(settings, draw, patches.size, sizes));
        Composed mosaic;
        SA_EXPECT_OK(Imaging::apply_mosaic(views, plan, mosaic.image));
        mosaic.labels = Imaging::apply_mosaic(labels, plan);
        plan.fill_value = K_VOID;
        SA_EXPECT_OK(Imaging::apply_mosaic(mask_views, plan, mosaic.mask));
        return mosaic;
    }

    /** @brief Returns @p sample warped, jittered and flipped, in this order of draws. */
    Composed warp_jitter_and_flip(const Composed& sample, const PresetSettings& preset,
                                  Imaging::ImageSize size, Imaging::Random& random)
    {
        Imaging::AffinePlan warp = require_value(
            Imaging::plan_affine(preset.affine.affine, sample.image.size(), size, random));
        Composed warped;
        Imaging::apply_affine(sample.image.view(), warp, warped.image);
        warped.labels = Imaging::apply_affine(sample.labels, warp);
        warp.border_value = K_VOID;
        SA_EXPECT_OK(Imaging::apply_affine_nearest(sample.mask.view(), warp, warped.mask));

        const Imaging::HSVPlan jitter = require_value(Imaging::plan_hsv(preset.hsv, random));
        Imaging::Image jittered;
        Imaging::apply_hsv(warped.image.view(), jitter, jittered);

        const Imaging::FlipPlan flip =
            require_value(Imaging::plan_flip(preset.flip, jittered.size(), random));
        Composed flipped;
        Imaging::apply_flip(jittered.view(), flip, flipped.image);
        flipped.labels = Imaging::apply_flip(warped.labels, flip);
        Imaging::apply_flip(warped.mask.view(), flip, flipped.mask);
        return flipped;
    }
} // namespace

/** @brief Tests that a negative count of closing mosaic epochs is refused. */
TEST(Small_PresetRecipe, ANegativeCloseMosaicIsRefused)
{
    PresetSettings settings;
    settings.close_mosaic = -1;

    SA_EXPECT_FAILURE(validate_preset(settings), StatusCode::InvalidDescription);
}

/**
 * @brief Tests that the preset's chain gives the bytes of the transform functions called in the
 *        reference order, with its mosaic closed in the last epoch.
 */
TEST(Medium_PresetRecipe, ItsChainComposesTheReferenceOrderBitForBit)
{
    constexpr std::int32_t K_EPOCHS = 4;
    constexpr std::uint64_t K_SEED = 11;
    const Imaging::ImageSize size{32, 32};
    Imaging::InMemorySampleSource images;
    Imaging::InMemoryMaskSource masks;
    for (std::uint32_t i = 0; i < 4; ++i)
    {
        images.add(patterned(K_SIZES[i], 3, i, 251), square_object(static_cast<std::int32_t>(i)));
        masks.add(patterned(K_SIZES[i], 1, i, 5));
    }

    PresetSettings preset;
    preset.close_mosaic = 1;
    const PresetRecipe recipe(preset);
    Imaging::TransformChain chain = require_value(recipe.build(size));
    auto chain_partners = require_value(Imaging::DatasetPartners::make(4));
    auto own_partners = require_value(Imaging::DatasetPartners::make(4));
    const Patches patches{images, masks, size};

    for (std::int32_t epoch = 0; epoch < K_EPOCHS; ++epoch)
    {
        for (std::size_t index = 0; index < 4; ++index)
        {
            SCOPED_TRACE("epoch " + std::to_string(epoch) + ", sample " + std::to_string(index));
            Imaging::Random random = Imaging::make_sample_random(K_SEED, epoch, index);
            Composed expected = load_patch(patches, index);
            if (epoch < K_EPOCHS - preset.close_mosaic)
            {
                const Imaging::MosaicDraw draw = require_value(Imaging::draw_mosaic(
                    preset.mosaic, size, index, *own_partners, random));
                if (draw.is_enabled)
                    expected = compose_mosaic(patches, preset.mosaic, draw, std::move(expected));
            }
            expected = warp_jitter_and_flip(expected, preset, size, random);

            Composed made = load_patch(patches, index);
            Imaging::SampleCanvas canvas;
            canvas.image = std::move(made.image);
            canvas.labels = std::move(made.labels);
            canvas.original_size = K_SIZES[index];
            canvas.loaded_size = canvas.image.size();
            canvas.mask = &made.mask;
            canvas.mask_void_value = K_VOID;
            const Imaging::PartnerContext context{images, &masks, *chain_partners, index};
            SA_EXPECT_OK(chain.apply(canvas, &context,
                                     Imaging::SampleDraw{K_SEED, epoch, index, K_EPOCHS}));

            EXPECT_TRUE(are_equal(canvas.image, expected.image));
            EXPECT_TRUE(are_equal(made.mask, expected.mask));
            expect_same_labels(canvas.labels, expected.labels);
        }
    }
}
