/**************************************************************************/
/* test_stage_promises.cpp                                                */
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
 * @file test_stage_promises.cpp
 * @brief Tests what every geometric, occlusion and photometric row of the table keeps.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <ostream>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/vision/datasets/compose_recipe.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>
#include <support/test_names.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::attributes_from;
using SushiAI::Test::require_value;

// ThreadSanitizer's runtime defines operator new itself, and a second definition does not link.
#if defined(__SANITIZE_THREAD__)
#define SA_THREAD_SANITIZER_OWNS_ALLOCATOR 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SA_THREAD_SANITIZER_OWNS_ALLOCATOR 1
#endif
#endif

#if !defined(SA_THREAD_SANITIZER_OWNS_ALLOCATOR)

namespace
{
    /** @brief Holds whether this thread counts its allocations. */
    thread_local bool is_counting = false;

    /** @brief Holds the allocations counted on this thread. */
    thread_local std::size_t counted_allocations = 0;
} // namespace

/** @brief Counts an allocation while is_counting, then takes it from malloc. */
void* operator new(std::size_t size)
{
    if (is_counting)
        ++counted_allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
        return memory;
    throw std::bad_alloc();
}

/** @brief Returns what operator new returns. */
void* operator new[](std::size_t size)
{
    return ::operator new(size);
}

/** @brief Frees what operator new took. */
void operator delete(void* memory) noexcept
{
    std::free(memory);
}

/** @brief Frees what operator new took. */
void operator delete[](void* memory) noexcept
{
    std::free(memory);
}

/** @brief Frees what operator new took. */
void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

/** @brief Frees what operator new took. */
void operator delete[](void* memory, std::size_t) noexcept
{
    std::free(memory);
}

#endif

namespace
{
    /** @brief Holds the size of the sample a stage is given. */
    constexpr Imaging::ImageSize K_SAMPLE{48, 64};

    /** @brief Holds the size the chains are built for. */
    constexpr Imaging::ImageSize K_OUTPUT{64, 64};

    /** @brief Holds the class written where no mask pixel lands. */
    constexpr std::uint8_t K_VOID = 255;

    /** @brief Names one stage and the object of a compose list that states it. */
    struct StageRow
    {
        const char* name;  /**< Names the case. */
        const char* stage; /**< The stage's JSON object. */
    };

    /** @brief Writes the case's name, so a failure does not print the struct's bytes. */
    std::ostream& operator<<(std::ostream& out, const StageRow& row)
    {
        return out << row.name;
    }

    /** @brief Builds the one-stage chain of a row for K_OUTPUT. */
    Imaging::TransformChain chain_of(const StageRow& row)
    {
        const auto recipe = require_value(ComposeRecipe::make(
            attributes_from(std::string(R"({"stages": [)") + row.stage + "]}"), "pipeline"));
        return require_value(recipe->build(K_OUTPUT));
    }

    /** @brief Holds a sample of one bright rectangle on black, with its mask and object. */
    struct Scene
    {
        /** @brief Draws the rectangle of columns 16 to 48 and rows 12 to 36. */
        Scene() : mask(K_SAMPLE, 1)
        {
            canvas.image = Imaging::Image(K_SAMPLE, 3);
            canvas.image.fill(0);
            mask.fill(0);
            for (std::int32_t y = 12; y < 36; ++y)
            {
                for (std::int32_t x = 16; x < 48; ++x)
                {
                    mask.row(y)[x] = 1;
                    for (std::int32_t c = 0; c < 3; ++c)
                        canvas.image.row(y)[x * 3 + c] = 200;
                }
            }

            Imaging::Polygon outline;
            for (float x = 16.0f; x < 48.0f; x += 2.0f)
                outline.push_back({x, 12.0f});
            for (float y = 12.0f; y < 36.0f; y += 2.0f)
                outline.push_back({48.0f, y});
            for (float x = 48.0f; x > 16.0f; x -= 2.0f)
                outline.push_back({x, 36.0f});
            for (float y = 36.0f; y > 12.0f; y -= 2.0f)
                outline.push_back({16.0f, y});
            canvas.labels.add(1, Imaging::PixelBox{16.0f, 12.0f, 48.0f, 36.0f}, outline);
            canvas.mask = &mask;
            canvas.mask_void_value = K_VOID;
            canvas.original_size = K_SAMPLE;
            canvas.loaded_size = K_SAMPLE;
        }

        Scene(const Scene&) = delete;
        Scene& operator=(const Scene&) = delete;

        Imaging::Image mask;          /**< The mask the canvas points at. */
        Imaging::SampleCanvas canvas; /**< The sample. */
    };

    /** @brief Returns whether every pixel around (x, y) of @p mask holds @p value. */
    bool is_inside(const Imaging::Image& mask, std::int32_t x, std::int32_t y, int value)
    {
        for (std::int32_t dy = -1; dy <= 1; ++dy)
        {
            for (std::int32_t dx = -1; dx <= 1; ++dx)
            {
                if (mask.row(y + dy)[x + dx] != value)
                    return false;
            }
        }
        return true;
    }

    /** @brief Expects the image, the mask, the boxes and the polygons to show one object. */
    void expect_aligned(const Imaging::SampleCanvas& canvas)
    {
        const Imaging::Image& image = canvas.image;
        const Imaging::Image& mask = *canvas.mask;
        ASSERT_EQ(mask.size(), image.size());

        std::size_t wrong_object = 0;
        std::size_t wrong_ground = 0;
        for (std::int32_t y = 1; y + 1 < image.height(); ++y)
        {
            for (std::int32_t x = 1; x + 1 < image.width(); ++x)
            {
                const int level = image.row(y)[x * 3];
                wrong_object += is_inside(mask, x, y, 1) && level < 150 ? 1u : 0u;
                wrong_ground += is_inside(mask, x, y, 0) && level > 50 ? 1u : 0u;
            }
        }
        EXPECT_EQ(wrong_object, 0u) << "object pixels of the mask are dark in the image";
        EXPECT_EQ(wrong_ground, 0u) << "ground pixels of the mask are bright in the image";

        const auto width = static_cast<float>(image.width());
        const auto height = static_cast<float>(image.height());
        for (std::size_t i = 0; i < canvas.labels.size(); ++i)
        {
            const Imaging::PixelBox box = canvas.labels.boxes()[i];
            EXPECT_TRUE(box.x1 >= -0.01f && box.y1 >= -0.01f && box.x2 <= width + 0.01f &&
                        box.y2 <= height + 0.01f);
            for (const Imaging::Polygon& part : canvas.labels.outlines()[i])
            {
                for (const Imaging::Point& point : part)
                    EXPECT_TRUE(point.x >= box.x1 - 1.0f && point.x <= box.x2 + 1.0f &&
                                point.y >= box.y1 - 1.0f && point.y <= box.y2 + 1.0f)
                        << "a polygon point outside its box";
            }

            std::size_t outside = 0;
            for (std::int32_t y = 0; y < image.height(); ++y)
            {
                for (std::int32_t x = 0; x < image.width(); ++x)
                {
                    const auto px = static_cast<float>(x) + 0.5f;
                    const auto py = static_cast<float>(y) + 0.5f;
                    const bool is_in_box = px >= box.x1 - 3.0f && px <= box.x2 + 3.0f &&
                                           py >= box.y1 - 3.0f && py <= box.y2 + 3.0f;
                    outside += mask.row(y)[x] == 1 && !is_in_box ? 1u : 0u;
                }
            }
            EXPECT_EQ(outside, 0u) << "object pixels of the mask outside the box";
        }
    }

    /** @brief Returns the bytes of an image. */
    std::vector<std::uint8_t> bytes_of(const Imaging::Image& image)
    {
        return std::vector<std::uint8_t>(image.data(), image.data() + image.byte_count());
    }

    /** @brief Returns every box corner and polygon point of a canvas, in order. */
    std::vector<float> coordinates_of(const Imaging::SampleCanvas& canvas)
    {
        std::vector<float> values;
        for (std::size_t i = 0; i < canvas.labels.size(); ++i)
        {
            const Imaging::PixelBox box = canvas.labels.boxes()[i];
            values.insert(values.end(), {box.x1, box.y1, box.x2, box.y2});
            for (const Imaging::Polygon& part : canvas.labels.outlines()[i])
            {
                for (const Imaging::Point& point : part)
                    values.insert(values.end(), {point.x, point.y});
            }
        }
        return values;
    }

    /** @brief Applies a row's stage to a fresh scene as sample @p index on this thread. */
    void apply_to(Scene& scene, Imaging::TransformChain& chain, std::size_t index)
    {
        SA_EXPECT_OK(chain.apply(scene.canvas, nullptr, Imaging::SampleDraw{3, 0, index, 1}));
    }

    /** @brief Runs the geometric rows. */
    class Medium_GeometricStage : public ::testing::TestWithParam<StageRow> {};

    /** @brief Runs the occlusion rows. */
    class Medium_OcclusionStage : public ::testing::TestWithParam<StageRow> {};

    /** @brief Runs the photometric rows. */
    class Medium_PhotometricStage : public ::testing::TestWithParam<StageRow> {};

    /** @brief Names a row in a test's name. */
    std::string name_of(const ::testing::TestParamInfo<StageRow>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param.name);
    }
} // namespace

/** @brief Tests that image, mask, box and polygon still show one object after the stage. */
TEST_P(Medium_GeometricStage, KeepsImageMaskBoxAndPolygonAligned)
{
    Imaging::TransformChain chain = chain_of(GetParam());
    std::size_t kept = 0;
    for (std::size_t index = 0; index < 8; ++index)
    {
        SCOPED_TRACE(index);
        Scene scene;
        apply_to(scene, chain, index);
        expect_aligned(scene.canvas);
        kept += scene.canvas.labels.size();
    }

    EXPECT_GT(kept, 0u);
}

/** @brief Tests that two threads give the same sample for one seed and index. */
TEST_P(Medium_GeometricStage, GivesTheSameSampleOnAnyThread)
{
    Imaging::TransformChain first = chain_of(GetParam());
    Imaging::TransformChain second = chain_of(GetParam());
    Scene here;
    Scene there;
    apply_to(here, first, 5);
    std::thread worker([&]() { apply_to(there, second, 5); });
    worker.join();

    EXPECT_EQ(bytes_of(there.canvas.image), bytes_of(here.canvas.image));
    EXPECT_EQ(bytes_of(*there.canvas.mask), bytes_of(*here.canvas.mask));
    EXPECT_EQ(coordinates_of(there.canvas), coordinates_of(here.canvas));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_GeometricStage,
    ::testing::Values(
        StageRow{"Affine", R"({"type": "affine", "degrees": 15, "shear": 5,
                               "perspective": 0.0005})"},
        StageRow{"RandomResizedCrop", R"({"type": "random_resized_crop"})"},
        StageRow{"MinIouCrop", R"({"type": "min_iou_crop"})"},
        StageRow{"ObjectCentricCrop", R"({"type": "object_centric_crop"})"},
        StageRow{"VerticalFlip", R"({"type": "vertical_flip", "p": 1.0})"},
        StageRow{"Rot90", R"({"type": "rot90"})"},
        StageRow{"Elastic", R"({"type": "elastic"})"},
        StageRow{"AspectPad", R"({"type": "aspect_pad"})"}),
    &name_of);

/** @brief Tests that an occlusion changes the image and leaves mask and labels as they were. */
TEST_P(Medium_OcclusionStage, ChangesTheImageAndNoLabel)
{
    Imaging::TransformChain chain = chain_of(GetParam());
    const Scene untouched;
    std::size_t changed = 0;
    for (std::size_t index = 0; index < 8; ++index)
    {
        SCOPED_TRACE(index);
        Scene scene;
        apply_to(scene, chain, index);
        EXPECT_EQ(bytes_of(*scene.canvas.mask), bytes_of(*untouched.canvas.mask));
        EXPECT_EQ(coordinates_of(scene.canvas), coordinates_of(untouched.canvas));
        changed += bytes_of(scene.canvas.image) != bytes_of(untouched.canvas.image) ? 1u : 0u;
    }

    EXPECT_GT(changed, 0u);
}

/** @brief Tests that two threads occlude one seed and index alike. */
TEST_P(Medium_OcclusionStage, GivesTheSameSampleOnAnyThread)
{
    Imaging::TransformChain first = chain_of(GetParam());
    Imaging::TransformChain second = chain_of(GetParam());
    Scene here;
    Scene there;
    apply_to(here, first, 5);
    std::thread worker([&]() { apply_to(there, second, 5); });
    worker.join();

    EXPECT_EQ(bytes_of(there.canvas.image), bytes_of(here.canvas.image));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_OcclusionStage,
    ::testing::Values(StageRow{"RandomErasing", R"({"type": "random_erasing"})"},
                      StageRow{"CoarseDropout", R"({"type": "coarse_dropout"})"},
                      StageRow{"GridMask", R"({"type": "grid_mask"})"}),
    &name_of);

/** @brief Tests that two instances give the same pixels of the same size for one draw. */
TEST_P(Medium_PhotometricStage, GivesTheSamePixelsForTheSameDraw)
{
    Imaging::TransformChain first = chain_of(GetParam());
    Imaging::TransformChain second = chain_of(GetParam());
    for (std::size_t index = 0; index < 4; ++index)
    {
        SCOPED_TRACE(index);
        Scene here;
        Scene there;
        apply_to(here, first, index);
        apply_to(there, second, index);

        EXPECT_EQ(here.canvas.image.size(), K_SAMPLE);
        EXPECT_EQ(here.canvas.image.channels(), 3);
        EXPECT_EQ(bytes_of(there.canvas.image), bytes_of(here.canvas.image));
    }
}

/** @brief Tests that after one pass over its draws the stage allocates nothing. */
TEST_P(Medium_PhotometricStage, AllocatesNothingInTheSteadyState)
{
#if defined(SA_THREAD_SANITIZER_OWNS_ALLOCATOR)
    GTEST_SKIP() << "ThreadSanitizer brings its own operator new, which counts nothing";
#else
    Imaging::TransformChain chain = chain_of(GetParam());
    Scene scene;
    const Imaging::Image original = scene.canvas.image;
    for (std::size_t index = 0; index < 16; ++index)
    {
        scene.canvas.image = original;
        apply_to(scene, chain, index);
    }

    counted_allocations = 0;
    for (std::size_t index = 0; index < 16; ++index)
    {
        scene.canvas.image = original;
        is_counting = true;
        const Status applied =
            chain.apply(scene.canvas, nullptr, Imaging::SampleDraw{3, 0, index, 1});
        is_counting = false;
        SA_EXPECT_OK(applied);
    }

    EXPECT_EQ(counted_allocations, 0u);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_PhotometricStage,
    ::testing::Values(StageRow{"Hsv", R"({"type": "hsv"})"},
                      StageRow{"ColorJitter", R"({"type": "color_jitter"})"},
                      StageRow{"GaussianBlur", R"({"type": "gaussian_blur"})"},
                      StageRow{"MotionBlur", R"({"type": "motion_blur"})"},
                      StageRow{"SensorNoise", R"({"type": "sensor_noise"})"},
                      StageRow{"Gamma", R"({"type": "gamma"})"},
                      StageRow{"Autocontrast", R"({"type": "autocontrast"})"},
                      StageRow{"Equalize", R"({"type": "equalize"})"},
                      StageRow{"Posterize", R"({"type": "posterize"})"},
                      StageRow{"Solarize", R"({"type": "solarize"})"},
                      StageRow{"Clahe", R"({"type": "clahe"})"},
                      StageRow{"Sharpness", R"({"type": "sharpness"})"},
                      StageRow{"Grayscale", R"({"type": "grayscale"})"},
                      StageRow{"JpegCompression", R"({"type": "jpeg_compression"})"}),
    &name_of);
