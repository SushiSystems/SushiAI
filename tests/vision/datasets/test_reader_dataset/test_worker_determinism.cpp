/**************************************************************************/
/* test_worker_determinism.cpp                                            */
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
 * @file test_worker_determinism.cpp
 * @brief Tests that a drawn section gives the same batches under one and four loader workers.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/vision/datasets/reader_section.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <support/test_names.hpp>

#include "../datasets_test_support.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the reader and task of the detection sections. */
    constexpr const char* K_DETECTION = R"("reader": "yolo_txt", "task": "detection",
        "max_objects": 64, "classes": 6)";

    /** @brief Holds the reader and task of the classification sections. */
    constexpr const char* K_CLASSIFICATION = R"("reader": "image_folder",
        "task": "classification")";

    /** @brief Names one drawn section: what reads it and what draws it. */
    struct DrawnSection
    {
        const char* name;  /**< Names the case. */
        const char* task;  /**< The reader and task members. */
        const char* drawn; /**< The members that draw, each led by a comma. */
    };

    /** @brief Writes the case's name, so a failure does not print the struct's bytes. */
    std::ostream& operator<<(std::ostream& out, const DrawnSection& row)
    {
        return out << row.name;
    }

    /** @brief Returns an 8 by 8 colour image whose bytes follow @p salt and their position. */
    Imaging::Image patterned(std::size_t salt)
    {
        Imaging::Image image(Imaging::ImageSize{8, 8}, 3);
        std::uint8_t* const bytes = image.data();
        for (std::size_t i = 0; i < image.byte_count(); ++i)
            bytes[i] = static_cast<std::uint8_t>((i * 7 + salt * 31) % 251);
        return image;
    }

    /** @brief Writes six detection images with a polygon each, and seven and one of two classes. */
    void write_splits(const Support::ScratchDirectory& scratch)
    {
        for (std::size_t i = 0; i < 6; ++i)
        {
            const std::string stem = std::to_string(i);
            Support::write_raw_image(scratch, ("images/train/" + stem + ".saim").c_str(),
                                     patterned(i));
            scratch.write_text(("labels/train/" + stem + ".txt").c_str(),
                               stem + " 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n");
        }

        for (std::size_t i = 0; i < 8; ++i)
        {
            const std::string folder = i < 7 ? "train/common/" : "train/rare/";
            Support::write_raw_image(scratch, (folder + std::to_string(i) + ".saim").c_str(),
                                     patterned(i + 6));
        }
    }

    /** @brief Returns the bytes of every input and target of every batch of epochs 0 and 1. */
    std::vector<std::vector<unsigned char>> read_two_epochs(Data::Dataset& dataset)
    {
        std::vector<std::vector<unsigned char>> read;
        for (std::int64_t epoch = 0; epoch < 2; ++epoch)
        {
            Data::begin_epoch(dataset, epoch);
            for (std::size_t index = 0; index < dataset.batch_count(); ++index)
            {
                Data::Batch batch;
                SA_EXPECT_OK(dataset.read(index, batch));
                read.push_back(SaTest::read_tensor_bytes(batch.inputs));
                for (const Data::BatchTarget& target : batch.targets)
                    read.push_back(SaTest::read_tensor_bytes(target.values));
            }
        }
        return read;
    }

    /** @brief Builds the section of a case over the written splits with @p members appended. */
    std::unique_ptr<Data::Dataset> build_drawn(HostExecutionBackend& backend,
                                               const Support::ScratchDirectory& scratch,
                                               const DrawnSection& row, const std::string& members)
    {
        const std::string text = R"({"root": ")" + scratch.path().generic_string()
                                 + R"(", "split": "train", "input": [8, 8], "seed": 5,
                                     "shuffle": true, )"
                                 + row.task + row.drawn + members + "}";
        return SaTest::require_value(make_reader_dataset(
            backend.engine(), SaTest::attributes_from(text), "data"));
    }

    /** @brief Runs the drawn sections. */
    class Medium_WorkerDeterminism : public ::testing::TestWithParam<DrawnSection> {};
} // namespace

/** @brief Tests that one seed gives the same batches under one and four workers. */
TEST_P(Medium_WorkerDeterminism, FourWorkersReadWhatOneWorkerReads)
{
    const Support::ScratchDirectory scratch("sushiai_test_datasets_worker_determinism");
    write_splits(scratch);
    HostExecutionBackend backend;

    const auto one = build_drawn(backend, scratch, GetParam(),
                                 R"(, "batch_size": 2, "workers": 1, "prefetch": 2)");
    const auto four = build_drawn(backend, scratch, GetParam(),
                                  R"(, "batch_size": 2, "workers": 4, "prefetch": 4)");

    ASSERT_EQ(four->batch_count(), one->batch_count());
    EXPECT_EQ(read_two_epochs(*four), read_two_epochs(*one));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_WorkerDeterminism,
    ::testing::Values(
        DrawnSection{"MosaicOfNine", K_DETECTION,
                     R"(, "pipeline": {"type": "compose", "stages": [{"type": "mosaic9"}]})"},
        DrawnSection{"CopyPasteAndMixUp", K_DETECTION,
                     R"(, "pipeline": {"type": "compose", "stages": [
                         {"type": "copy_paste"}, {"type": "mixup", "p": 1.0}]})"},
        DrawnSection{"BatchMixUpOrCutMix", K_CLASSIFICATION,
                     R"(, "batch_transforms": {"type": "mixup_cutmix"})"},
        DrawnSection{"ThreeAugment", K_CLASSIFICATION,
                     R"(, "pipeline": {"type": "compose",
                          "stages": [{"type": "three_augment"}]})"},
        DrawnSection{"RandAugment", K_CLASSIFICATION,
                     R"(, "pipeline": {"type": "compose",
                          "stages": [{"type": "rand_augment"}]})"},
        DrawnSection{"TrivialAugment", K_CLASSIFICATION,
                     R"(, "pipeline": {"type": "compose",
                          "stages": [{"type": "trivial_augment"}]})"},
        DrawnSection{"AugMix", K_CLASSIFICATION,
                     R"(, "pipeline": {"type": "compose", "stages": [{"type": "augmix"}]})"},
        DrawnSection{"RepeatFactorSampling", K_CLASSIFICATION,
                     R"(, "sampler": {"type": "repeat_factor", "threshold": 0.5})"}),
    [](const ::testing::TestParamInfo<DrawnSection>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param.name);
    });

/** @brief Tests that a repeat factor of 2 draws the one rare image twice an epoch. */
TEST(Medium_RepeatFactorSection, TheRareClassIsDrawnAtItsFactor)
{
    const Support::ScratchDirectory scratch("sushiai_test_datasets_repeat_factor");
    write_splits(scratch);
    HostExecutionBackend backend;
    const DrawnSection row{"Rare", K_CLASSIFICATION,
                           R"(, "sampler": {"type": "repeat_factor", "threshold": 0.5})"};
    const auto dataset = build_drawn(backend, scratch, row, R"(, "batch_size": 1)");
    ASSERT_EQ(dataset->batch_count(), 9u);

    std::size_t rare = 0;
    for (std::size_t index = 0; index < dataset->batch_count(); ++index)
    {
        Data::Batch batch;
        SA_EXPECT_OK(dataset->read(index, batch));
        const Data::BatchTarget* const labels =
            Data::find_target(batch.targets, Data::K_ROLE_LABELS);
        ASSERT_NE(labels, nullptr);
        rare += labels->values.data_as<std::int32_t>()[0] == 1 ? 1u : 0u;
    }

    EXPECT_EQ(rare, 2u);
}
