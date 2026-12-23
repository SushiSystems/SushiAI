/**************************************************************************/
/* test_training_audit.cpp                                                */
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
 * @file test_training_audit.cpp
 * @brief Tests that the audit of a training file names each fault its two splits hold.
 * @author Mustafa Garip
 */

#include "training_audit.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include <gtest/gtest.h>
#include <support/scratch_names.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/raw_cache.hpp>

#include "tiny_yolo_files.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;
namespace Imaging = SushiAI::Vision::Imaging;

namespace
{
    /** @brief Holds the side of every image of the fixture, the model file's own input. */
    constexpr std::int32_t K_SIDE = 16;

    /** @brief Holds a label row of a box inside its image. */
    constexpr std::string_view K_INSIDE = "0 0.5 0.5 0.5 0.5\n";

    /** @brief Builds two detection splits under a directory it removes. */
    class FaultySplits final
    {
        public:
            /** @brief Writes a training split of four faults and a validation split that
                       repeats one of its images. */
            FaultySplits()
                : root_(std::filesystem::temp_directory_path()
                        / SaTest::unique_scratch_name("sushiai_test_training_audit"))
            {
                write_image("images/train/good.saim", 40);
                write_text("labels/train/good.txt", K_INSIDE);
                write_image("images/train/flat.saim", 80);
                write_text("labels/train/flat.txt", "1 0.5 0.5 0.0 0.5\n");
                write_image("images/train/outside.saim", 120);
                write_text("labels/train/outside.txt", "1 0.9 0.5 0.5 0.5\n");
                write_text("images/train/broken.png", "not an image");
                write_text("images/train/empty.png", "");
                write_image("images/validation/copy.saim", 40);
                write_text("labels/validation/copy.txt", K_INSIDE);
                // A second image and the second class fill one batch without a fault of its own.
                write_image("images/validation/other.saim", 160);
                write_text("labels/validation/other.txt", "1 0.5 0.5 0.25 0.25\n");
                write_text("images/extra/torn.png", "not an image");
                write_image("images/extra/whole.saim", 200);
                write_text("labels/extra/whole.txt", K_INSIDE);
            }

            /** @brief Removes the directory. */
            ~FaultySplits()
            {
                std::error_code ignored;
                std::filesystem::remove_all(root_, ignored);
            }

            FaultySplits(const FaultySplits&) = delete;
            FaultySplits& operator=(const FaultySplits&) = delete;
            FaultySplits(FaultySplits&&) = delete;
            FaultySplits& operator=(FaultySplits&&) = delete;

            /** @brief Returns a training file that trains on one split and validates on one. */
            Config::TrainSpec spec() const
            {
                return spec_of(data_of("train"));
            }

            /** @brief Returns spec() with a mixture of two splits as the training data. */
            Config::TrainSpec mixture_spec() const
            {
                return spec_of(R"({"type": "mixture", "sources": [)" + data_of("train") + ", "
                               + data_of("extra") + "]}");
            }

        private:
            /** @brief Returns a training file whose "data" block is @p data. */
            Config::TrainSpec spec_of(const std::string& data) const
            {
                const std::string model =
                    (TinyYolo::fixture_directory() / "model.json").generic_string();
                const std::string text = R"({
                    "sushiai_train": 7,
                    "model": ")" + model + R"(",
                    "objective": {"type": "anchor"},
                    "data": )" + data + R"(,
                    "validation": {"data": )" + data_of("validation") + R"(},
                    "optimizer": {"type": "sgd", "momentum": 0.9, "learning_rate": 0.001},
                    "epochs": 1,
                    "seed": 7,
                    "checkpoint": ")" + (root_ / "audit.ckpt").generic_string() + R"("})";
                const Config::Value root =
                    SaTest::require_value(Config::parse_json(text, "<test>"));
                return SaTest::require_value(Config::parse_train(root, "<test>", root_));
            }

            /** @brief Returns the data block of one split. */
            std::string data_of(const char* split) const
            {
                return R"({"reader": "yolo_txt", "task": "detection", "root": ")"
                       + root_.generic_string() + R"(", "split": ")" + split
                       + R"(", "batch_size": 2, "input": [16, 16], "max_objects": 8,
                           "classes": 2})";
            }

            /** @brief Writes the bytes of @p text under the directory. */
            void write_text(const char* relative, std::string_view text) const
            {
                const std::filesystem::path file = root_ / relative;
                std::filesystem::create_directories(file.parent_path());
                std::ofstream out(file, std::ios::binary | std::ios::trunc);
                out.write(text.data(), static_cast<std::streamsize>(text.size()));
            }

            /** @brief Writes a raw colour image whose every byte is @p value. */
            void write_image(const char* relative, std::uint8_t value) const
            {
                const std::filesystem::path file = root_ / relative;
                std::filesystem::create_directories(file.parent_path());
                Imaging::Image image(Imaging::ImageSize{K_SIDE, K_SIDE}, 3);
                image.fill(value);
                SA_EXPECT_OK(Imaging::write_raw_image_file(file, image.view(),
                                                           Imaging::ChannelOrder::RGB));
            }

            /** @brief Holds the directory this object created. */
            std::filesystem::path root_;
    };

    /** @brief Returns one line per fault, for the message of a failed expectation. */
    std::string describe(const std::vector<Data::AuditFault>& faults)
    {
        std::string lines;
        for (const Data::AuditFault& fault : faults)
            lines += "\n  " + fault.subject + ": " + fault.detail;
        return lines;
    }

    /** @brief Returns whether a fault of @p kind names the file @p name. */
    bool names(const std::vector<Data::AuditFault>& faults, Data::AuditFaultKind kind,
               std::string_view name)
    {
        for (const Data::AuditFault& fault : faults)
        {
            if (fault.kind == kind && fault.subject.find(name) != std::string::npos)
                return true;
        }
        return false;
    }
} // namespace

/** @brief Tests that the report lists the count of every class, however many there are. */
TEST(Small_TrainingAuditReport, ListsEveryClassCount)
{
    Data::ClassCounts counts;
    counts.role = "labels";
    std::string listed = "[";
    for (std::uint64_t index = 0; index < 25; ++index)
    {
        counts.counts.push_back(index + 1);
        listed += (index == 0 ? "" : ", ") + std::to_string(index + 1);
    }
    listed += "]";
    Apps::TrainingAudit audit;
    audit.splits.emplace_back();
    audit.splits.front().name = "data";
    audit.splits.front().values.emplace();
    audit.splits.front().values->classes.push_back(std::move(counts));
    std::ostringstream printed;

    Apps::print_training_audit(printed, "<test>", audit);

    EXPECT_NE(printed.str().find(listed), std::string::npos) << printed.str();
    EXPECT_NE(printed.str().find("25 classes; class 0 has the fewest, 1"), std::string::npos)
        << printed.str();
}

/** @brief Tests that each file fault of the two splits is named with the file at fault. */
TEST(Medium_TrainingAudit, EveryFaultOfTheTwoSplitsIsNamedWithItsFile)
{
    const FaultySplits splits;
    HostExecutionBackend backend;

    SA_ASSERT_OK_AND_ASSIGN(const Apps::TrainingAudit audit,
                            Apps::audit_training_file("<test>", splits.spec(), backend));

    ASSERT_EQ(audit.splits.size(), 2u);
    const std::vector<Data::AuditFault>& training = audit.splits[0].faults;
    EXPECT_TRUE(names(training, Data::AuditFaultKind::CorruptImage, "broken.png"));
    EXPECT_TRUE(names(training, Data::AuditFaultKind::UnreadableFile, "empty.png"));
    EXPECT_TRUE(names(training, Data::AuditFaultKind::DegenerateBox, "flat.saim"));
    EXPECT_TRUE(names(training, Data::AuditFaultKind::BoxOutOfImage, "outside.saim"));
    EXPECT_TRUE(audit.splits[1].faults.empty()) << describe(audit.splits[1].faults);
    EXPECT_TRUE(names(audit.shared, Data::AuditFaultKind::SharedBetweenSplits, "copy.saim"));
}

/** @brief Tests that the file faults of every source of a mixture are named. */
TEST(Medium_TrainingAudit, EveryFileFaultOfEachSourceOfAMixtureIsNamed)
{
    const FaultySplits splits;
    HostExecutionBackend backend;

    SA_ASSERT_OK_AND_ASSIGN(const Apps::TrainingAudit audit,
                            Apps::audit_training_file("<test>", splits.mixture_spec(), backend));

    const std::vector<Data::AuditFault>& training = audit.splits[0].faults;
    EXPECT_TRUE(names(training, Data::AuditFaultKind::CorruptImage, "broken.png"));
    EXPECT_TRUE(names(training, Data::AuditFaultKind::CorruptImage, "torn.png"));
}
