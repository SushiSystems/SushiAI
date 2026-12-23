/**************************************************************************/
/* test_split_audit.cpp                                                   */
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
 * @file test_split_audit.cpp
 * @brief Tests that the audit of a sample list names the files and boxes at fault.
 * @author Mustafa Garip
 */

#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "datasets_test_support.hpp"
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/datasets/split_audit.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision;
using namespace SushiAI::Vision::Datasets;

namespace
{
    /** @brief Returns a list of one sample a file, over the files a source holds. */
    SampleList list_of(const std::vector<std::filesystem::path>& files)
    {
        SampleList list;
        list.files = files;
        for (std::size_t file = 0; file < files.size(); ++file)
        {
            list.samples.emplace_back();
            list.samples.back().file = static_cast<std::uint32_t>(file);
        }
        return list;
    }

    /** @brief Returns the file of a small gray image that decodes, added to @p source. */
    std::filesystem::path add_sound_image(MemorySource& source, const char* name)
    {
        return Support::add_raw_image(source, name,
                                      Support::uniform_image(Imaging::ImageSize{4, 4}, 1, 9));
    }

    /** @brief Returns a set of one object of class 0 with @p box. */
    Imaging::FileLabels one_object(Imaging::NormalizedBox box)
    {
        return Imaging::FileLabels({0}, {box});
    }
} // namespace

/** @brief Tests that a missing file and an empty one are both unreadable and not digested. */
TEST(Small_SplitAudit, AMissingAndAnEmptyFileAreUnreadable)
{
    MemorySource source;
    source.add_file("empty.saim", "");
    const std::vector<std::filesystem::path> files{add_sound_image(source, "sound.saim"),
                                                   "empty.saim", "absent.saim"};

    SA_ASSERT_OK_AND_ASSIGN(const Data::FileAudit audit,
                            audit_sample_list(list_of(files), source));

    ASSERT_EQ(audit.faults.size(), 2u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::UnreadableFile);
    EXPECT_EQ(audit.faults[0].detail, "holds no byte");
    EXPECT_EQ(audit.faults[1].kind, Data::AuditFaultKind::UnreadableFile);
    ASSERT_EQ(audit.files.size(), 1u);
    EXPECT_EQ(audit.files[0].file, "sound.saim");
}

/** @brief Tests that a file of bytes that are no image is a corrupt image. */
TEST(Small_SplitAudit, AFileThatDoesNotDecodeIsACorruptImage)
{
    MemorySource source;
    source.add_file("broken.png", "not an image");

    SA_ASSERT_OK_AND_ASSIGN(const Data::FileAudit audit,
                            audit_sample_list(list_of({"broken.png"}), source));

    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::CorruptImage);
}

/** @brief Tests that a mask that does not decode is named as a mask and not digested. */
TEST(Small_SplitAudit, AMaskThatDoesNotDecodeIsACorruptMask)
{
    MemorySource source;
    source.add_file("mask.png", "not a mask");
    SampleList list = list_of({add_sound_image(source, "image.saim")});
    list.files.push_back("mask.png");
    list.samples[0].mask = 1u;

    SA_ASSERT_OK_AND_ASSIGN(const Data::FileAudit audit, audit_sample_list(list, source));

    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::CorruptMask);
    EXPECT_EQ(audit.files.size(), 1u);
}

/** @brief Tests that a box of no width and a box past its image are two kinds of fault. */
TEST(Small_SplitAudit, ABoxOfNoSizeAndABoxPastItsImageAreNamedApart)
{
    MemorySource source;
    SampleList list = list_of({add_sound_image(source, "flat.saim"),
                               add_sound_image(source, "outside.saim")});
    list.samples[0].objects = one_object({0.5f, 0.5f, 0.0f, 0.5f});
    list.samples[1].objects = one_object({0.9f, 0.5f, 0.5f, 0.5f});

    SA_ASSERT_OK_AND_ASSIGN(const Data::FileAudit audit, audit_sample_list(list, source));

    ASSERT_EQ(audit.faults.size(), 2u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::DegenerateBox);
    EXPECT_EQ(audit.faults[1].kind, Data::AuditFaultKind::BoxOutOfImage);
}

/** @brief Tests that two files of the same bytes get the same digest. */
TEST(Small_SplitAudit, FilesOfTheSameBytesGetTheSameDigest)
{
    MemorySource source;
    const std::vector<std::filesystem::path> files{add_sound_image(source, "first.saim"),
                                                   add_sound_image(source, "second.saim")};

    SA_ASSERT_OK_AND_ASSIGN(const Data::FileAudit audit,
                            audit_sample_list(list_of(files), source));

    ASSERT_EQ(audit.files.size(), 2u);
    EXPECT_EQ(audit.files[0].digest, audit.files[1].digest);
    EXPECT_EQ(audit.files[0].bytes, audit.files[1].bytes);
}
