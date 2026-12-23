/**************************************************************************/
/* split_audit.cpp                                                        */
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
 * @file split_audit.cpp
 * @brief Implements the audit of the image, mask and label files of one split.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/split_audit.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <SushiAI/hash/fnv1a.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/codecs/decode_options.hpp>
#include <SushiAI/vision/datasets/load_sample_image.hpp>
#include <SushiAI/vision/datasets/load_sample_mask.hpp>
#include <SushiAI/vision/datasets/reader_section.hpp>
#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/labels.hpp>

#include "disk.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_AUDIT = "audit_vision_split";

        /** @brief Holds what the one look at the bytes of a sample file came to. */
        enum class FileState : std::uint8_t
        {
            Unseen,     /**< No sample has named the file yet. */
            Readable,   /**< It holds bytes and they were digested. */
            Unreadable, /**< It is missing, empty or cannot be read. */
        };

        /** @brief Reads the bytes of one sample file, digests them and returns what it found. */
        [[nodiscard]] FileState digest_file(Data::FileAudit& audit,
                                            const std::filesystem::path& file,
                                            const ByteSource& source)
        {
            const Result<std::string> bytes = source.read(file, K_AUDIT);
            if (!bytes.has_value() || bytes.value().empty())
            {
                audit.faults.push_back(
                    {Data::AuditFaultKind::UnreadableFile, Detail::display_of(file),
                     bytes.has_value() ? std::string("holds no byte")
                                       : std::string(bytes.status().message())});
                return FileState::Unreadable;
            }

            audit.files.push_back(
                {file, Hash::fnv1a_text(Hash::K_FNV1A_OFFSET_BASIS, bytes.value()),
                 static_cast<std::uint64_t>(bytes.value().size())});
            return FileState::Readable;
        }

        /** @brief Returns whether a side of a box ends before 0 or past 1. */
        [[nodiscard]] bool reaches_outside(float centre, float side) noexcept
        {
            const float half = side / 2.0f;
            const float slack = Imaging::K_LABEL_COORDINATE_SLACK;
            return !(centre - half >= -slack && centre + half <= 1.0f + slack);
        }

        /** @brief Records a fault for every object whose box has no size or leaves the image. */
        void check_boxes(Data::FileAudit& audit, const Imaging::FileLabels& objects,
                         const std::filesystem::path& file)
        {
            for (std::size_t o = 0; o < objects.size(); ++o)
            {
                const Imaging::NormalizedBox& box = objects.boxes()[o];
                const std::string object = "object " + std::to_string(o);
                if (!(box.width > 0.0f && box.height > 0.0f))
                    audit.faults.push_back({Data::AuditFaultKind::DegenerateBox,
                                            Detail::display_of(file),
                                            object + " has no width or no height"});
                else if (reaches_outside(box.x_center, box.width)
                         || reaches_outside(box.y_center, box.height))
                    audit.faults.push_back({Data::AuditFaultKind::BoxOutOfImage,
                                            Detail::display_of(file),
                                            object + " reaches past its image"});
            }
        }

        /** @brief Decodes the image and the mask of one sample and records what fails. */
        void decode_sample(Data::FileAudit& audit, const SampleList& list, std::size_t sample,
                           const ByteSource& source, Imaging::Image& scratch)
        {
            const Sample& record = list.samples[sample];
            const Status image = load_sample_image(list, sample, Codecs::DecodeOptions{},
                                                   scratch, source);
            if (!image.is_ok())
                audit.faults.push_back({Data::AuditFaultKind::CorruptImage,
                                        Detail::display_of(list.files[record.file]),
                                        std::string(image.message())});

            if (!record.mask.has_value())
                return;

            const Status mask = load_sample_mask(list, sample, scratch, source);
            if (!mask.is_ok())
                audit.faults.push_back(
                    {Data::AuditFaultKind::CorruptMask,
                     *record.mask < list.files.size()
                         ? Detail::display_of(list.files[*record.mask])
                         : "the mask of sample " + std::to_string(sample),
                     std::string(mask.message())});
        }

        /** @brief Walks the samples of @p list; an allocation throw escapes. */
        [[nodiscard]] Result<Data::FileAudit> walk(const SampleList& list,
                                                   const ByteSource& source)
        {
            Data::FileAudit audit;
            std::vector<FileState> states(list.files.size(), FileState::Unseen);
            Imaging::Image scratch;
            for (std::size_t sample = 0; sample < list.samples.size(); ++sample)
            {
                const Sample& record = list.samples[sample];
                SA_FAIL_IF(record.file >= list.files.size(), StatusCode::InvalidDescription,
                           "{}: sample {} names file {} of a list of {} files", K_AUDIT, sample,
                           record.file, list.files.size());

                const std::filesystem::path& file = list.files[record.file];
                if (states[record.file] == FileState::Unseen)
                    states[record.file] = digest_file(audit, file, source);

                check_boxes(audit, record.objects, file);
                if (states[record.file] == FileState::Readable)
                    decode_sample(audit, list, sample, source, scratch);
            }
            return audit;
        }
    } // namespace

    Result<Data::FileAudit> audit_sample_list(const SampleList& list,
                                              const ByteSource& source) noexcept
    {
        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                              [&list, &source]()
        {
            return walk(list, source);
        });
    }

    Result<Data::FileAudit> audit_vision_split(const Config::Value& section,
                                               std::string_view context) noexcept
    {
        SA_TRY_ASSIGN(const SampleList list, list_section_samples(section, context));
        return audit_sample_list(list, Detail::file_system());
    }
} // namespace SushiAI::Vision::Datasets
