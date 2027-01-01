/**************************************************************************/
/* detection_decoder_registry.cpp                                         */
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
 * @file detection_decoder_registry.cpp
 * @brief Implements DetectionDecoderRegistry and built-in decoder registration.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/detection_decoder_registry.hpp>

#include <string>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/anchor/anchor_task.hpp>
#include <SushiAI/vision/detect/free/free_task.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>
#include <SushiAI/vision/inference/free_detection_decoder.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    Status DetectionDecoderRegistry::add(const DetectionDecoderEntry& row) noexcept
    {
        SA_FAIL_IF(row.type.empty(), StatusCode::InvalidDescription,
                   "detection decoder entry type must not be empty");
        SA_FAIL_IF(row.make == nullptr, StatusCode::InvalidDescription,
                   "detection decoder entry '{}' has a null factory", row.type);
        SA_FAIL_IF(find(row.type) != nullptr, StatusCode::InvalidDescription,
                   "detection decoder '{}' is already registered", row.type);
        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            entries_.push_back(row);
            return Status();
        });
    }

    const DetectionDecoderEntry* DetectionDecoderRegistry::find(
        std::string_view type) const noexcept
    {
        for (const DetectionDecoderEntry& entry : entries_)
        {
            if (entry.type == type)
                return &entry;
        }
        return nullptr;
    }

    Result<std::unique_ptr<DetectionDecoder>> DetectionDecoderRegistry::create(
        std::string_view type) const noexcept
    {
        const DetectionDecoderEntry* const entry = find(type);
        if (entry == nullptr)
        {
            std::string available;
            for (const DetectionDecoderEntry& item : entries_)
            {
                if (!available.empty())
                    available += ", ";
                available += "'";
                available.append(item.type.data(), item.type.size());
                available += "'";
            }
            return Status::from_message(StatusCode::InvalidDescription, [&]()
            {
                return SushiLog::format_text(
                    "unknown detection task '{}'; registered decoders: {}", type, available);
            });
        }

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return entry->make();
        });
    }

    SushiRuntime::span<const DetectionDecoderEntry>
    DetectionDecoderRegistry::entries() const noexcept
    {
        return SushiRuntime::span<const DetectionDecoderEntry>(entries_.data(), entries_.size());
    }

    Status register_detection_decoders(DetectionDecoderRegistry& registry) noexcept
    {
        SA_TRY(registry.add(DetectionDecoderEntry{Detect::Anchor::K_ANCHOR_TASK_TYPE,
                                                  &make_anchor_detection_decoder}));
        SA_TRY(registry.add(
            DetectionDecoderEntry{Detect::Free::K_FREE_TASK_TYPE, &make_free_detection_decoder}));
        return registry.add(DetectionDecoderEntry{Detect::Yolox::K_YOLOX_TASK_TYPE,
                                                  &make_yolox_detection_decoder});
    }

} // namespace SushiAI::Vision::Inference
