/**************************************************************************/
/* detection_decoder_registry.hpp                                         */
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
 * @file detection_decoder_registry.hpp
 * @brief Declares DetectionDecoderRegistry and registration of built-in detection decoders.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Factory function that allocates one DetectionDecoder instance. */
    using DetectionDecoderFactory = std::unique_ptr<DetectionDecoder> (*)();

    /** @brief Pairs a model task type name with its decoder factory. */
    struct DetectionDecoderEntry
    {
        std::string_view type;              /**< Model task type, e.g. "yolox_detection". */
        DetectionDecoderFactory make = nullptr; /**< Allocates the decoder. */
    };

    /** @brief Value-typed registry mapping detection task types to decoder factories. */
    class DetectionDecoderRegistry final
    {
        public:
            /**
             * @brief Appends a decoder entry.
             * @return InvalidDescription when @p row has an empty type, null factory, or a
             *         duplicate type.
             */
            [[nodiscard]] Status add(const DetectionDecoderEntry& row) noexcept;

            /** @brief Returns the entry for @p type, or null when absent. */
            [[nodiscard]] const DetectionDecoderEntry* find(std::string_view type) const noexcept;

            /**
             * @brief Constructs a decoder for @p type.
             * @return The decoder, or InvalidDescription listing all registered task types.
             */
            [[nodiscard]] Result<std::unique_ptr<DetectionDecoder>> create(
                std::string_view type) const noexcept;

            /** @brief Returns every registered entry in insertion order. */
            [[nodiscard]] SushiRuntime::span<const DetectionDecoderEntry> entries() const noexcept;

        private:
            /// @brief Holds registered entries in insertion order.
            std::vector<DetectionDecoderEntry> entries_;
    };

    /**
     * @brief Registers `anchor_detection`, `anchor_free_detection` and `yolox_detection` into
     *        @p registry.
     * @return Success, or the first failure of DetectionDecoderRegistry::add().
     */
    [[nodiscard]] Status register_detection_decoders(
        DetectionDecoderRegistry& registry) noexcept;

} // namespace SushiAI::Vision::Inference
