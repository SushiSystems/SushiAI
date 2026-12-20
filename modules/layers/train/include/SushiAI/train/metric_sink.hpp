/**************************************************************************/
/* metric_sink.hpp                                                        */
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
 * @file metric_sink.hpp
 * @brief Declares the record of what one epoch measured and the interface that writes it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/metrics.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the record of the batches an epoch trained on. */
        inline constexpr std::string_view K_TRAIN_SPLIT = "train";

        /** @brief Names the record of the batches an epoch only evaluated. */
        inline constexpr std::string_view K_VALIDATION_SPLIT = "validation";

        /** @brief Names the loss among the values a record carries. */
        inline constexpr std::string_view K_LOSS_COLUMN = "loss";

        /** @brief Names whether a sink starts a file or goes on behind one a run left. */
        enum class SinkStart : std::uint8_t
        {
            Fresh,     /**< Nothing was written yet; a sink with a heading writes it. */
            Continued, /**< An earlier run wrote the start; the sink only appends records. */
        };

        /** @brief Holds what one split of one epoch measured. */
        struct MetricRecord
        {
            std::string_view split;     /**< K_TRAIN_SPLIT or K_VALIDATION_SPLIT. */
            std::int64_t epoch = 0;     /**< The epoch of the training, from 1. */
            std::int64_t updates = 0;   /**< The updates the run has finished. */
            std::optional<double> loss; /**< The mean loss; nothing for a split with none. */
            SushiRuntime::span<const Metric> metrics{}; /**< The mean of each metric. */
        };

        /**
         * @class MetricSink
         * @brief Writes one record of an epoch somewhere a person or a plotter reads it.
         */
        class MetricSink
        {
            public:
                virtual ~MetricSink() = default;

                /**
                 * @brief Writes @p record.
                 * @return Success, or InvalidFile when what the sink writes to refuses it.
                 */
                [[nodiscard]] virtual Status write(const MetricRecord& record) noexcept = 0;
        };
    } // namespace Train
} // namespace SushiAI
