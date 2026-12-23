/**************************************************************************/
/* quantize_run.hpp                                                       */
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
 * @file quantize_run.hpp
 * @brief Declares what `sushiai quantize` reads from its command line and does.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>
#include <string_view>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/imported_model_writer.hpp>

#include "quantization_setup.hpp"
#include "registries.hpp"

namespace SushiAI
{
    class ExecutionBackend;

    namespace Apps
    {
        /** @brief Holds the usage line a refused command line of `sushiai quantize` quotes. */
        inline constexpr std::string_view K_QUANTIZE_USAGE_LINE =
            "usage: sushiai quantize <model.json> <weights.sushi> --training <train.json> "
            "--output <quantised.sushi> [--force]";

        /** @brief Holds what the command line of one `sushiai quantize` states. */
        struct QuantizeRequest
        {
            std::filesystem::path model;    /**< The model file of the weights. */
            std::filesystem::path weights;  /**< Its float weights. */
            std::filesystem::path training; /**< Its block and data calibrate the scales. */
            std::filesystem::path output;   /**< The checkpoint with the scales. */
            IO::ExistingFiles existing = IO::ExistingFiles::Refuse; /**< For the output. */
        };

        /** @brief Holds what a quantisation wrote. */
        struct QuantizeReport
        {
            CalibratedScales scales;      /**< The layers fitted and the batches read. */
            std::filesystem::path output; /**< The written checkpoint. */
        };

        /**
         * @brief Reads the words behind the program name into a request.
         * @return The request, or InvalidDescription quoting the usage line.
         */
        [[nodiscard]] Result<QuantizeRequest> read_quantize_request(
            SushiRuntime::span<const std::string_view> arguments);

        /**
         * @brief Fits the scales of @p request's weights from its training data, without
         *        training, and writes weights and scales to one checkpoint.
         * @param backend Runs the observing passes.
         * @return What was fitted, or the failure of a file, a graph or a batch.
         */
        [[nodiscard]] Result<QuantizeReport> quantize_model(const QuantizeRequest& request,
                                                            const Registries& registries,
                                                            ExecutionBackend& backend);
    } // namespace Apps
} // namespace SushiAI
