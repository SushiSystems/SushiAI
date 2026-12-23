/**************************************************************************/
/* adapter_merge.hpp                                                      */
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
 * @file adapter_merge.hpp
 * @brief Declares the export that folds adapters and quantised weights into a plain file.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <filesystem>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/exported_model_writer.hpp>

#include "registries.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief What `sushiai export --merge-adapters` states. */
        struct AdapterMergeRequest
        {
            std::filesystem::path model;    /**< @brief The model file. */
            std::filesystem::path weights;  /**< @brief The base or complete weights. */
            std::filesystem::path adapter;  /**< @brief The adapter file; empty for none. */
            std::filesystem::path training; /**< @brief Its "adapters" or "quantization". */
            std::filesystem::path output;   /**< @brief The merged weight file. */
            IO::ExistingFiles existing = IO::ExistingFiles::Refuse; /**< @brief Overwrite. */
        };

        /** @brief What a merge wrote. */
        struct AdapterMergeReport
        {
            std::size_t records = 0; /**< @brief The tensors written. */
        };

        /**
         * @brief Folds the adapters and fake quantisations of the training file into weights.
         * @return InvalidDescription for a training file with neither block, an output that
         *         exists unless replaced, or the failure of a load, the merge or the write.
         */
        [[nodiscard]] Result<AdapterMergeReport> merge_adapter_weights(
            const AdapterMergeRequest& request, const Registries& registries);

    } // namespace Apps
} // namespace SushiAI
