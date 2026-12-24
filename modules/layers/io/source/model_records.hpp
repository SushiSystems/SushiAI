/**************************************************************************/
/* model_records.hpp                                                      */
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
 * @file model_records.hpp
 * @brief Declares the writer and the strict reader of the model-state records of a checkpoint.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/io/import_weights.hpp>
#include <SushiAI/nn/model_state.hpp>

namespace SushiAI::IO::Detail
{
    /** @brief Which entries of a model state a file of records carries. */
    enum class RecordScope : std::uint8_t
    {
        Model,   /**< @brief Every entry; adapter entries may be left out all together. */
        Adapter, /**< @brief The entries attached weight adapters declared. */
        Base,    /**< @brief The entries no weight adapter declared. */
    };

    /**
     * @brief Copies the elements of @p tensor to the host and writes them as record @p name.
     * @pre Every graph that writes the tensor has run; the copy waits for its queue.
     * @return Success, or the failure of the copy or of CheckpointWriter::write.
     */
    [[nodiscard]] Status write_tensor_record(CheckpointWriter& writer, const std::string& name,
                                             const SushiBLAS::Tensor& tensor);

    /**
     * @brief Reads the payload of @p record on the host and copies it into @p tensor.
     * @pre The record holds the tensor's dtype and shape.
     * @return Success, or the failure of CheckpointReader::read_payload or of the copy.
     */
    [[nodiscard]] Status read_tensor_payload(CheckpointReader& reader, const TensorRecord& record,
                                             const SushiBLAS::Tensor& tensor);

    /** @brief Returns how many entries of @p state a file of @p scope carries. */
    [[nodiscard]] std::uint32_t count_records(const NN::ModelState& state, RecordScope scope);

    /**
     * @brief Writes one record per entry of @p scope, in the order @p state lists them.
     * @pre Every graph that writes the state has run; the records wait for its queues.
     * @return Success, or the failure of CheckpointWriter::write.
     */
    [[nodiscard]] Status write_model_records(CheckpointWriter& writer, NN::ModelState& state,
                                             RecordScope scope = RecordScope::Model);

    /**
     * @brief Reads every model-state record of @p reader into the entries of @p scope.
     * @param path Names the file in a message.
     * @param rules The rules applied to each record name before the lookup.
     * @param fresh Name patterns of entries neither read nor required.
     * @return InvalidDescription for a pattern matching no entry; Incompatible or
     *         InvalidFile for a file that does not fit @p scope.
     */
    [[nodiscard]] Status read_model_records(CheckpointReader& reader,
                                            const std::filesystem::path& path,
                                            NN::ModelState& state,
                                            SushiRuntime::span<const RenameRule> rules,
                                            RecordScope scope = RecordScope::Model,
                                            SushiRuntime::span<const std::string> fresh = {});

    /**
     * @brief Opens @p path and reads its model-state records into @p state.
     * @return FileNotFound for an unreadable file, else what read_model_records() returns.
     */
    [[nodiscard]] Status read_model_file(const std::filesystem::path& path,
                                         NN::ModelState& state,
                                         SushiRuntime::span<const RenameRule> rules,
                                         SushiRuntime::span<const std::string> fresh);

} // namespace SushiAI::IO::Detail
