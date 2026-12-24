/**************************************************************************/
/* model_records.cpp                                                      */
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
 * @file model_records.cpp
 * @brief Implements the writer and the strict reader of the model-state records.
 * @author Mustafa Garip
 */

#include "model_records.hpp"

#include <cstddef>
#include <fstream>
#include <ios>
#include <string>
#include <unordered_set>
#include <vector>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/optim/name_pattern.hpp>

namespace SushiAI::IO::Detail
{
    namespace
    {
        /** @brief Returns a zeroed host buffer as large as the elements of @p tensor. */
        [[nodiscard]] Result<std::vector<unsigned char>> host_buffer(
            const SushiBLAS::Tensor& tensor)
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&tensor]()
            {
                return std::vector<unsigned char>(static_cast<std::size_t>(tensor.num_elements)
                                                  * dtype_size(tensor.dtype));
            });
        }

        /** @brief Reports whether a file of @p scope carries @p entry. */
        [[nodiscard]] bool is_in_scope(const NN::StateEntry& entry, RecordScope scope) noexcept
        {
            return scope == RecordScope::Model || entry.adapter == (scope == RecordScope::Adapter);
        }

        /** @brief Returns InvalidDescription for a pattern of @p fresh no entry matches. */
        [[nodiscard]] Status check_fresh_patterns(const std::filesystem::path& path,
                                                  const NN::ModelState& state,
                                                  SushiRuntime::span<const std::string> fresh)
        {
            for (const std::string& pattern : fresh)
            {
                bool matched = false;
                for (const NN::StateEntry& entry : state.entries())
                    matched = matched || Optim::matches_name_pattern(pattern, entry.name);

                SA_FAIL_IF(!matched, StatusCode::InvalidDescription,
                           "'{}' is loaded with the fresh pattern '{}', which matches no entry "
                           "of this model",
                           path.string(), pattern);
            }

            return Status();
        }

        /** @brief Reads the payload of @p record off the stream and drops it. */
        [[nodiscard]] Status skip_payload(CheckpointReader& reader, const TensorRecord& record)
        {
            SA_TRY_ASSIGN(std::vector<unsigned char> discarded,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&record]()
            {
                return std::vector<unsigned char>(
                    static_cast<std::size_t>(record.payload_bytes()));
            }));

            return reader.read_payload(record, discarded.data());
        }

        /** @brief Returns Incompatible naming the first entry of @p scope left unsupplied. */
        [[nodiscard]] Status check_supplied(const std::filesystem::path& path,
                                            const NN::ModelState& state,
                                            const std::unordered_set<std::string>& supplied,
                                            RecordScope scope,
                                            SushiRuntime::span<const std::string> fresh)
        {
            bool adapters_given = scope == RecordScope::Adapter;
            for (const NN::StateEntry& entry : state.entries())
                adapters_given = adapters_given || (entry.adapter && supplied.count(entry.name) > 0);

            for (const NN::StateEntry& entry : state.entries())
            {
                const bool required = (entry.adapter && scope == RecordScope::Model
                                           ? adapters_given
                                           : is_in_scope(entry, scope))
                                      && !Optim::matches_any_pattern(fresh, entry.name);
                SA_FAIL_IF(required && supplied.count(entry.name) == 0, StatusCode::Incompatible,
                           "'{}' does not supply this model's '{}'", path.string(), entry.name);
            }

            return Status();
        }
    } // namespace

    Status write_tensor_record(CheckpointWriter& writer, const std::string& name,
                               const SushiBLAS::Tensor& tensor)
    {
        SA_TRY_ASSIGN(std::vector<unsigned char> bytes, host_buffer(tensor));
        // Kernels write only storage outside host memory, so only its queue holds work to wait for.
        if (tensor.storage && tensor.storage->residency() != SushiRuntime::Residency::Host)
        {
            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Execute, [&tensor]()
            {
                tensor.storage->queue().wait();
                return Status();
            }));
        }
        SA_TRY(copy_to_host(tensor, 0, tensor.num_elements, dtype_size(tensor.dtype),
                            bytes.data()));

        return writer.write(record_for(name, tensor), bytes.data());
    }

    Status read_tensor_payload(CheckpointReader& reader, const TensorRecord& record,
                               const SushiBLAS::Tensor& tensor)
    {
        SA_TRY_ASSIGN(std::vector<unsigned char> bytes, host_buffer(tensor));
        SA_TRY(reader.read_payload(record, bytes.data()));

        return copy_from_host(tensor, 0, tensor.num_elements, dtype_size(tensor.dtype),
                              bytes.data());
    }

    std::uint32_t count_records(const NN::ModelState& state, RecordScope scope)
    {
        std::uint32_t count = 0;
        for (const NN::StateEntry& entry : state.entries())
        {
            if (is_in_scope(entry, scope))
                ++count;
        }

        return count;
    }

    Status write_model_records(CheckpointWriter& writer, NN::ModelState& state, RecordScope scope)
    {
        for (const NN::StateEntry& entry : state.entries())
        {
            if (!is_in_scope(entry, scope))
                continue;

            SA_TRY_ASSIGN(SushiBLAS::Tensor* tensor, state.tensor(entry.state));
            SA_TRY(write_tensor_record(writer, entry.name, *tensor));
        }

        return Status();
    }

    Status read_model_records(CheckpointReader& reader, const std::filesystem::path& path,
                              NN::ModelState& state, SushiRuntime::span<const RenameRule> rules,
                              RecordScope scope, SushiRuntime::span<const std::string> fresh)
    {
        SA_TRY(check_fresh_patterns(path, state, fresh));

        // The renamed names the file has supplied; a name in here is never accepted twice.
        std::unordered_set<std::string> supplied;
        while (reader.read_count() < reader.count())
        {
            SA_TRY_ASSIGN(const TensorRecord record, reader.next());

            SA_TRY_ASSIGN(const std::string target,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&]()
            {
                return renamed(record.name, rules);
            }));

            const Result<SushiBLAS::Tensor*> found = state.tensor(target);
            SA_FAIL_IF(!found.has_value(), StatusCode::Incompatible,
                       "'{}' holds '{}', which renames to '{}', and this model has no such "
                       "entry",
                       path.string(), record.name, target);
            SushiBLAS::Tensor* tensor = found.value();

            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                SA_FAIL_IF(!supplied.insert(target).second, StatusCode::Incompatible,
                           "'{}' supplies '{}' twice", path.string(), target);
                return Status();
            }));

            // A fresh entry keeps what it holds, whatever shape the file's record has.
            if (Optim::matches_any_pattern(fresh, target))
            {
                SA_TRY(skip_payload(reader, record));
                continue;
            }

            SA_FAIL_IF(record.dtype != tensor->dtype, StatusCode::Incompatible,
                       "'{}' holds '{}' as {}, but this model's is {}",
                       path.string(), record.name,
                       dtype_name(record.dtype), dtype_name(tensor->dtype));

            const Shape expected = shape_of(*tensor);
            SA_FAIL_IF(record.shape != expected, StatusCode::Incompatible,
                       "'{}' holds '{}' with shape {}, but this model's is {}",
                       path.string(), record.name,
                       record.shape.to_string(), expected.to_string());

            SA_TRY(read_tensor_payload(reader, record, *tensor));
        }

        return check_supplied(path, state, supplied, scope, fresh);
    }

    Status read_model_file(const std::filesystem::path& path, NN::ModelState& state,
                           SushiRuntime::span<const RenameRule> rules,
                           SushiRuntime::span<const std::string> fresh)
    {
        std::ifstream in(path, std::ios::binary);
        SA_FAIL_IF(!in, StatusCode::FileNotFound, "could not open '{}' for reading",
                   path.string());
        SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

        // A run-state section follows the model records and is left unread.
        return read_model_records(reader, path, state, rules, RecordScope::Model, fresh);
    }

} // namespace SushiAI::IO::Detail
