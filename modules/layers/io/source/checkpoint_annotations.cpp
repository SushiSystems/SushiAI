/**************************************************************************/
/* checkpoint_annotations.cpp                                             */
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
 * @file checkpoint_annotations.cpp
 * @brief Implements the reading and writing of the annotations of a checkpoint.
 * @author Mustafa Garip
 */

#include <SushiAI/io/checkpoint_annotations.hpp>

#include <cstdint>
#include <fstream>
#include <string>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "committed_file.hpp"

namespace SushiAI
{
    namespace IO
    {
        namespace
        {
            /** @brief Returns @p held with each of @p given replacing or following it. */
            [[nodiscard]] std::vector<CheckpointAnnotation> merged(
                std::vector<CheckpointAnnotation> held,
                SushiRuntime::span<const CheckpointAnnotation> given)
            {
                for (const CheckpointAnnotation& entry : given)
                {
                    bool replaced = false;
                    for (CheckpointAnnotation& kept : held)
                    {
                        if (kept.name == entry.name)
                        {
                            kept.value = entry.value;
                            replaced = true;
                        }
                    }

                    if (!replaced)
                        held.push_back(entry);
                }

                return held;
            }

            /** @brief Copies the next record of @p reader and its payload into @p writer. */
            [[nodiscard]] Status copy_record(CheckpointReader& reader, CheckpointWriter& writer)
            {
                SA_TRY_ASSIGN(const TensorRecord record, reader.next());

                std::vector<unsigned char> bytes;
                SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate,
                                              [&bytes, &record]()
                {
                    bytes.resize(record.payload_bytes());
                    return Status();
                }));
                SA_TRY(reader.read_payload(record, bytes.data()));

                return writer.write(record, bytes.data());
            }

            /** @brief Writes every section of @p input with @p given merged into @p out. */
            [[nodiscard]] Status copy_annotated(
                const std::filesystem::path& input,
                SushiRuntime::span<const CheckpointAnnotation> given, std::ofstream& out)
            {
                std::ifstream in(input, std::ios::binary);
                SA_FAIL_IF(!in, StatusCode::InvalidFile, "cannot open '{}' for reading",
                           input.string());
                SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

                SA_TRY_ASSIGN(const std::vector<CheckpointAnnotation> annotations,
                              SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                           [&reader, &given]()
                {
                    return merged(reader.annotations(), given);
                }));
                SA_TRY_ASSIGN(CheckpointWriter writer,
                              CheckpointWriter::create(
                                  out, reader.count(), reader.run_state_count(),
                                  SushiRuntime::span<const CheckpointAnnotation>(
                                      annotations.data(), annotations.size())));

                while (reader.read_count() < reader.count())
                    SA_TRY(copy_record(reader, writer));

                if (reader.run_state_count() != 0)
                {
                    SA_TRY_ASSIGN(const std::string owner, reader.begin_run_state());
                    SA_TRY(writer.begin_run_state(owner));
                    while (reader.run_state_read_count() < reader.run_state_count())
                        SA_TRY(copy_record(reader, writer));
                }

                writer.finish();
                return Status();
            }
        } // namespace

        Result<std::vector<CheckpointAnnotation>> read_checkpoint_annotations(
            const std::filesystem::path& path) noexcept
        {
            std::ifstream in(path, std::ios::binary);
            SA_FAIL_IF(!in, StatusCode::InvalidFile, "cannot open '{}' for reading",
                       path.string());
            SA_TRY_ASSIGN(const CheckpointReader reader, CheckpointReader::open(in));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&reader]()
            {
                return reader.annotations();
            });
        }

        Status annotate_checkpoint(
            const std::filesystem::path& input, const std::filesystem::path& output,
            SushiRuntime::span<const CheckpointAnnotation> annotations) noexcept
        {
            return Detail::write_committed(output, [&](std::ofstream& out)
            {
                return copy_annotated(input, annotations, out);
            });
        }
    } // namespace IO
} // namespace SushiAI
