/**************************************************************************/
/* checkpoint_average.cpp                                                 */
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
 * @file checkpoint_average.cpp
 * @brief Defines average_checkpoints over the records of the checkpoint format.
 * @author Mustafa Garip
 */

#include <SushiAI/io/checkpoint_average.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/seam/seam.hpp>
#include "committed_file.hpp"

namespace SushiAI
{
    namespace IO
    {
        namespace
        {
            /** @brief Holds one record of the mean: its identity and its sum or its bytes. */
            struct MeanRecord
            {
                /** @brief Holds the name, the element type and the extents. */
                TensorRecord record;
                /** @brief Holds the sum of each element over the files read; empty when copied. */
                std::vector<double> sum;
                /** @brief Holds the payload of the first file, and of the mean once it is taken. */
                std::vector<unsigned char> bytes;
            };

            /** @brief Holds the records of the mean and where each name is among them. */
            struct MeanState
            {
                /** @brief Holds the records in the order the first file lists them. */
                std::vector<MeanRecord> records;
                /** @brief Maps the name of a record to its index in @c records. */
                std::unordered_map<std::string, std::size_t> index;
            };

            /** @brief Returns whether the elements of @p dtype are averaged, not copied. */
            [[nodiscard]] constexpr bool is_averaged(DType dtype) noexcept
            {
                return dtype == DType::Float32 || dtype == DType::Float64;
            }

            /** @brief Returns whether a record of @p dtype is an integer one, which is copied. */
            [[nodiscard]] constexpr bool is_copied(DType dtype) noexcept
            {
                return dtype == DType::Int32 || dtype == DType::Int64 || dtype == DType::UInt32;
            }

            /** @brief Adds the elements @p bytes hold as @p Element to @p sum. */
            template<typename Element>
            void add_elements(const std::vector<unsigned char>& bytes, std::vector<double>& sum)
            {
                for (std::size_t at = 0; at < sum.size(); ++at)
                {
                    Element element;
                    std::memcpy(&element, bytes.data() + at * sizeof(Element), sizeof(Element));
                    sum[at] += static_cast<double>(element);
                }
            }

            /** @brief Writes @p sum divided by @p files into @p bytes as @p Element. */
            template<typename Element>
            void write_mean(const std::vector<double>& sum, std::size_t files,
                            std::vector<unsigned char>& bytes)
            {
                for (std::size_t at = 0; at < sum.size(); ++at)
                {
                    const Element mean =
                        static_cast<Element>(sum[at] / static_cast<double>(files));
                    std::memcpy(bytes.data() + at * sizeof(Element), &mean, sizeof(Element));
                }
            }

            /** @brief Adds the payload @p bytes of an averaged record to its sum. */
            void add_payload(const std::vector<unsigned char>& bytes, MeanRecord& held)
            {
                if (held.record.dtype == DType::Float32)
                    add_elements<float>(bytes, held.sum);
                else
                    add_elements<double>(bytes, held.sum);
            }

            /** @brief Replaces the bytes of every averaged record by the mean over @p files. */
            void take_means(std::vector<MeanRecord>& records, std::size_t files)
            {
                for (MeanRecord& held : records)
                {
                    if (held.record.dtype == DType::Float32)
                        write_mean<float>(held.sum, files, held.bytes);
                    else if (held.record.dtype == DType::Float64)
                        write_mean<double>(held.sum, files, held.bytes);
                }
            }

            /**
             * @brief Reads the next record of @p reader and its payload.
             * @return The record with its bytes; Unsupported, naming the record, for a half or
             *         complex one; or the failure of the reader.
             */
            [[nodiscard]] Result<MeanRecord> read_record(CheckpointReader& reader,
                                                         const std::string& file)
            {
                MeanRecord read;
                SA_TRY_ASSIGN(read.record, reader.next());
                SA_FAIL_IF(!is_averaged(read.record.dtype) && !is_copied(read.record.dtype),
                           StatusCode::Unsupported,
                           "'{}' holds '{}' as {}; a mean of checkpoints averages float32 and "
                           "float64 records and copies integer ones",
                           file, read.record.name, dtype_name(read.record.dtype));

                read.bytes.resize(read.record.payload_bytes());
                SA_TRY(reader.read_payload(read.record, read.bytes.data()));
                return read;
            }

            /**
             * @brief Reads the model-state records of the first file as the start of the mean.
             * @return The state; Incompatible for a name the file holds twice; FileNotFound;
             *         or the failure of read_record().
             */
            [[nodiscard]] Result<MeanState> read_first(const std::filesystem::path& path)
            {
                const std::string file = path.string();
                std::ifstream in(path, std::ios::binary);
                SA_FAIL_IF(!in, StatusCode::FileNotFound, "could not open '{}' for reading",
                           file);

                SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
                MeanState state;
                while (reader.read_count() < reader.count())
                {
                    SA_TRY_ASSIGN(MeanRecord read, read_record(reader, file));
                    SA_FAIL_IF(!state.index.emplace(read.record.name, state.records.size()).second,
                               StatusCode::Incompatible, "'{}' supplies '{}' twice", file,
                               read.record.name);

                    if (is_averaged(read.record.dtype))
                    {
                        read.sum.assign(static_cast<std::size_t>(read.record.shape.num_elements()),
                                        0.0);
                        add_payload(read.bytes, read);
                    }

                    state.records.push_back(std::move(read));
                }

                return state;
            }

            /**
             * @brief Checks that @p read is the record @p held of the first file.
             * @return Success, or Incompatible naming both files and the record.
             */
            [[nodiscard]] Status check_same_record(const MeanRecord& read, const MeanRecord& held,
                                                   const std::string& file,
                                                   const std::string& first)
            {
                SA_FAIL_IF(read.record.dtype != held.record.dtype, StatusCode::Incompatible,
                           "'{}' holds '{}' as {}, but '{}' holds it as {}", file,
                           read.record.name, dtype_name(read.record.dtype), first,
                           dtype_name(held.record.dtype));
                SA_FAIL_IF(read.record.shape != held.record.shape, StatusCode::Incompatible,
                           "'{}' holds '{}' with shape {}, but '{}' holds it with shape {}",
                           file, read.record.name, read.record.shape.to_string(), first,
                           held.record.shape.to_string());
                return Status();
            }

            /**
             * @brief Adds the model-state records of a further file to the sums of @p state.
             * @param first Names the first file in a message.
             * @return Success; Incompatible for a record count, a name, an element type or
             *         extents that differ from the first file; FileNotFound; InvalidFile.
             */
            [[nodiscard]] Status add_file(const std::filesystem::path& path,
                                          const std::string& first, MeanState& state)
            {
                const std::string file = path.string();
                std::ifstream in(path, std::ios::binary);
                SA_FAIL_IF(!in, StatusCode::FileNotFound, "could not open '{}' for reading",
                           file);

                SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
                SA_FAIL_IF(reader.count() != state.records.size(), StatusCode::Incompatible,
                           "'{}' holds {} model-state records, but '{}' holds {}", file,
                           reader.count(), first, state.records.size());

                std::vector<bool> supplied(state.records.size(), false);
                while (reader.read_count() < reader.count())
                {
                    SA_TRY_ASSIGN(const MeanRecord read, read_record(reader, file));
                    const auto found = state.index.find(read.record.name);
                    SA_FAIL_IF(found == state.index.end(), StatusCode::Incompatible,
                               "'{}' holds '{}', which '{}' does not hold", file,
                               read.record.name, first);
                    SA_FAIL_IF(supplied[found->second], StatusCode::Incompatible,
                               "'{}' supplies '{}' twice", file, read.record.name);

                    supplied[found->second] = true;
                    MeanRecord& held = state.records[found->second];
                    SA_TRY(check_same_record(read, held, file, first));
                    if (is_averaged(held.record.dtype))
                        add_payload(read.bytes, held);
                }

                return Status();
            }

            /** @brief Writes @p records as the model state of the checkpoint at @p output. */
            [[nodiscard]] Status write_records(const std::vector<MeanRecord>& records,
                                               const std::filesystem::path& output)
            {
                return Detail::write_committed(output, [&](std::ofstream& out) -> Status
                {
                    SA_TRY_ASSIGN(CheckpointWriter writer,
                                  CheckpointWriter::create(
                                      out, static_cast<std::uint32_t>(records.size())));
                    for (const MeanRecord& held : records)
                    {
                        SA_TRY(writer.write(held.record, held.bytes.data()));
                    }

                    writer.finish();
                    return Status();
                });
            }

            /** @brief Counts the averaged and the copied records of @p records over @p files. */
            [[nodiscard]] AverageReport report_of(const std::vector<MeanRecord>& records,
                                                  std::size_t files) noexcept
            {
                AverageReport report;
                report.files = files;
                for (const MeanRecord& held : records)
                {
                    if (is_averaged(held.record.dtype))
                        ++report.averaged;
                    else
                        ++report.copied;
                }

                return report;
            }
        } // namespace

        Result<AverageReport> average_checkpoints(
            SushiRuntime::span<const std::filesystem::path> inputs,
            const std::filesystem::path& output) noexcept
        {
            SA_FAIL_IF(inputs.empty(), StatusCode::InvalidDescription,
                       "A mean of checkpoints needs at least one checkpoint, and none was given");

            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<AverageReport>
            {
                const std::string first = inputs[0].string();
                SA_TRY_ASSIGN(MeanState state, read_first(inputs[0]));
                for (std::size_t at = 1; at < inputs.size(); ++at)
                {
                    SA_TRY(add_file(inputs[at], first, state));
                }

                take_means(state.records, inputs.size());
                SA_TRY(write_records(state.records, output));
                return report_of(state.records, inputs.size());
            });
        }

    } // namespace IO
} // namespace SushiAI
