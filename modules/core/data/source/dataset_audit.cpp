/**************************************************************************/
/* dataset_audit.cpp                                                      */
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
 * @file dataset_audit.cpp
 * @brief Implements the audit of a dataset's values and the search for files two splits share.
 * @author Mustafa Garip
 */

#include <SushiAI/data/dataset_audit.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Holds the running mean and spread of every channel, after Welford. */
            struct ChannelMoments
            {
                std::vector<std::uint64_t> counts; /**< Finite values seen per channel. */
                std::vector<double> means;         /**< Their mean so far. */
                std::vector<double> squares;       /**< Their squared deviations, summed. */
            };

            /** @brief Returns how many elements one sample of @p shape holds. */
            [[nodiscard]] std::size_t elements_of(const Shape& shape) noexcept
            {
                std::size_t elements = 1;
                for (int axis = 0; axis < shape.rank(); ++axis)
                    elements *= static_cast<std::size_t>(shape[axis]);

                return elements;
            }

            /**
             * @brief Adds @p count values, the channels interleaved, to @p moments.
             * @return How many of them are NaN or infinite; those are left out.
             */
            [[nodiscard]] std::uint64_t add_inputs(ChannelMoments& moments, const float* values,
                                                   std::size_t count) noexcept
            {
                const std::size_t channels = moments.means.size();
                std::uint64_t non_finite = 0;
                for (std::size_t i = 0; i < count; ++i)
                {
                    const double value = static_cast<double>(values[i]);
                    if (!std::isfinite(value))
                    {
                        ++non_finite;
                        continue;
                    }

                    const std::size_t c = i % channels;
                    ++moments.counts[c];
                    const double step = value - moments.means[c];
                    moments.means[c] += step / static_cast<double>(moments.counts[c]);
                    moments.squares[c] += step * (value - moments.means[c]);
                }

                return non_finite;
            }

            /** @brief Returns the class counts of @p role, adding them with @p classes zeros. */
            [[nodiscard]] std::vector<std::uint64_t>& counts_of(DatasetAudit& audit,
                                                                const std::string& role,
                                                                std::size_t classes)
            {
                for (ClassCounts& held : audit.classes)
                {
                    if (held.role == role)
                        return held.counts;
                }

                audit.classes.push_back({role, std::vector<std::uint64_t>(classes, 0)});
                return audit.classes.back().counts;
            }

            /**
             * @brief Checks the indices of an int32 target of one batch against its classes,
             *        counts them when the target is counted and records one fault for the rest.
             */
            void count_indices(DatasetAudit& audit, const TargetDescription& target,
                               const Batch& batch, const std::string& subject)
            {
                const BatchTarget* const held = find_target(batch.targets, target.role);
                if (held == nullptr)
                    return;

                const BatchTarget* const valid =
                    target.valid_role.empty() ? nullptr
                                              : find_target(batch.targets, target.valid_role);
                const float* const used =
                    valid != nullptr ? valid->values.data_as<float>() : nullptr;
                const std::int32_t* const indices = held->values.data_as<std::int32_t>();
                std::vector<std::uint64_t>* const counts =
                    target.is_counted ? &counts_of(audit, target.role,
                                                   static_cast<std::size_t>(target.classes))
                                      : nullptr;

                std::uint64_t outside = 0;
                std::int64_t first_outside = 0;
                const std::size_t count = static_cast<std::size_t>(held->values.num_elements);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const std::int64_t index = indices[i];
                    if ((used != nullptr && used[i] == 0.0f)
                        || (target.ignored_class && index == *target.ignored_class))
                        continue;
                    if (index < 0 || index >= target.classes)
                    {
                        if (outside++ == 0)
                            first_outside = index;
                    }
                    else if (counts != nullptr)
                        ++(*counts)[static_cast<std::size_t>(index)];
                }

                if (outside > 0)
                    audit.faults.push_back(
                        {AuditFaultKind::ClassOutOfRange, subject,
                         "'" + target.role + "' holds " + std::to_string(outside)
                             + " values outside its " + std::to_string(target.classes)
                             + " classes, the first " + std::to_string(first_outside)});
            }

            /**
             * @brief Counts a float32 "labels" role: the two answers of a yes-or-no value, or
             *        the positives of every column of several.
             */
            void count_flags(DatasetAudit& audit, const TargetDescription& target,
                             const Batch& batch)
            {
                const BatchTarget* const held = find_target(batch.targets, target.role);
                if (held == nullptr)
                    return;

                const std::size_t width = elements_of(target.sample_shape);
                const std::size_t classes = width == 1 ? 2 : width;
                std::vector<std::uint64_t>& counts = counts_of(audit, target.role, classes);
                const float* const flags = held->values.data_as<float>();
                const std::size_t count = static_cast<std::size_t>(held->values.num_elements);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const bool positive = flags[i] > 0.5f;
                    if (width == 1)
                        ++counts[positive ? 1 : 0];
                    else if (positive)
                        ++counts[i % width];
                }
            }

            /** @brief Records a fault for every float32 target of the batch that is not finite. */
            void check_targets(DatasetAudit& audit, const Batch& batch,
                               const std::string& subject)
            {
                for (const BatchTarget& target : batch.targets)
                {
                    if (target.values.dtype != DType::Float32)
                        continue;

                    const float* const values = target.values.data_as<float>();
                    const float* const end = values + target.values.num_elements;
                    const auto bad = std::count_if(values, end, [](float value)
                    {
                        return !std::isfinite(value);
                    });
                    if (bad > 0)
                        audit.faults.push_back({AuditFaultKind::NonFiniteTarget, subject,
                                                "'" + target.role + "' holds "
                                                    + std::to_string(bad)
                                                    + " values that are not finite"});
                }
            }

            /** @brief Adds one batch that was read to @p audit and @p moments. */
            void audit_batch(DatasetAudit& audit, ChannelMoments& moments,
                             const Dataset& dataset, const Batch& batch,
                             const std::string& subject)
            {
                audit.samples += static_cast<std::uint64_t>(batch.inputs.shape[0]);

                const std::size_t count = static_cast<std::size_t>(batch.inputs.num_elements);
                const std::uint64_t non_finite =
                    moments.means.empty()
                        ? 0
                        : add_inputs(moments, batch.inputs.data_as<float>(), count);
                if (non_finite > 0)
                    audit.faults.push_back({AuditFaultKind::NonFiniteInput, subject,
                                            std::to_string(non_finite)
                                                + " input values are not finite"});

                check_targets(audit, batch, subject);
                for (const TargetDescription& target : dataset.targets())
                {
                    if (target.dtype == DType::Int32 && target.classes > 0)
                        count_indices(audit, target, batch, subject);
                    else if (target.dtype == DType::Float32 && target.role == K_ROLE_LABELS)
                        count_flags(audit, target, batch);
                }
            }

            /** @brief Records a fault for every role whose classes are far from even. */
            void check_skew(DatasetAudit& audit, const AuditOptions& options)
            {
                for (const ClassCounts& held : audit.classes)
                {
                    if (held.counts.empty())
                        continue;

                    const auto range =
                        std::minmax_element(held.counts.begin(), held.counts.end());
                    const std::uint64_t rarest = *range.first;
                    const std::uint64_t commonest = *range.second;
                    if (rarest == 0)
                    {
                        const auto missing = range.first - held.counts.begin();
                        audit.faults.push_back(
                            {AuditFaultKind::ClassSkew, held.role,
                             "class " + std::to_string(missing) + " never occurs"});
                    }
                    else if (static_cast<double>(commonest)
                             >= options.skew_ratio * static_cast<double>(rarest))
                    {
                        audit.faults.push_back(
                            {AuditFaultKind::ClassSkew, held.role,
                             "the classes occur between " + std::to_string(rarest) + " and "
                                 + std::to_string(commonest) + " times"});
                    }
                }
            }

            /** @brief Returns the moments of as many channels as the inputs of @p dataset have. */
            [[nodiscard]] ChannelMoments moments_for(const Dataset& dataset)
            {
                ChannelMoments moments;
                if (dataset.sample_dtype() != DType::Float32)
                    return moments;

                const Shape shape = dataset.sample_shape();
                const std::size_t channels =
                    shape.rank() > 0 ? static_cast<std::size_t>(shape[shape.rank() - 1]) : 1;
                moments.counts.assign(channels, 0);
                moments.means.assign(channels, 0.0);
                moments.squares.assign(channels, 0.0);
                return moments;
            }

            /** @brief Walks @p dataset; an allocation throw escapes. */
            [[nodiscard]] Result<DatasetAudit> walk(const Dataset& dataset,
                                                    const AuditOptions& options)
            {
                DatasetAudit audit;
                ChannelMoments moments = moments_for(dataset);
                Batch batch;
                for (std::size_t index = 0; index < dataset.batch_count(); ++index)
                {
                    const std::string subject = "batch " + std::to_string(index);
                    const Status read = dataset.read(index, batch);
                    if (!read.is_ok())
                    {
                        audit.faults.push_back({AuditFaultKind::UnreadableBatch, subject,
                                                std::string(read.message())});
                        continue;
                    }
                    audit_batch(audit, moments, dataset, batch, subject);
                }

                check_skew(audit, options);
                for (std::size_t c = 0; c < moments.means.size(); ++c)
                {
                    const double seen =
                        static_cast<double>(std::max<std::uint64_t>(moments.counts[c], 1));
                    audit.channel_mean.push_back(moments.means[c]);
                    audit.channel_deviation.push_back(std::sqrt(moments.squares[c] / seen));
                }
                return audit;
            }
        } // namespace

        std::string_view describe_fault_kind(AuditFaultKind kind) noexcept
        {
            switch (kind)
            {
                case AuditFaultKind::UnreadableSplit:     return "unreadable split";
                case AuditFaultKind::UnreadableBatch:     return "unreadable batch";
                case AuditFaultKind::UnreadableFile:      return "unreadable file";
                case AuditFaultKind::CorruptImage:        return "corrupt image";
                case AuditFaultKind::CorruptMask:         return "corrupt mask";
                case AuditFaultKind::DegenerateBox:       return "degenerate box";
                case AuditFaultKind::BoxOutOfImage:       return "box out of its image";
                case AuditFaultKind::NonFiniteInput:      return "non-finite input";
                case AuditFaultKind::NonFiniteTarget:     return "non-finite target";
                case AuditFaultKind::ClassOutOfRange:     return "class out of range";
                case AuditFaultKind::ClassSkew:           return "class skew";
                case AuditFaultKind::SharedBetweenSplits: return "shared between splits";
            }
            return "fault";
        }

        Result<DatasetAudit> audit_dataset(const Dataset& dataset,
                                           const AuditOptions& options) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&dataset, &options]()
            {
                return walk(dataset, options);
            });
        }

        Result<std::vector<AuditFault>> find_shared_files(
            const std::vector<FileDigest>& first, const std::vector<FileDigest>& second) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&first, &second]()
            {
                std::map<std::pair<std::uint64_t, std::uint64_t>, const FileDigest*> held;
                for (const FileDigest& file : first)
                    held.emplace(std::make_pair(file.digest, file.bytes), &file);

                std::vector<AuditFault> faults;
                for (const FileDigest& file : second)
                {
                    const auto found = held.find(std::make_pair(file.digest, file.bytes));
                    if (found != held.end())
                        faults.push_back({AuditFaultKind::SharedBetweenSplits,
                                          file.file.u8string(),
                                          "holds the bytes of '"
                                              + found->second->file.u8string() + "'"});
                }
                return Result<std::vector<AuditFault>>(std::move(faults));
            });
        }

    } // namespace Data
} // namespace SushiAI
