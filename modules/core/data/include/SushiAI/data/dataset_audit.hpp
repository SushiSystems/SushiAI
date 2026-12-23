/**************************************************************************/
/* dataset_audit.hpp                                                      */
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
 * @file dataset_audit.hpp
 * @brief Declares the faults and statistics an audit of a dataset and of its files reports.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/dataset.hpp>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Names what kind of fault an audit found. */
        enum class AuditFaultKind : std::uint8_t
        {
            UnreadableSplit,     /**< The reader refused the split. */
            UnreadableBatch,     /**< A batch could not be read. */
            UnreadableFile,      /**< A file is missing, empty or cannot be read. */
            CorruptImage,        /**< An image does not decode. */
            CorruptMask,         /**< A mask does not decode. */
            DegenerateBox,       /**< A box of no width or no height. */
            BoxOutOfImage,       /**< A box that reaches past its image. */
            NonFiniteInput,      /**< An input value that is NaN or infinite. */
            NonFiniteTarget,     /**< A target value that is NaN or infinite. */
            ClassOutOfRange,     /**< A class index outside [0, classes). */
            ClassSkew,           /**< A class with no sample, or far rarer than another. */
            SharedBetweenSplits, /**< The same file bytes in two splits. */
        };

        /** @brief Returns the words a report prints for @p kind. */
        [[nodiscard]] std::string_view describe_fault_kind(AuditFaultKind kind) noexcept;

        /** @brief Holds one fault an audit found. */
        struct AuditFault
        {
            /** @brief What kind of fault it is. */
            AuditFaultKind kind = AuditFaultKind::UnreadableSplit;

            /** @brief What is at fault: a file, a batch or a role. */
            std::string subject;

            /** @brief What is wrong with it. */
            std::string detail;
        };

        /** @brief Holds how often each class of one role occurs. */
        struct ClassCounts
        {
            /** @brief The target role counted. */
            std::string role;

            /** @brief Element c counts the samples, objects or pixels of class c. */
            std::vector<std::uint64_t> counts;
        };

        /** @brief Holds what identifies the bytes of one sample file. */
        struct FileDigest
        {
            /** @brief The file. */
            std::filesystem::path file;

            /** @brief The FNV-1a hash of its bytes. */
            std::uint64_t digest = 0;

            /** @brief How many bytes it holds. */
            std::uint64_t bytes = 0;
        };

        /** @brief Holds what an audit of the files of one split found. */
        struct FileAudit
        {
            /** @brief The faults, in the order the files were met. */
            std::vector<AuditFault> faults;

            /** @brief One digest per sample file that could be read, masks left out. */
            std::vector<FileDigest> files;
        };

        /** @brief Holds what an audit of the values of one dataset found. */
        struct DatasetAudit
        {
            /** @brief How many samples the batches that could be read hold. */
            std::uint64_t samples = 0;

            /**
             * @brief The mean of the finite input values of each channel, the channel being the
             *        last extent of a sample; empty for inputs that are not float32.
             */
            std::vector<double> channel_mean;

            /** @brief The deviation of each channel, over all of its values. */
            std::vector<double> channel_deviation;

            /** @brief The class counts of every role that holds classes. */
            std::vector<ClassCounts> classes;

            /** @brief The faults, batch by batch, then the class skew. */
            std::vector<AuditFault> faults;
        };

        /** @brief Holds what an audit of values is told to tolerate. */
        struct AuditOptions
        {
            /** @brief A role whose commonest class is this many times its rarest is skewed. */
            double skew_ratio = 10.0;
        };

        /**
         * @brief Reads every batch of @p dataset once and reports what its values hold.
         *
         * A batch that cannot be read is a fault and the audit goes on with the next one.
         * @return The report, or OutOfMemory when it cannot be built.
         */
        [[nodiscard]] Result<DatasetAudit> audit_dataset(const Dataset& dataset,
                                                         const AuditOptions& options = {}) noexcept;

        /**
         * @brief Returns one SharedBetweenSplits fault per file of @p second whose bytes a file
         *        of @p first holds too.
         * @return The faults, in the order of @p second, or OutOfMemory.
         */
        [[nodiscard]] Result<std::vector<AuditFault>> find_shared_files(
            const std::vector<FileDigest>& first, const std::vector<FileDigest>& second) noexcept;

    } // namespace Data
} // namespace SushiAI
