/**************************************************************************/
/* train_config.hpp                                                       */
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
 * @file train_config.hpp
 * @brief Declares training and evaluation configuration loaders and specifications.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Config
    {
        /** @brief The train-file version this build writes; it reads this one and every older. */
        inline constexpr std::int64_t K_TRAIN_VERSION = 9;

        /** @brief The first train-file version that may carry the "cluster" key. */
        inline constexpr std::int64_t K_TRAIN_CLUSTER_VERSION = 2;

        /** @brief The first train-file version that may carry the "deterministic" key. */
        inline constexpr std::int64_t K_TRAIN_DETERMINISTIC_VERSION = 3;

        /** @brief The first train-file version that may carry the "checkpoint_every" key. */
        inline constexpr std::int64_t K_TRAIN_CHECKPOINT_EVERY_VERSION = 4;

        /** @brief The first train-file version that may carry the "work_sharing" key. */
        inline constexpr std::int64_t K_TRAIN_WORK_SHARING_VERSION = 6;

        /**
         * @brief The first train-file version that may carry "precision", "fusion",
         *        "rematerialise", "parameter_groups", "grad_accum_steps", "ema",
         *        "averaged_weights", "freeze", "freeze_batchnorm", "warmup", "adapters",
         *        "adapter_checkpoint", "quantization", "nominal_batch_size", "initialization",
         *        "sam" and "fresh_weights".
         */
        inline constexpr std::int64_t K_TRAIN_GRAPH_KEYS_VERSION = 7;

        /** @brief The first train-file version that may carry the "replay" key. */
        inline constexpr std::int64_t K_TRAIN_REPLAY_VERSION = 8;

        /** @brief The first train-file version that may carry the "product_precision" key. */
        inline constexpr std::int64_t K_TRAIN_PRODUCT_PRECISION_VERSION = 9;

        /** @brief The standalone data-file version this build reads. */
        inline constexpr std::int64_t K_DATA_VERSION = 1;

        /** @brief Names the key and the type of a data block that states a reader, not a type. */
        inline constexpr std::string_view K_READER_DATA_TYPE = "reader";

        /**
         * @struct DataSpec
         * @brief Where a run's batches come from.
         */
        struct DataSpec
        {
            /**
             * @brief The type a @c Data::DatasetRegistry row is found by, e.g. "rings".
             *
             * A block that spells "reader" and no "type" holds @ref K_READER_DATA_TYPE.
             */
            std::string type;

            /** @brief Every other key, and "reader" too; the dataset's factory validates them. */
            Value attributes;
        };

        /**
         * @struct DetectionSettings
         * @brief The thresholds of a detection report; a key the file omits stays unset.
         */
        struct DetectionSettings
        {
            /** @brief The score a detection must exceed to be printed, in [0, 1]. */
            std::optional<float> score_threshold;

            /** @brief The suppression measure above which the lower-scoring box goes, in (0, 1]. */
            std::optional<float> suppression_threshold;

            /** @brief The score a detection must exceed to count for the precision, in [0, 1]. */
            std::optional<float> confidence_floor;
        };

        /**
         * @struct DataDocument
         * @brief A standalone data file: the data of a run and the thresholds of its report.
         */
        struct DataDocument
        {
            /** @brief Where the batches come from. */
            DataSpec data;

            /** @brief The thresholds of a detection report. */
            DetectionSettings detection;
        };

        /** @brief Names what the count of a CheckpointEvery counts. */
        enum class CheckpointUnit : std::uint8_t
        {
            None,    /**< The run writes its checkpoint once, at the end. */
            Epochs,  /**< The run writes after the last batch of every count-th epoch. */
            Batches, /**< The run writes after every count-th update. */
        };

        /**
         * @struct CheckpointEvery
         * @brief How often a run writes its checkpoint before the end.
         */
        struct CheckpointEvery
        {
            /** @brief Names what the count counts. */
            CheckpointUnit unit = CheckpointUnit::None;

            /** @brief Holds the number of epochs or updates between two writes; 0 with None. */
            std::int64_t count = 0;
        };

        /**
         * @struct ValidationSpec
         * @brief Holds the "validation" object of a training file: the batches a run only
         *        evaluates, and how often.
         */
        struct ValidationSpec
        {
            /** @brief Where the batches come from; read as the "data" of the file is. */
            DataSpec data;

            /** @brief Holds how many epochs pass between two evaluations; 1 when unstated. */
            std::int64_t every_epochs = 1;

            /** @brief Whether the averaged weights of "ema" are evaluated, not the trained. */
            bool use_ema = false;
        };

        /** @brief Holds the "teacher" object: the model a distillation run learns from. */
        struct TeacherSpec
        {
            bool averaged = false; /**< @brief The student under the "ema" average. */
            std::filesystem::path model;   /**< @brief A frozen teacher's model file. */
            std::filesystem::path weights; /**< @brief A frozen teacher's weights. */

            /** @brief Holds each batch role it fills and the output that fills it. */
            std::vector<std::pair<std::string, std::string>> roles;
        };

        /** @brief Names whether the run's engine shares an operation among devices, and for what. */
        enum class WorkSharing : std::uint8_t
        {
            Off,    /**< Every operation runs whole on one device; the file spells it "off". */
            Time,   /**< Parts are sized for the shortest step; the file spells it "time". */
            Energy, /**< Parts are sized for the least energy; the file spells it "energy". */
        };

        /**
         * @brief Returns how a training file spells @p sharing.
         * @return A null-terminated literal owned by the library; never null.
         */
        [[nodiscard]] const char* work_sharing_name(WorkSharing sharing) noexcept;

        /** @brief How a float32 matrix product may round its factors, aliased from SushiBLAS. */
        using ProductPrecision = SushiBLAS::Core::ProductPrecision;

        /**
         * @brief Returns how a file or a flag spells @p precision.
         * @return A null-terminated literal owned by the library; never null.
         */
        [[nodiscard]] const char* product_precision_name(ProductPrecision precision) noexcept;

        /**
         * @brief Returns the precision @p text spells, as product_precision_name() does.
         * @param context What holds the text, for a diagnostic.
         * @return InvalidDescription, naming both spellings, for any other text.
         */
        [[nodiscard]] Result<ProductPrecision> parse_product_precision(
            std::string_view text, std::string_view context) noexcept;

        /**
         * @struct TrainSpec
         * @brief One training run, end to end.
         */
        struct TrainSpec
        {
            /** @brief The architecture file, resolved against this file's directory. */
            std::filesystem::path model_path;

            /** @brief How often the run writes its checkpoint before the end. */
            CheckpointEvery checkpoint_every;

            /** @brief The type a @c Train::ObjectiveRegistry row is found by, e.g. "anchor". */
            std::string objective_type;

            /** @brief The objective's own keys. */
            Value objective_attributes;

            /** @brief Where the batches come from. */
            DataSpec data;

            /** @brief The @c Optim::K_OPTIMIZER_REGISTRY key, e.g. "adamw". */
            std::string optimizer_type;

            /** @brief The optimizer's own keys. */
            Value optimizer_attributes;

            /**
             * @brief Holds the "schedule" object of the file, null when the file has none.
             *
             * This module reads none of it; @c Optim::read_rate_schedule does.
             */
            Value schedule;

            /** @brief How many passes over the dataset; at least one. */
            std::int64_t epochs = 1;

            /** @brief The "seed" as the file states it, 0 when absent; read_run_seed() checks it. */
            std::int64_t seed = 0;

            /** @brief The weight file the run starts from; empty means initialise the model. */
            std::filesystem::path weights;

            /**
             * @brief Holds the "fresh_weights" patterns: the records of 'weights' a run draws
             *        anew instead of loading, empty when the file has none.
             */
            std::vector<std::string> fresh_weights;

            /** @brief The checkpoint whose model state and run state the run goes on from. */
            std::filesystem::path resume;

            /** @brief Where to write the checkpoint; empty means do not write one. */
            std::filesystem::path checkpoint;

            /**
             * @brief Holds the "cluster" object of the file, null when the file has none.
             *
             * This module reads none of it; @c Distribution::ClusterSection::read does.
             */
            Value cluster;

            /**
             * @brief The "deterministic" key; true gives the same weights from the same
             *        files, seed and device, bit for bit.
             *
             * While it is true, a key that asks for an unordered path is refused when the file
             * is read, naming the key. No key asks for one today.
             */
            bool deterministic = true;

            /** @brief The "work_sharing" key; Off when the file has none. */
            WorkSharing work_sharing = WorkSharing::Off;

            /**
             * @brief The "replay" key; true lets the runtime record a step as one command graph
             *        and launch it whole, false submits every task at every step.
             *
             * Both give the same bytes.
             */
            bool replay = true;

            /** @brief The "product_precision" key; every bit is kept when the file has none. */
            ProductPrecision product_precision = ProductPrecision::Float32;

            /**
             * @brief Holds the "precision" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Graph::read_precision_section does.
             */
            Value precision;

            /**
             * @brief Holds the "fusion" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Graph::read_fusion_section does.
             */
            Value fusion;

            /**
             * @brief Holds the "rematerialise" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Graph::read_rematerialise_section does.
             */
            Value rematerialise;

            /**
             * @brief Holds the "parameter_groups" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Train::read_parameter_groups does.
             */
            Value parameter_groups;

            /**
             * @brief Holds the "initialization" value of the file, null when the file has none.
             *
             * This module reads none of it; @c NN::read_init_policy does.
             */
            Value initialization;

            /**
             * @brief Holds the "multi_scale" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Vision::Training::read_multi_scale_section does.
             */
            Value multi_scale;

            /**
             * @brief Holds the "freeze" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Train::read_freeze_rules does.
             */
            Value freeze;

            /** @brief Whether a wholly frozen batch normalisation keeps its running statistics. */
            bool freeze_batchnorm = false;

            /**
             * @brief Holds the "adapters" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Train::read_adapter_plan does.
             */
            Value adapters;

            /**
             * @brief Holds the "quantization" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Train::read_quantization_plan does.
             */
            Value quantization;

            /**
             * @brief Holds the "sam" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Optim::read_sharpness_section does.
             */
            Value sam;

            /** @brief Holds where the adapter parameters alone are written; empty for none. */
            std::filesystem::path adapter_checkpoint;

            /** @brief Holds how many batches one update reads; 1 when the file has no key. */
            std::int64_t grad_accum_steps = 1;

            /**
             * @brief Holds the "warmup" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Train::read_warmup_section does.
             */
            Value warmup;

            /** @brief Holds the batch size the weight decay is stated for; 0 scales nothing. */
            std::int64_t nominal_batch_size = 0;

            /**
             * @brief Holds the "ema" value of the file, null when the file has none.
             *
             * This module reads none of it; @c Optim::read_ema_section does.
             */
            Value ema;

            /** @brief Where to write the averaged weights of the run; empty means write none. */
            std::filesystem::path averaged_weights;

            /** @brief Holds the "validation" object of the file; nothing when it has none. */
            std::optional<ValidationSpec> validation;

            /** @brief Holds the "teacher" object; nothing when the file has none. */
            std::optional<TeacherSpec> teacher;

            /**
             * @brief Holds the "early_stopping" value of the file, null when it has none.
             *
             * This module reads none of it; @c Train::read_early_stopping_section does.
             */
            Value early_stopping;

            /**
             * @brief Holds the "checkpoint_policy" value of the file, null when it has none.
             *
             * This module reads none of it; @c Train::read_checkpoint_policy_section does.
             */
            Value checkpoint_policy;

            /**
             * @brief Holds the "spike_guard" value of the file, null when it has none.
             *
             * This module reads none of it; @c Train::read_spike_guard_section does.
             */
            Value spike_guard;

            /**
             * @brief Holds the "metric_sinks" value of the file, null when it has none.
             *
             * This module reads none of it; @c Train::read_metric_sinks_section does.
             */
            Value metric_sinks;

            /**
             * @brief The "save_on_signal" key; true ends a run behind the update it is in
             *        when the process is interrupted, and writes "checkpoint" where it stood.
             */
            bool save_on_signal = false;

            /** @brief The directory the file's relative paths resolve against. */
            std::filesystem::path base;
        };

        /**
         * @brief Parses a train document into a @ref TrainSpec.
         * @param root Parsed document value tree.
         * @param origin Context description for diagnostics.
         * @param base Directory relative paths resolve against.
         * @return The parsed specification; InvalidFile for a version this build does not read,
         *         InvalidDescription for a missing key or an invalid value.
         */
        [[nodiscard]] Result<TrainSpec> parse_train(const Value& root, std::string_view origin,
                                                    const std::filesystem::path& base) noexcept;

        /**
         * @brief Reads, parses, and validates the train configuration file.
         * @param path Path to train configuration file.
         * @return The parsed specification; FileNotFound or InvalidFile when the file cannot be
         *         read or parsed, else what parse_train returns.
         */
        [[nodiscard]] Result<TrainSpec> load_train(const std::filesystem::path& path) noexcept;

        /**
         * @brief Checks that a run states at most one file to start from.
         * @param origin What to call the document in a diagnostic, usually a path.
         * @return InvalidDescription when @p spec states both "weights" and "resume".
         */
        [[nodiscard]] Status check_start(const TrainSpec& spec, std::string_view origin) noexcept;

        /**
         * @brief Returns the seed of the random sites of a run, as a training graph takes it.
         * @param origin What to call the document in a diagnostic, usually a path.
         * @return The seed, or InvalidDescription when @p spec states a negative one.
         */
        [[nodiscard]] Result<std::uint64_t> read_run_seed(const TrainSpec& spec,
                                                          std::string_view origin) noexcept;

        /**
         * @brief Turns a parsed data document into a @ref DataSpec.
         * @param root The parsed document.
         * @param origin What to call it in a diagnostic, usually a path.
         * @param base Directory a relative data folder resolves against; empty keeps it.
         * @return The spec; InvalidFile for an absent or wrong version, InvalidDescription for
         *         an unknown key.
         */
        [[nodiscard]] Result<DataSpec> parse_data(const Value& root, std::string_view origin,
                                                  const std::filesystem::path& base) noexcept;

        /**
         * @brief Reads, parses and validates the data file at @p path.
         * @param path The file to read.
         * @return The spec; FileNotFound or InvalidFile when the file cannot be read or is not
         *         valid JSON, else what parse_data returns.
         */
        [[nodiscard]] Result<DataSpec> load_data(const std::filesystem::path& path) noexcept;

        /**
         * @brief Turns a parsed data document into a @ref DataDocument with its "detection" object.
         * @param root The parsed document.
         * @param origin What to call it in a diagnostic, usually a path.
         * @param base Directory a relative data folder resolves against; empty keeps it.
         * @return The document; InvalidFile for a wrong version, InvalidDescription for an
         *         unknown key, a threshold out of its range, or a floor above the score.
         */
        [[nodiscard]] Result<DataDocument> parse_data_document(
            const Value& root, std::string_view origin,
            const std::filesystem::path& base) noexcept;

        /**
         * @brief Reads, parses and validates the data file at @p path, with its thresholds.
         * @param path The file to read.
         * @return The document; FileNotFound or InvalidFile when the file cannot be read or is
         *         not valid JSON, else what parse_data_document returns.
         */
        [[nodiscard]] Result<DataDocument> load_data_document(
            const std::filesystem::path& path) noexcept;

    } // namespace Config
} // namespace SushiAI
