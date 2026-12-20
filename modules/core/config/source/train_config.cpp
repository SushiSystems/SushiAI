/**************************************************************************/
/* train_config.cpp                                                       */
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
 * @file train_config.cpp
 * @brief Implements training and data configuration parsing.
 * @author Mustafa Garip
 */

#include <SushiAI/config/train_config.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>

namespace SushiAI
{
    namespace Config
    {
        namespace
        {
            /** @brief Every key a train document may carry at the top level. */
            constexpr std::string_view K_TRAIN_KEYS[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint", "cluster",
                "deterministic", "checkpoint_every", "work_sharing",
                "precision", "fusion", "rematerialise", "parameter_groups",
                "grad_accum_steps", "ema", "averaged_weights",
                "validation", "early_stopping", "checkpoint_policy", "spike_guard",
                "metric_sinks", "save_on_signal",
            };

            /** @brief Every key the "validation" object may carry. */
            constexpr std::string_view K_VALIDATION_KEYS[] = {"data", "every_epochs", "use_ema"};

            /** @brief Every key a train document before K_TRAIN_GRAPH_KEYS_VERSION may carry. */
            constexpr std::string_view K_TRAIN_KEYS_BEFORE_GRAPH_KEYS[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint", "cluster",
                "deterministic", "checkpoint_every", "work_sharing",
            };

            /** @brief Every key a train document before K_TRAIN_WORK_SHARING_VERSION may carry. */
            constexpr std::string_view K_TRAIN_KEYS_BEFORE_WORK_SHARING[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint", "cluster",
                "deterministic", "checkpoint_every",
            };

            /** @brief Every work sharing a training file may spell, in enumerator order. */
            constexpr WorkSharing K_WORK_SHARINGS[] = {WorkSharing::Off, WorkSharing::Time,
                                                      WorkSharing::Energy};

            /** @brief Every key a train document before K_TRAIN_CHECKPOINT_EVERY_VERSION may carry. */
            constexpr std::string_view K_TRAIN_KEYS_BEFORE_CHECKPOINT_EVERY[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint", "cluster",
                "deterministic",
            };

            /** @brief Every key the "checkpoint_every" object may carry. */
            constexpr std::string_view K_CHECKPOINT_EVERY_KEYS[] = {"epochs", "batches"};

            /** @brief Every key a train document before K_TRAIN_DETERMINISTIC_VERSION may carry. */
            constexpr std::string_view K_TRAIN_KEYS_BEFORE_DETERMINISTIC[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint", "cluster",
            };

            /** @brief Every key a train document before K_TRAIN_CLUSTER_VERSION may carry. */
            constexpr std::string_view K_TRAIN_KEYS_BEFORE_CLUSTER[] = {
                "sushiai_train", "model", "objective", "data", "optimizer",
                "schedule", "epochs", "seed", "weights", "resume", "checkpoint",
            };

            /** @brief Every key a standalone data document may carry. */
            constexpr std::string_view K_DATA_KEYS[] = {"sushiai_data", "data"};

            /** @brief Every key a standalone data document read with its thresholds may carry. */
            constexpr std::string_view K_DATA_DOCUMENT_KEYS[] = {"sushiai_data", "data",
                                                                 "detection"};

            /** @brief Every key the "detection" object may carry. */
            constexpr std::string_view K_DETECTION_KEYS[] = {
                "score_threshold", "suppression_threshold", "confidence_floor",
            };

            /** @brief Wraps a literal key list as a span, for reject_unknown_keys. */
            template<std::size_t N>
            SushiRuntime::span<const std::string_view> as_span(const std::string_view (&keys)[N])
            {
                return SushiRuntime::span<const std::string_view>(keys, N);
            }

            /**
             * @brief Resolves @p text against @p base path lexically.
             * @param base Configuration directory path.
             * @param text Relative or absolute target path.
             * @return Resolved filesystem path.
             */
            std::filesystem::path resolve(const std::filesystem::path& base,
                                          const std::string& text)
            {
                const std::filesystem::path spelled(text);
                if (spelled.is_absolute()) return spelled;
                return base / spelled;
            }

            /**
             * @brief Reads the version of a train document: this build's or an older one.
             * @param root The document root.
             * @param origin What to call the document in a diagnostic.
             * @return The version, from 1 to K_TRAIN_VERSION; InvalidFile when the version is
             *         absent, no integer, or outside that range.
             */
            Result<std::int64_t> read_train_version(const Value& root, std::string_view origin)
            {
                // A version this build reads is checked as itself; any other as the current.
                std::int64_t expected = K_TRAIN_VERSION;
                if (root.kind() == Kind::Object && root.has("sushiai_train"))
                {
                    SA_TRY_ASSIGN(const Value& stated, root.at("sushiai_train", origin));
                    if (stated.kind() == Kind::Int)
                    {
                        SA_TRY_ASSIGN(const std::int64_t version, stated.as_int("'sushiai_train'"));
                        if (version >= 1 && version <= K_TRAIN_VERSION)
                            expected = version;
                    }
                }

                SA_TRY(require_version(root, "sushiai_train", expected, origin));
                return expected;
            }

            /**
             * @brief Reads a { "type": ..., ... } block into a type and its attributes.
             * @param root The document root.
             * @param key Which block, e.g. "optimizer".
             * @param origin What to call the document in a diagnostic.
             * @param type Set to the block's "type".
             * @param attributes Set to everything else the block carried.
             */
            Status read_typed_block(const Value& root, std::string_view key,
                                    std::string_view origin,
                                    std::string& type, Value& attributes)
            {
                const std::string context = "'" + std::string(origin) + "'s '"
                                          + std::string(key) + "'";
                SA_TRY_ASSIGN(const Value& block, root.at(key, origin));

                SA_FAIL_IF(block.kind() != Kind::Object, StatusCode::InvalidDescription,
                           "{} must be an object, but it is {}",
                           context, kind_name(block.kind()));

                SA_TRY_ASSIGN(const Value& stated_type, block.at("type", context));
                SA_TRY_ASSIGN(const std::string& stated, stated_type.as_string(context + " 'type'"));
                type = stated;

                // Stripping the type discriminator isolates component-specific attributes.
                attributes = block.without("type");
                return Status();
            }

            /** @brief Names the keys of a data block that hold the dataset's folder. */
            constexpr std::string_view K_DATA_FOLDER_KEYS[] = {"root", "directory"};

            /**
             * @brief Returns @p block with each relative string folder key resolved against @p base.
             * @param base The document's directory; empty leaves every folder as stated.
             * @return @p block itself when it is no object, holds no such string, or @p base is
             *         empty.
             */
            Value with_resolved_folders(const Value& block, const std::filesystem::path& base)
            {
                if (base.empty() || block.kind() != Kind::Object)
                    return block;
                std::vector<std::string> keys = block.keys();
                std::vector<Value> values = block.values();
                for (std::size_t index = 0; index < keys.size(); ++index)
                {
                    const bool folder = std::find(std::begin(K_DATA_FOLDER_KEYS),
                                                  std::end(K_DATA_FOLDER_KEYS),
                                                  keys[index]) != std::end(K_DATA_FOLDER_KEYS);
                    if (!folder || values[index].kind() != Kind::String)
                        continue;
                    Result<const std::string&> stated = values[index].as_string(keys[index]);
                    values[index] = Value::string(resolve(base, stated.value()).generic_string());
                }
                return Value::object(std::move(keys), std::move(values));
            }

            /**
             * @brief Reads the "data" block: a typed block, or one that states a reader.
             * @param root The document root.
             * @param origin What to call the document in a diagnostic.
             * @param base The document's directory, which a relative data folder resolves against.
             * @param data A block with "reader" and no "type" gets the type
             *             K_READER_DATA_TYPE and keeps every key; any other is a typed block.
             */
            Status read_data_block(const Value& root, std::string_view origin,
                                   const std::filesystem::path& base, DataSpec& data)
            {
                const Value absent;
                const Value& block = root.at_or("data", absent);

                if (block.has(K_READER_DATA_TYPE) && !block.has("type"))
                {
                    data.type = std::string(K_READER_DATA_TYPE);
                    data.attributes = with_resolved_folders(block, base);
                    return Status();
                }

                SA_TRY(read_typed_block(root, "data", origin, data.type, data.attributes));
                data.attributes = with_resolved_folders(data.attributes, base);
                return Status();
            }

            /**
             * @brief Reads the "validation" object of @p root, when it has one.
             * @param base The document's directory, which a relative data folder resolves against.
             * @return Nothing for an absent key; InvalidDescription for a value that is no
             *         object, an unknown key, an interval below 1, or "use_ema" without "ema".
             */
            Result<std::optional<ValidationSpec>> read_validation(
                const Value& root, std::string_view origin, const std::filesystem::path& base)
            {
                if (!root.has("validation"))
                    return std::optional<ValidationSpec>();

                const std::string where = "'" + std::string(origin) + "'s 'validation'";
                const Value absent;
                const Value& block = root.at_or("validation", absent);
                SA_FAIL_IF(block.kind() != Kind::Object, StatusCode::InvalidDescription,
                           "{} must be an object, but it is {}", where, kind_name(block.kind()));
                SA_TRY(block.reject_unknown_keys(where, as_span(K_VALIDATION_KEYS)));

                ValidationSpec validation;
                SA_TRY(read_data_block(block, where, base, validation.data));

                const Value one = Value::integer(1);
                SA_TRY_ASSIGN(validation.every_epochs,
                              block.at_or("every_epochs", one).as_int(where + " 'every_epochs'"));
                SA_FAIL_IF(validation.every_epochs <= 0, StatusCode::InvalidDescription,
                           "{} 'every_epochs' must be positive, but it is {}", where,
                           validation.every_epochs);

                const Value trained = Value::boolean(false);
                SA_TRY_ASSIGN(validation.use_ema,
                              block.at_or("use_ema", trained).as_bool(where + " 'use_ema'"));
                SA_FAIL_IF(validation.use_ema && !root.has("ema"), StatusCode::InvalidDescription,
                           "{} states 'use_ema' but the file has no 'ema' to average the "
                           "weights with",
                           where);

                return std::optional<ValidationSpec>(std::move(validation));
            }

            /**
             * @brief Reads the string under @p key of @p root as a path resolved against @p base.
             * @return The path, or InvalidDescription when the key is absent or no string.
             */
            Result<std::filesystem::path> read_path(const Value& root, std::string_view key,
                                                    std::string_view origin,
                                                    const std::filesystem::path& base)
            {
                SA_TRY_ASSIGN(const Value& stated, root.at(key, origin));
                SA_TRY_ASSIGN(const std::string& text,
                              stated.as_string("'" + std::string(origin) + "'s '"
                                               + std::string(key) + "'"));
                return resolve(base, text);
            }
        }

        namespace
        {
            /**
             * @brief Reads the "checkpoint_every" object of @p root; an absent key means None.
             * @return InvalidDescription unless the object names exactly one of "epochs" and
             *         "batches", a positive integer, or when the file has no "checkpoint" path.
             */
            Result<CheckpointEvery> read_checkpoint_every(const Value& root,
                                                          std::string_view origin) noexcept
            {
                CheckpointEvery every;
                if (!root.has("checkpoint_every"))
                    return every;

                SA_FAIL_IF(!root.has("checkpoint"), StatusCode::InvalidDescription,
                           "'{}' states 'checkpoint_every' but no 'checkpoint' to write to", origin);

                const Value absent;
                const Value& block = root.at_or("checkpoint_every", absent);
                SA_TRY(block.reject_unknown_keys(origin, as_span(K_CHECKPOINT_EVERY_KEYS)));
                const bool epochs = block.has("epochs");
                const bool batches = block.has("batches");
                SA_FAIL_IF(epochs == batches, StatusCode::InvalidDescription,
                           "'{}'s 'checkpoint_every' must name exactly one of 'epochs' and "
                           "'batches'",
                           origin);

                const std::string_view key = epochs ? "epochs" : "batches";
                SA_TRY_ASSIGN(every.count,
                              block.at_or(key, absent).as_int(
                                  "'" + std::string(origin) + "'s 'checkpoint_every."
                                  + std::string(key) + "'"));
                SA_FAIL_IF(every.count <= 0, StatusCode::InvalidDescription,
                           "'{}'s 'checkpoint_every.{}' must be positive, but it is {}", origin,
                           key, every.count);
                every.unit = epochs ? CheckpointUnit::Epochs : CheckpointUnit::Batches;
                return every;
            }

            /**
             * @brief Reads the "work_sharing" key of @p root; an absent key means Off.
             * @return The sharing; InvalidDescription for a value that is no string or spells
             *         none of "off", "time" and "energy".
             */
            Result<WorkSharing> read_work_sharing(const Value& root,
                                                  std::string_view origin) noexcept
            {
                if (!root.has("work_sharing"))
                    return WorkSharing::Off;

                const std::string context = "'" + std::string(origin) + "'s 'work_sharing'";
                SA_TRY_ASSIGN(const Value& stated, root.at("work_sharing", origin));
                SA_TRY_ASSIGN(const std::string& spelled, stated.as_string(context));
                const WorkSharing* const found = std::find_if(
                    std::begin(K_WORK_SHARINGS), std::end(K_WORK_SHARINGS),
                    [&spelled](WorkSharing sharing)
                {
                    return spelled == work_sharing_name(sharing);
                });
                SA_FAIL_IF(found == std::end(K_WORK_SHARINGS), StatusCode::InvalidDescription,
                           "{} is '{}'; it names \"off\", \"time\" or \"energy\"", context,
                           spelled);
                return *found;
            }
        } // namespace

        const char* work_sharing_name(WorkSharing sharing) noexcept
        {
            switch (sharing)
            {
                case WorkSharing::Off: return "off";
                case WorkSharing::Time: return "time";
                case WorkSharing::Energy: return "energy";
            }
            return "unknown";
        }

        Result<TrainSpec> parse_train(const Value& root, std::string_view origin,
                                      const std::filesystem::path& base) noexcept
        {
            // An older version refuses the keys it predates as unknown keys.
            SA_TRY_ASSIGN(const std::int64_t version, read_train_version(root, origin));
            SA_FAIL_IF(root.kind() == Kind::Object && root.has("device_split"),
                       StatusCode::Unsupported,
                       "'{}' states 'device_split', which no version reads any more; a version "
                       "{} file states \"work_sharing\": \"time\", and the runtime shares each "
                       "operation among the devices",
                       origin, K_TRAIN_WORK_SHARING_VERSION);
            if (version < K_TRAIN_CLUSTER_VERSION)
            {
                SA_TRY(root.reject_unknown_keys(origin, as_span(K_TRAIN_KEYS_BEFORE_CLUSTER)));
            }
            else if (version < K_TRAIN_DETERMINISTIC_VERSION)
            {
                SA_TRY(root.reject_unknown_keys(origin,
                                                as_span(K_TRAIN_KEYS_BEFORE_DETERMINISTIC)));
            }
            else if (version < K_TRAIN_CHECKPOINT_EVERY_VERSION)
            {
                SA_TRY(root.reject_unknown_keys(origin,
                                                as_span(K_TRAIN_KEYS_BEFORE_CHECKPOINT_EVERY)));
            }
            else if (version < K_TRAIN_WORK_SHARING_VERSION)
            {
                SA_TRY(root.reject_unknown_keys(origin,
                                                as_span(K_TRAIN_KEYS_BEFORE_WORK_SHARING)));
            }
            else if (version < K_TRAIN_GRAPH_KEYS_VERSION)
            {
                SA_TRY(root.reject_unknown_keys(origin,
                                                as_span(K_TRAIN_KEYS_BEFORE_GRAPH_KEYS)));
            }
            else
            {
                SA_TRY(root.reject_unknown_keys(origin, as_span(K_TRAIN_KEYS)));
            }

            TrainSpec spec;
            spec.base = base;
            const std::string origin_text(origin);

            SA_TRY_ASSIGN(spec.model_path, read_path(root, "model", origin, base));

            SA_TRY(read_typed_block(root, "objective", origin,
                                    spec.objective_type, spec.objective_attributes));
            SA_TRY(read_typed_block(root, "optimizer", origin,
                                    spec.optimizer_type, spec.optimizer_attributes));
            SA_TRY(read_data_block(root, origin, base, spec.data));

            // The section stays opaque here; an absent key leaves the null value.
            spec.schedule = root.at_or("schedule", Value());

            const Value one = Value::integer(1);
            SA_TRY_ASSIGN(spec.epochs,
                          root.at_or("epochs", one).as_int("'" + origin_text + "'s 'epochs'"));
            SA_FAIL_IF(spec.epochs <= 0, StatusCode::InvalidDescription,
                       "'{}'s 'epochs' must be positive, but it is {}", origin, spec.epochs);

            // The range of the seed is checked by read_run_seed(), which returns a status.
            const Value zero = Value::integer(0);
            SA_TRY_ASSIGN(spec.seed,
                          root.at_or("seed", zero).as_int("'" + origin_text + "'s 'seed'"));

            // Starting weights are optional; a run without them initialises the model.
            if (root.has("weights"))
            {
                SA_TRY_ASSIGN(spec.weights, read_path(root, "weights", origin, base));
            }

            // A resumed run takes its model state and its run state from one checkpoint.
            if (root.has("resume"))
            {
                SA_TRY_ASSIGN(spec.resume, read_path(root, "resume", origin, base));
            }

            SA_TRY_ASSIGN(spec.checkpoint_every, read_checkpoint_every(root, origin));

            // Checkpoint path is optional; training can run without writing snapshots.
            if (root.has("checkpoint"))
            {
                SA_TRY_ASSIGN(spec.checkpoint, read_path(root, "checkpoint", origin, base));
            }

            // The section stays opaque here, as "schedule" does; an absent key leaves null.
            spec.cluster = root.at_or("cluster", Value());

            SA_TRY_ASSIGN(spec.work_sharing, read_work_sharing(root, origin));

            // The three stay opaque here, as "schedule" does; core/graph reads each of them.
            spec.precision = root.at_or("precision", Value());
            spec.fusion = root.at_or("fusion", Value());
            spec.rematerialise = root.at_or("rematerialise", Value());

            // The rules stay opaque here as well; layers/train reads them.
            spec.parameter_groups = root.at_or("parameter_groups", Value());
            spec.ema = root.at_or("ema", Value());

            // The file of the averaged weights needs the average that fills it.
            if (root.has("averaged_weights"))
            {
                SA_FAIL_IF(!root.has("ema"), StatusCode::InvalidDescription,
                           "'{}' states 'averaged_weights' but no 'ema' to average the weights "
                           "with",
                           origin);
                SA_TRY_ASSIGN(spec.averaged_weights,
                              read_path(root, "averaged_weights", origin, base));
            }

            SA_TRY_ASSIGN(spec.grad_accum_steps,
                          root.at_or("grad_accum_steps", one)
                              .as_int("'" + origin_text + "'s 'grad_accum_steps'"));
            SA_FAIL_IF(spec.grad_accum_steps <= 0, StatusCode::InvalidDescription,
                       "'{}'s 'grad_accum_steps' must be positive, but it is {}", origin,
                       spec.grad_accum_steps);

            SA_TRY_ASSIGN(spec.validation, read_validation(root, origin, base));

            // The four stay opaque here as well; layers/train reads each of them.
            spec.early_stopping = root.at_or("early_stopping", Value());
            spec.checkpoint_policy = root.at_or("checkpoint_policy", Value());
            spec.spike_guard = root.at_or("spike_guard", Value());
            spec.metric_sinks = root.at_or("metric_sinks", Value());

            // An interrupted run is written to the checkpoint, so the key needs the file.
            const Value unsaved = Value::boolean(false);
            SA_TRY_ASSIGN(spec.save_on_signal,
                          root.at_or("save_on_signal", unsaved)
                              .as_bool("'" + origin_text + "'s 'save_on_signal'"));
            SA_FAIL_IF(spec.save_on_signal && spec.checkpoint.empty(),
                       StatusCode::InvalidDescription,
                       "'{}' states 'save_on_signal' but no 'checkpoint' to write an "
                       "interrupted run to",
                       origin);

            // No key asks for an unordered path yet, so a true value refuses none.
            const Value ordered = Value::boolean(true);
            SA_TRY_ASSIGN(spec.deterministic,
                          root.at_or("deterministic", ordered)
                              .as_bool("'" + origin_text + "'s 'deterministic'"));

            return spec;
        }

        Result<TrainSpec> load_train(const std::filesystem::path& path) noexcept
        {
            // Relative paths resolve against the configuration file's parent directory.
            std::filesystem::path base = path.parent_path();
            if (base.empty()) base = ".";

            SA_TRY_ASSIGN(const Value root, parse_json_file(path));
            return parse_train(root, path.string(), base);
        }

        Status check_start(const TrainSpec& spec, std::string_view origin) noexcept
        {
            SA_FAIL_IF(!spec.weights.empty() && !spec.resume.empty(),
                       StatusCode::InvalidDescription,
                       "'{}' states both 'weights' and 'resume'; 'weights' starts a run from "
                       "model state alone and 'resume' goes on from model state and run state, "
                       "so a file states one of them",
                       origin);
            return Status();
        }

        Result<std::uint64_t> read_run_seed(const TrainSpec& spec, std::string_view origin) noexcept
        {
            SA_FAIL_IF(spec.seed < 0, StatusCode::InvalidDescription,
                       "'{}'s 'seed' must not be negative, but it is {}", origin, spec.seed);
            return static_cast<std::uint64_t>(spec.seed);
        }

        Result<DataSpec> parse_data(const Value& root, std::string_view origin,
                                    const std::filesystem::path& base) noexcept
        {
            SA_TRY(require_version(root, "sushiai_data", K_DATA_VERSION, origin));
            SA_TRY(root.reject_unknown_keys(origin, as_span(K_DATA_KEYS)));

            DataSpec data;
            SA_TRY(read_data_block(root, origin, base, data));
            return data;
        }

        namespace
        {
            /**
             * @brief Reads the real under @p key of @p block, or leaves @p value unset.
             * @return InvalidDescription when the key holds no number or the number is outside
             *         [lowest, highest], the lowest excluded when @p exclusive_low is set.
             */
            Status read_threshold(const Value& block, std::string_view key, std::string_view origin,
                                  double lowest, double highest, bool exclusive_low,
                                  std::optional<float>& value) noexcept
            {
                if (!block.has(key))
                    return Status();

                const Value absent;
                SA_TRY_ASSIGN(const double stated,
                              block.at_or(key, absent).as_real(
                                  "'" + std::string(origin) + "'s 'detection."
                                  + std::string(key) + "'"));
                const bool low_ok = exclusive_low ? stated > lowest : stated >= lowest;
                SA_FAIL_IF(!low_ok || stated > highest, StatusCode::InvalidDescription,
                           "'{}'s 'detection.{}' must be in {}{}, {}], but it is {}", origin, key,
                           exclusive_low ? "(" : "[", lowest, highest, stated);
                value = static_cast<float>(stated);
                return Status();
            }

            /** @brief Reads the "detection" object of @p root; an absent object leaves all unset. */
            Result<DetectionSettings> read_detection(const Value& root,
                                                     std::string_view origin) noexcept
            {
                DetectionSettings settings;
                if (!root.has("detection"))
                    return settings;

                const Value absent;
                const Value& block = root.at_or("detection", absent);
                SA_TRY(block.reject_unknown_keys(origin, as_span(K_DETECTION_KEYS)));
                SA_TRY(read_threshold(block, "score_threshold", origin, 0.0, 1.0, false,
                                      settings.score_threshold));
                SA_TRY(read_threshold(block, "suppression_threshold", origin, 0.0, 1.0, true,
                                      settings.suppression_threshold));
                SA_TRY(read_threshold(block, "confidence_floor", origin, 0.0, 1.0, false,
                                      settings.confidence_floor));
                SA_FAIL_IF(settings.confidence_floor && settings.score_threshold
                               && *settings.confidence_floor > *settings.score_threshold,
                           StatusCode::InvalidDescription,
                           "'{}'s 'detection.confidence_floor' {} is above its 'score_threshold' "
                           "{}, so no printed detection would count for the precision",
                           origin, *settings.confidence_floor, *settings.score_threshold);
                return settings;
            }
        } // namespace

        Result<DataDocument> parse_data_document(const Value& root, std::string_view origin,
                                                 const std::filesystem::path& base) noexcept
        {
            SA_TRY(require_version(root, "sushiai_data", K_DATA_VERSION, origin));
            SA_TRY(root.reject_unknown_keys(origin, as_span(K_DATA_DOCUMENT_KEYS)));

            DataDocument document;
            SA_TRY(read_data_block(root, origin, base, document.data));
            SA_TRY_ASSIGN(document.detection, read_detection(root, origin));
            return document;
        }

        Result<DataDocument> load_data_document(const std::filesystem::path& path) noexcept
        {
            std::filesystem::path base = path.parent_path();
            if (base.empty()) base = ".";

            SA_TRY_ASSIGN(const Value root, parse_json_file(path));
            return parse_data_document(root, path.string(), base);
        }

        Result<DataSpec> load_data(const std::filesystem::path& path) noexcept
        {
            // A relative "root" resolves against the data file's parent directory.
            std::filesystem::path base = path.parent_path();
            if (base.empty()) base = ".";

            SA_TRY_ASSIGN(const Value root, parse_json_file(path));
            return parse_data(root, path.string(), base);
        }

    } // namespace Config
} // namespace SushiAI
