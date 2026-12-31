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
#include <string_view>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>

namespace SushiAI
{
    namespace Config
    {
        namespace
        {
            /** @brief Names a top-level key of a train document and the version that brought it. */
            struct TrainKey
            {
                std::string_view name;      /**< The key as a file spells it. */
                std::int64_t first_version; /**< The oldest version whose files may state it. */
            };

            /** @brief Every key a train document may carry at the top level. */
            constexpr TrainKey K_TRAIN_KEYS[] = {
                {"sushiai_train", 1},
                {"model", 1},
                {"objective", 1},
                {"data", 1},
                {"optimizer", 1},
                {"schedule", 1},
                {"epochs", 1},
                {"seed", 1},
                {"weights", 1},
                {"resume", 1},
                {"checkpoint", 1},
                {"cluster", K_TRAIN_CLUSTER_VERSION},
                {"deterministic", K_TRAIN_DETERMINISTIC_VERSION},
                {"checkpoint_every", K_TRAIN_CHECKPOINT_EVERY_VERSION},
                {"work_sharing", K_TRAIN_WORK_SHARING_VERSION},
                {"precision", K_TRAIN_GRAPH_KEYS_VERSION},
                {"fusion", K_TRAIN_GRAPH_KEYS_VERSION},
                {"rematerialise", K_TRAIN_GRAPH_KEYS_VERSION},
                {"parameter_groups", K_TRAIN_GRAPH_KEYS_VERSION},
                {"grad_accum_steps", K_TRAIN_GRAPH_KEYS_VERSION},
                {"ema", K_TRAIN_GRAPH_KEYS_VERSION},
                {"averaged_weights", K_TRAIN_GRAPH_KEYS_VERSION},
                {"validation", K_TRAIN_GRAPH_KEYS_VERSION},
                {"early_stopping", K_TRAIN_GRAPH_KEYS_VERSION},
                {"checkpoint_policy", K_TRAIN_GRAPH_KEYS_VERSION},
                {"spike_guard", K_TRAIN_GRAPH_KEYS_VERSION},
                {"metric_sinks", K_TRAIN_GRAPH_KEYS_VERSION},
                {"save_on_signal", K_TRAIN_GRAPH_KEYS_VERSION},
                {"freeze", K_TRAIN_GRAPH_KEYS_VERSION},
                {"freeze_batchnorm", K_TRAIN_GRAPH_KEYS_VERSION},
                {"warmup", K_TRAIN_GRAPH_KEYS_VERSION},
                {"nominal_batch_size", K_TRAIN_GRAPH_KEYS_VERSION},
                {"initialization", K_TRAIN_GRAPH_KEYS_VERSION},
                {"multi_scale", K_TRAIN_GRAPH_KEYS_VERSION},
                {"adapters", K_TRAIN_GRAPH_KEYS_VERSION},
                {"adapter_checkpoint", K_TRAIN_GRAPH_KEYS_VERSION},
                {"teacher", K_TRAIN_GRAPH_KEYS_VERSION},
                {"quantization", K_TRAIN_GRAPH_KEYS_VERSION},
                {"sam", K_TRAIN_GRAPH_KEYS_VERSION},
                {"fresh_weights", K_TRAIN_GRAPH_KEYS_VERSION},
                {"replay", K_TRAIN_REPLAY_VERSION},
                {"product_precision", K_TRAIN_PRODUCT_PRECISION_VERSION},
            };

            /** @brief Every key the "validation" object may carry. */
            constexpr std::string_view K_VALIDATION_KEYS[] = {"data", "every_epochs", "use_ema"};

            /** @brief Every work sharing a training file may spell, in enumerator order. */
            constexpr WorkSharing K_WORK_SHARINGS[] = {WorkSharing::Off, WorkSharing::Time,
                                                      WorkSharing::Energy};

            /** @brief Every product precision a file may spell, in enumerator order. */
            constexpr ProductPrecision K_PRODUCT_PRECISIONS[] = {ProductPrecision::Float32,
                                                                 ProductPrecision::TensorFloat32};

            /** @brief Every key the "checkpoint_every" object may carry. */
            constexpr std::string_view K_CHECKPOINT_EVERY_KEYS[] = {"epochs", "batches"};

            /** @brief Every key a standalone data document may carry. */
            constexpr std::string_view K_DATA_KEYS[] = {"sushiai_data", "data"};

            /** @brief Every key a standalone data document read with its thresholds may carry. */
            constexpr std::string_view K_DATA_DOCUMENT_KEYS[] = {"sushiai_data", "data",
                                                                 "detection"};

            /** @brief Every key the "detection" object may carry. */
            constexpr std::string_view K_DETECTION_KEYS[] = {
                "score_threshold", "suppression_threshold", "confidence_floor",
            };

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

            /** @brief Names the key of the data blocks a mixture lists. */
            constexpr std::string_view K_DATA_SOURCES_KEY = "sources";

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
                    // A mixture's sources are data blocks of their own.
                    if (keys[index] == K_DATA_SOURCES_KEY && values[index].kind() == Kind::Array)
                    {
                        std::vector<Value> sources;
                        for (const Value& source :
                             values[index].as_array(keys[index]).value())
                            sources.push_back(with_resolved_folders(source, base));
                        values[index] = Value::array(std::move(sources));
                        continue;
                    }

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
                SA_TRY(block.reject_unknown_keys(where, K_VALIDATION_KEYS));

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

            /** @brief The keys of a "teacher" object. */
            constexpr std::string_view K_TEACHER_KEYS[] = {"model", "weights", "averaged",
                                                           "outputs"};

            /**
             * @brief Reads the "teacher" object of @p root, when it has one.
             * @return Nothing for an absent key; without "outputs", the teacher's only output
             *         fills "teacher_logits", named by an empty output.
             */
            Result<std::optional<TeacherSpec>> read_teacher(const Value& root,
                                                            std::string_view origin,
                                                            const std::filesystem::path& base)
            {
                if (!root.has("teacher"))
                    return std::optional<TeacherSpec>();

                const std::string where = "'" + std::string(origin) + "'s 'teacher'";
                const Value absent;
                const Value& block = root.at_or("teacher", absent);
                SA_FAIL_IF(block.kind() != Kind::Object, StatusCode::InvalidDescription,
                           "{} must be an object, but it is {}", where, kind_name(block.kind()));
                SA_TRY(block.reject_unknown_keys(where, K_TEACHER_KEYS));

                TeacherSpec teacher;
                const Value frozen = Value::boolean(false);
                SA_TRY_ASSIGN(teacher.averaged,
                              block.at_or("averaged", frozen).as_bool(where + " 'averaged'"));
                if (teacher.averaged)
                {
                    SA_FAIL_IF(block.has("model") || block.has("weights"),
                               StatusCode::InvalidDescription,
                               "{} states 'averaged', the model itself; it takes no 'model' or "
                               "'weights'",
                               where);
                    SA_FAIL_IF(!root.has("ema"), StatusCode::InvalidDescription,
                               "{} states 'averaged' but the file has no 'ema'", where);
                }
                else
                {
                    SA_TRY_ASSIGN(teacher.model, read_path(block, "model", where, base));
                    SA_TRY_ASSIGN(teacher.weights, read_path(block, "weights", where, base));
                }
                if (!block.has("outputs"))
                {
                    teacher.roles.emplace_back("teacher_logits", std::string());
                    return std::optional<TeacherSpec>(std::move(teacher));
                }

                const Value& outputs = block.at_or("outputs", absent);
                SA_FAIL_IF(outputs.kind() != Kind::Object || outputs.keys().empty(),
                           StatusCode::InvalidDescription,
                           "{} 'outputs' maps batch roles to output names", where);
                for (const std::string& role : outputs.keys())
                {
                    SA_TRY_ASSIGN(const Value& stated, outputs.at(role, where));
                    SA_TRY_ASSIGN(const std::string& output,
                                  stated.as_string(where + " 'outputs' '" + role + "'"));
                    teacher.roles.emplace_back(role, output);
                }

                return std::optional<TeacherSpec>(std::move(teacher));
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
                SA_TRY(block.reject_unknown_keys(origin, K_CHECKPOINT_EVERY_KEYS));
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

            /**
             * @brief Reads the "product_precision" of @p root; an absent key keeps every bit.
             * @return InvalidDescription for a value that is no string or names no precision.
             */
            Result<ProductPrecision> read_product_precision(const Value& root,
                                                            std::string_view origin) noexcept
            {
                if (!root.has("product_precision"))
                    return ProductPrecision::Float32;

                const std::string context = "'" + std::string(origin) + "'s 'product_precision'";
                SA_TRY_ASSIGN(const Value& stated, root.at("product_precision", origin));
                SA_TRY_ASSIGN(const std::string& spelled, stated.as_string(context));
                return parse_product_precision(spelled, context);
            }

            /** @brief Returns the keys a train file of @p version may state, in the table's order. */
            [[nodiscard]] std::vector<std::string_view> keys_of(std::int64_t version)
            {
                std::vector<std::string_view> keys;
                keys.reserve(std::size(K_TRAIN_KEYS));
                for (const TrainKey& key : K_TRAIN_KEYS)
                {
                    if (key.first_version <= version)
                        keys.push_back(key.name);
                }
                return keys;
            }

            /** @brief Names @p key of the file @p origin in a message. */
            [[nodiscard]] std::string quoted_key(std::string_view origin, std::string_view key)
            {
                return "'" + std::string(origin) + "'s '" + std::string(key) + "'";
            }

            /** @brief Reads the integer @p key, @p fallback when it is absent. */
            [[nodiscard]] Status read_whole(const Value& root, std::string_view key,
                                            std::int64_t fallback, std::string_view origin,
                                            std::int64_t& out) noexcept
            {
                const Value absent = Value::integer(fallback);
                SA_TRY_ASSIGN(out, root.at_or(key, absent).as_int(quoted_key(origin, key)));
                return Status();
            }

            /** @brief Reads the integer @p key, which must be positive, 1 when it is absent. */
            [[nodiscard]] Status read_count(const Value& root, std::string_view key,
                                            std::string_view origin, std::int64_t& out) noexcept
            {
                SA_TRY(read_whole(root, key, 1, origin, out));
                SA_FAIL_IF(out <= 0, StatusCode::InvalidDescription,
                           "'{}'s '{}' must be positive, but it is {}", origin, key, out);
                return Status();
            }

            /** @brief Reads the boolean @p key, @p fallback when it is absent. */
            [[nodiscard]] Status read_switch(const Value& root, std::string_view key,
                                             bool fallback, std::string_view origin,
                                             bool& out) noexcept
            {
                const Value absent = Value::boolean(fallback);
                SA_TRY_ASSIGN(out, root.at_or(key, absent).as_bool(quoted_key(origin, key)));
                return Status();
            }

            /** @brief Reads the path @p key into @p out when the file states it. */
            [[nodiscard]] Status read_stated_path(const Value& root, std::string_view key,
                                                  std::string_view origin,
                                                  const std::filesystem::path& base,
                                                  std::filesystem::path& out) noexcept
            {
                if (!root.has(key))
                    return Status();

                SA_TRY_ASSIGN(out, read_path(root, key, origin, base));
                return Status();
            }

            /** @brief Reads the model, the objective, the optimizer, the data and the run size. */
            [[nodiscard]] Status read_run_basics(const Value& root, std::string_view origin,
                                                 const std::filesystem::path& base,
                                                 TrainSpec& spec) noexcept
            {
                SA_TRY_ASSIGN(spec.model_path, read_path(root, "model", origin, base));
                SA_TRY(read_typed_block(root, "objective", origin, spec.objective_type,
                                        spec.objective_attributes));
                SA_TRY(read_typed_block(root, "optimizer", origin, spec.optimizer_type,
                                        spec.optimizer_attributes));
                SA_TRY(read_data_block(root, origin, base, spec.data));
                SA_TRY(read_count(root, "epochs", origin, spec.epochs));

                // The range of the seed is checked by read_run_seed(), which returns a status.
                return read_whole(root, "seed", 0, origin, spec.seed);
            }

            /** @brief Keeps the sections other modules read, each null when it is absent. */
            void read_opaque_sections(const Value& root, TrainSpec& spec)
            {
                spec.schedule = root.at_or("schedule", Value());
                spec.cluster = root.at_or("cluster", Value());

                // core/graph reads these three.
                spec.precision = root.at_or("precision", Value());
                spec.fusion = root.at_or("fusion", Value());
                spec.rematerialise = root.at_or("rematerialise", Value());

                // layers/train reads the rest.
                spec.parameter_groups = root.at_or("parameter_groups", Value());
                spec.initialization = root.at_or("initialization", Value());
                spec.multi_scale = root.at_or("multi_scale", Value());
                spec.freeze = root.at_or("freeze", Value());
                spec.ema = root.at_or("ema", Value());
                spec.adapters = root.at_or("adapters", Value());
                spec.quantization = root.at_or("quantization", Value());
                spec.sam = root.at_or("sam", Value());
                spec.warmup = root.at_or("warmup", Value());
                spec.early_stopping = root.at_or("early_stopping", Value());
                spec.checkpoint_policy = root.at_or("checkpoint_policy", Value());
                spec.spike_guard = root.at_or("spike_guard", Value());
                spec.metric_sinks = root.at_or("metric_sinks", Value());
            }

            /**
             * @brief Reads "fresh_weights", non-empty name patterns that need "weights".
             * @return InvalidDescription for the key without "weights", a value that is no
             *         array of strings, or an empty pattern.
             */
            [[nodiscard]] Status read_fresh_weights(const Value& root, std::string_view origin,
                                                    std::vector<std::string>& out) noexcept
            {
                if (!root.has("fresh_weights"))
                    return Status();

                SA_FAIL_IF(!root.has("weights"), StatusCode::InvalidDescription,
                           "'{}' states 'fresh_weights' but no 'weights' to load the rest from",
                           origin);
                const std::string where = quoted_key(origin, "fresh_weights");
                SA_TRY_ASSIGN(const Value& stated, root.at("fresh_weights", where));
                SA_TRY_ASSIGN(const std::vector<Value>& entries, stated.as_array(where));
                for (const Value& entry : entries)
                {
                    SA_TRY_ASSIGN(const std::string pattern, entry.as_string(where));
                    SA_FAIL_IF(pattern.empty(), StatusCode::InvalidDescription,
                               "{} holds an empty pattern", where);
                    out.push_back(pattern);
                }

                return Status();
            }

            /** @brief Reads the files a run starts from and writes, and when it writes them. */
            [[nodiscard]] Status read_run_files(const Value& root, std::string_view origin,
                                                const std::filesystem::path& base,
                                                TrainSpec& spec) noexcept
            {
                SA_TRY(read_stated_path(root, "weights", origin, base, spec.weights));
                SA_TRY(read_fresh_weights(root, origin, spec.fresh_weights));
                SA_TRY(read_stated_path(root, "resume", origin, base, spec.resume));
                SA_TRY_ASSIGN(spec.checkpoint_every, read_checkpoint_every(root, origin));
                SA_TRY(read_stated_path(root, "checkpoint", origin, base, spec.checkpoint));

                SA_FAIL_IF(root.has("adapter_checkpoint") && !root.has("adapters"),
                           StatusCode::InvalidDescription,
                           "'{}' states 'adapter_checkpoint' but no 'adapters' to write", origin);
                SA_TRY(read_stated_path(root, "adapter_checkpoint", origin, base,
                                        spec.adapter_checkpoint));
                SA_TRY(read_stated_path(root, "averaged_weights", origin, base,
                                        spec.averaged_weights));

                SA_TRY(read_switch(root, "save_on_signal", false, origin, spec.save_on_signal));
                SA_FAIL_IF(spec.save_on_signal && spec.checkpoint.empty(),
                           StatusCode::InvalidDescription,
                           "'{}' states 'save_on_signal' but no 'checkpoint' to write an "
                           "interrupted run to",
                           origin);
                return Status();
            }

            /** @brief Reads how the steps of a run are counted and computed. */
            [[nodiscard]] Status read_step_settings(const Value& root, std::string_view origin,
                                                    TrainSpec& spec) noexcept
            {
                SA_TRY(read_switch(root, "freeze_batchnorm", false, origin,
                                   spec.freeze_batchnorm));
                SA_FAIL_IF(spec.freeze_batchnorm && spec.freeze.is_null(),
                           StatusCode::InvalidDescription,
                           "'{}' states 'freeze_batchnorm' but no 'freeze' rule to freeze a layer "
                           "with",
                           origin);
                SA_TRY(read_count(root, "grad_accum_steps", origin, spec.grad_accum_steps));
                if (root.has("nominal_batch_size"))
                {
                    SA_TRY(read_count(root, "nominal_batch_size", origin, spec.nominal_batch_size));
                }
                SA_TRY_ASSIGN(spec.work_sharing, read_work_sharing(root, origin));
                SA_TRY(read_switch(root, "replay", true, origin, spec.replay));
                SA_TRY_ASSIGN(spec.product_precision, read_product_precision(root, origin));

                // No key asks for an unordered path yet, so a true value refuses none.
                return read_switch(root, "deterministic", true, origin, spec.deterministic);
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

        const char* product_precision_name(ProductPrecision precision) noexcept
        {
            switch (precision)
            {
                case ProductPrecision::Float32: return "float32";
                case ProductPrecision::TensorFloat32: return "tensor_float32";
            }
            return "unknown";
        }

        Result<ProductPrecision> parse_product_precision(std::string_view text,
                                                         std::string_view context) noexcept
        {
            const ProductPrecision* const found = std::find_if(
                std::begin(K_PRODUCT_PRECISIONS), std::end(K_PRODUCT_PRECISIONS),
                [text](ProductPrecision precision)
            {
                return text == product_precision_name(precision);
            });
            SA_FAIL_IF(found == std::end(K_PRODUCT_PRECISIONS), StatusCode::InvalidDescription,
                       "{} is '{}'; it names \"float32\" or \"tensor_float32\"", context, text);
            return *found;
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
            SA_TRY(root.reject_unknown_keys(origin, keys_of(version)));

            TrainSpec spec;
            spec.base = base;
            SA_TRY(read_run_basics(root, origin, base, spec));
            read_opaque_sections(root, spec);
            SA_TRY(read_run_files(root, origin, base, spec));
            SA_TRY(read_step_settings(root, origin, spec));
            SA_TRY_ASSIGN(spec.validation, read_validation(root, origin, base));
            SA_TRY_ASSIGN(spec.teacher, read_teacher(root, origin, base));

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
            SA_TRY(root.reject_unknown_keys(origin, K_DATA_KEYS));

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
                SA_TRY(block.reject_unknown_keys(origin, K_DETECTION_KEYS));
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
            SA_TRY(root.reject_unknown_keys(origin, K_DATA_DOCUMENT_KEYS));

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
