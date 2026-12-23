/**************************************************************************/
/* training_replica_model.hpp                                             */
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
 * @file training_replica_model.hpp
 * @brief Declares TrainingReplicaModel, the ReplicaModel a training file describes.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/distribution/replica_model.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>

#include "registries.hpp"
#include "replica_tensors.hpp"
#include "row_feed.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds the run index of every run of a training file, master and workers. */
        inline constexpr std::uint64_t K_RUN_INDEX = 0;

        /**
         * @brief Checks that @p rows are as many as the step was traced over and lie inside
         *        their batch.
         * @param traced_rows The rows the training graph was traced over.
         * @param batch_size The rows of one batch of the data.
         * @param batch_count The batches of one epoch of the data.
         * @return InvalidDescription for rows of another count or outside their batch.
         */
        [[nodiscard]] Status check_replica_rows(const Distribution::ReplicaRows& rows,
                                                std::int64_t traced_rows, std::int64_t batch_size,
                                                std::size_t batch_count);

        /**
         * @struct ReplicaSource
         * @brief Holds the files every replica of one run is built from, and their fingerprint.
         *
         * applications/programs/README.md lists the parts the fingerprint hashes.
         */
        struct ReplicaSource
        {
            /** @brief The rows the training file may name. */
            Registries registries;

            /** @brief The training file. */
            Config::TrainSpec spec;

            /** @brief The architecture file the training file names. */
            Config::ModelSpec model_spec;

            /** @brief The run index every replica's draws take. */
            std::uint64_t run_index = K_RUN_INDEX;

            /** @brief The FNV-1a hash of what a replica's result depends on. */
            std::uint64_t fingerprint = 0;

            /**
             * @brief Reads the architecture file @p spec names, composes the registries and
             *        makes the source.
             * @return The source, FileNotFound naming the architecture file it cannot open,
             *         InvalidDescription for a file that does not read, or what make() refuses.
             */
            [[nodiscard]] static Result<std::shared_ptr<const ReplicaSource>> load(
                const Config::TrainSpec& spec);

            /**
             * @brief Hashes @p architecture_text and the keys of @p spec, whose cluster section
             *        must read.
             * @param architecture_text The bytes of the architecture file @p spec names.
             * @return The source, or the refusal of the cluster section, of the seed or of a
             *         key's text.
             */
            [[nodiscard]] static Result<std::shared_ptr<const ReplicaSource>> make(
                Registries registries, Config::TrainSpec spec, Config::ModelSpec model_spec,
                const std::string& architecture_text);
        };

        /**
         * @class TrainingReplicaModel
         * @brief Holds a training setup over one micro-batch and feeds it a replica's rows.
         *
         * Each feed reads the rows of its micro-batch from the replica's own copy of the data,
         * and no other row of the batch.
         */
        class TrainingReplicaModel final : public Distribution::ReplicaModel
        {
            public:
                /**
                 * @brief Returns the factory that builds the model of a replica from @p source.
                 * @param source Not null; every model the factory builds shares it.
                 */
                [[nodiscard]] static Distribution::ReplicaModelFactory factory(
                    std::shared_ptr<const ReplicaSource> source);

                /**
                 * @brief Builds the setup of @p source over @p micro_batch_rows rows.
                 * @return The model, or the first refusal of the setup.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Distribution::ReplicaModel>> make(
                    std::shared_ptr<const ReplicaSource> source, ExecutionBackend& backend,
                    const Distribution::ReplicaDraws& draws, std::int64_t micro_batch_rows);

                TrainingReplicaModel(const TrainingReplicaModel&) = delete;
                TrainingReplicaModel& operator=(const TrainingReplicaModel&) = delete;
                TrainingReplicaModel(TrainingReplicaModel&&) = delete;
                TrainingReplicaModel& operator=(TrainingReplicaModel&&) = delete;
                ~TrainingReplicaModel() override = default;

                /** @brief Returns the training graph over one micro-batch. */
                [[nodiscard]] const Graph::Graph& graph() const noexcept override;

                /** @brief Returns the pool the training graph is bound into. */
                [[nodiscard]] Graph::TensorPool& pool() noexcept override;

                /** @brief Returns the parameters, in the order of the parameter pack. */
                [[nodiscard]] SushiRuntime::span<const SushiBLAS::Tensor>
                parameters() const noexcept override;

                /** @brief Returns the gradients, the loss and the statistics, in pack order. */
                [[nodiscard]] SushiRuntime::span<const SushiBLAS::Tensor>
                results() const noexcept override;

                /** @brief Returns the fingerprint of the files the model was built from. */
                [[nodiscard]] std::uint64_t fingerprint() const noexcept override;

                /**
                 * @brief Writes the rows of @p rows into the leaves of the step.
                 * @return InvalidDescription for rows of another count or outside their batch,
                 *         or the refusal of the read, of the objective's feed or of the copy.
                 */
                [[nodiscard]] Status feed(const Distribution::ReplicaRows& rows) override;

            private:
                /** @brief Holds the parts make() built. */
                TrainingReplicaModel(std::shared_ptr<const ReplicaSource> source,
                                     ExecutionBackend& backend,
                                     std::unique_ptr<TrainingSetup> setup,
                                     ReplicaTensors tensors) noexcept;

                /** @brief Makes the reads that follow return batches of @p epoch, of a run that
                 *         ends after @p run_epochs; 0 when unknown.
                 */
                void enter_epoch(std::uint64_t epoch, std::uint64_t run_epochs) noexcept;

                /// @brief The files the model was built from; shared by every replica.
                std::shared_ptr<const ReplicaSource> source_;

                /// @brief The data, the training graph, the state and the pool.
                std::unique_ptr<TrainingSetup> setup_;

                /// @brief The tensors of the two packs, in pack order.
                ReplicaTensors tensors_;

                /// @brief Reads the replica's rows into the leaves of its graph.
                RowFeed rows_;

                /// @brief Whether the dataset has entered an epoch.
                bool entered_ = false;

                /// @brief The epoch the dataset entered last.
                std::uint64_t entered_epoch_ = 0;
        };

    } // namespace Apps
} // namespace SushiAI
