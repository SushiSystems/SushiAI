/**************************************************************************/
/* sushiai_worker.cpp                                                     */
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
 * @file sushiai_worker.cpp
 * @brief Implements `sushiai_worker`, which serves one replica of a training file's cluster.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/kernel_registry.hpp>
#include <SushiRuntime/distributed/worker_main.hpp>
#include <SushiRuntime/distributed/worker_options_parser.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/distribution/cluster_section.hpp>
#include <SushiAI/distribution/replica_kernel.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

#include "served_kernel.hpp"
#include "training_cluster_section.hpp"
#include "training_replica_model.hpp"
#include "worker_arguments.hpp"
#include "worker_join_options.hpp"

namespace
{
    namespace Distributed = SushiRuntime::Distributed;

    /** @brief Holds the text `--help` prints before the flags of SushiRuntime's worker. */
    constexpr std::string_view K_USAGE =
        "sushiai_worker - serve one replica of a training file's cluster section.\n"
        "\n"
        "Usage: sushiai_worker <train.json> --master host:port --name <worker> [flags]\n"
        "\n"
        "  train.json is the master's training file; the worker builds the model it names\n"
        "  and serves the replica whose 'worker' is --name. It proves the cluster's secret\n"
        "  with the section's 'secret_file' unless --secret-file names another.\n"
        "  SushiRuntime reads the flags below.\n"
        "\n";

    /** @brief Holds the value the worker returns when its own arguments or files are wrong. */
    constexpr int K_BAD_ARGUMENTS = static_cast<int>(Distributed::WorkerExitCode::BadArguments);

    /** @brief Holds what a worker takes from the training file before it joins. */
    struct ServedReplica
    {
        /// @brief The file's cluster section.
        SushiAI::Distribution::ClusterSection section;

        /// @brief The kernel of the replica the worker's name picks.
        std::unique_ptr<SushiAI::Distribution::ReplicaKernel> kernel;
    };

    /**
     * @brief Reads the section of @p spec_path and builds the kernel of the worker @p name.
     * @return Both, or InvalidDescription for a file that does not read, or the refusal of the
     *         section or of the replica's step.
     */
    [[nodiscard]] SushiAI::Result<ServedReplica> build_replica(const std::string& spec_path,
                                                               const std::string& name)
    {
        SA_TRY_ASSIGN(const SushiAI::Config::TrainSpec spec,
                      SushiAI::Config::load_train(spec_path));

        SA_FAIL_IF(spec.cluster.is_null(), SushiAI::StatusCode::InvalidDescription,
                   "'{}' has no 'cluster' section, so it names no replica to serve",
                   spec_path);
        SA_TRY_ASSIGN(SushiAI::Distribution::ClusterSection section,
                      SushiAI::Apps::read_training_cluster(spec));

        SA_TRY_ASSIGN(const std::shared_ptr<const SushiAI::Apps::ReplicaSource> source,
                      SushiAI::Apps::ReplicaSource::load(spec));
        SA_TRY_ASSIGN(std::unique_ptr<SushiAI::Distribution::ReplicaKernel> kernel,
                      SushiAI::Apps::make_served_kernel(source, section, name));
        return ServedReplica{std::move(section), std::move(kernel)};
    }

    /**
     * @brief Serves the replica the command line names until a signal or a fatal end.
     * @return A Distributed::WorkerExitCode value.
     */
    [[nodiscard]] int serve(int argc, char** argv)
    {
        const SushiAI::Apps::WorkerArguments arguments = SushiAI::Apps::read_worker_arguments(
            SushiRuntime::span<const char* const>(argc > 1 ? argv + 1 : nullptr,
                                                  argc > 1 ? static_cast<std::size_t>(argc - 1)
                                                           : 0));
        if (arguments.call == SushiAI::Apps::WorkerCall::Refused)
        {
            std::cerr << "sushiai_worker: the training file comes first\n"
                      << SushiAI::Apps::K_WORKER_USAGE_LINE << "\n";
            return K_BAD_ARGUMENTS;
        }

        const Distributed::WorkerOptionsResult parsed = Distributed::parse_worker_options(
            SushiRuntime::span<const char* const>(arguments.forwarded.data(),
                                                  arguments.forwarded.size()));

        if (arguments.call == SushiAI::Apps::WorkerCall::Help
            || parsed.status == Distributed::WorkerOptionsStatus::Help)
        {
            std::cout << K_USAGE << parsed.message;
            return EXIT_SUCCESS;
        }

        if (parsed.status == Distributed::WorkerOptionsStatus::Version)
        {
            std::cout << parsed.message;
            return EXIT_SUCCESS;
        }

        if (parsed.status == Distributed::WorkerOptionsStatus::Invalid)
        {
            std::cerr << "sushiai_worker: " << parsed.message << "\n";
            return K_BAD_ARGUMENTS;
        }

        // The name picks the replica, so the worker cannot fall back to the host's name.
        if (parsed.options.name.empty())
        {
            std::cerr << "sushiai_worker needs --name or SR_WORKER_NAME: the name of the "
                         "replica's 'worker' in the cluster section\n";
            return K_BAD_ARGUMENTS;
        }

        SushiAI::Result<ServedReplica> built =
            build_replica(arguments.spec_path, parsed.options.name);
        if (!built.has_value())
        {
            std::cerr << "sushiai_worker failed: " << built.status().message() << "\n";
            return K_BAD_ARGUMENTS;
        }

        const ServedReplica served = std::move(built.value());
        SushiRuntime::sushi_ptr<Distributed::KernelRegistry> kernels =
            SushiRuntime::make_sushi<Distributed::KernelRegistry>();
        served.kernel->register_with(*kernels);
        return Distributed::run_worker(
            SushiAI::Apps::worker_join_options(parsed.options, served.section), kernels);
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        return serve(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << "sushiai_worker failed: " << error.what() << "\n";
        return static_cast<int>(Distributed::WorkerExitCode::InternalError);
    }
}
