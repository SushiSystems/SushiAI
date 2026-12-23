/**************************************************************************/
/* test_replica_kernel.cpp                                                */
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
 * @file test_replica_kernel.cpp
 * @brief Tests that one replica served on InProcessFabric returns a single-machine step's results.
 * @author Mustafa Garip
 */

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiBLAS/cluster/cluster_binding.hpp>
#include <SushiBLAS/cluster/pack_layout.hpp>
#include <SushiBLAS/cluster/remote_task.hpp>
#include <SushiBLAS/cluster/tensor_pack.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/api/graph/node_options.hpp>
#include <SushiRuntime/api/graph/recorder.hpp>
#include <SushiRuntime/cluster_load/offload_policy.hpp>
#include <SushiRuntime/core/placement_class.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/buffer_view.hpp>
#include <SushiRuntime/distributed/cluster.hpp>
#include <SushiRuntime/in_process_transport/in_process_transport.hpp>
#include <SushiRuntime/distributed/kernel_registry.hpp>
#include <SushiRuntime/distributed/worker_agent.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/distribution/replica_draws.hpp>
#include <SushiAI/distribution/replica_kernel.hpp>
#include <SushiAI/distribution/replica_plan.hpp>
#include <SushiAI/distribution/replica_position.hpp>
#include <SushiAI/distribution/replica_task.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/shape/shape.hpp>

#include "replica_test_support.hpp"
#include <tolerance.hpp>

namespace
{
    using namespace SushiAI;
    using namespace SushiAI::Distribution;
    using namespace SushiAI::Distribution::Support;
    namespace Distributed = SushiRuntime::Distributed;

    /** @brief Holds how long a case waits for the worker and for the run. */
    constexpr std::chrono::seconds K_WAIT{10};

    /** @brief Names the device the packs live on: the engine's default, which its tensors use. */
    constexpr std::size_t K_DEVICE = 0;

    /**
     * @brief Bounds the absolute difference of a float32 result over two micro-batches; 32 unit
     * roundoffs of float, the smallest power of two that covers 1e-6.
     */
    constexpr double K_ABSOLUTE_TOLERANCE = 32.0 * TestSupport::unit_roundoff<float>();

    /**
     * @brief Bounds the relative difference of a float32 result over two micro-batches; 256 unit
     * roundoffs of float, the smallest power of two that covers 1e-5.
     */
    constexpr double K_RELATIVE_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Returns options whose policy sends a task of any size to a worker. */
    Distributed::ClusterOptions eager_options()
    {
        Distributed::ClusterOptions options;
        options.policy = std::make_shared<Distributed::LeastLoadedOffloadPolicy>(0);
        return options;
    }

    /** @brief Returns a registry whose kernel for @p operation fails, so a local run shows. */
    SushiRuntime::sushi_ptr<Distributed::KernelRegistry> refusing_kernels(
        SushiRuntime::OperationID operation)
    {
        SushiRuntime::sushi_ptr<Distributed::KernelRegistry> kernels =
            SushiRuntime::make_sushi<Distributed::KernelRegistry>();
        kernels->register_kernel(operation,
                                 [](sycl::queue&,
                                    SushiRuntime::span<const Distributed::BufferView>,
                                    SushiRuntime::span<const Distributed::BufferView>,
                                    const SushiRuntime::NodeOptions&) -> sycl::event
        {
            throw std::runtime_error("the replica task ran on the master");
        });
        return kernels;
    }

    /**
     * @brief Serves replica 0 of a one-replica plan on a worker over InProcessFabric, and
     *        returns the bytes of each entry of the result pack the master received.
     * @param rows The replica's rows per step, r_0.
     * @param micro_batch Its micro-batch, m_0.
     * @param batch_index The batch the position pack names, of epoch 0.
     */
    std::vector<std::vector<unsigned char>> serve_one_replica(std::int64_t rows,
                                                              std::int64_t micro_batch,
                                                              std::uint64_t batch_index = 0)
    {
        std::vector<std::vector<unsigned char>> received;
        ReplicaPlan plan = ReplicaPlan::make({ReplicaShare{rows, micro_batch}}).value();
        std::unique_ptr<ReplicaKernel> kernel =
            ReplicaKernel::make(std::move(plan), linear_factory(),
                                ReplicaDraws{K_SEED, 0, K_RUN}).value();
        EXPECT_EQ(kernel->operation_name().rfind("sushiai.replica:", 0), 0u);
        EXPECT_EQ(kernel->operation_name().size(), std::string("sushiai.replica:").size() + 16);

        SushiRuntime::sushi_ptr<Distributed::KernelRegistry> worker_kernels =
            SushiRuntime::make_sushi<Distributed::KernelRegistry>();
        kernel->register_with(*worker_kernels);

        Distributed::InProcessFabric fabric;
        SushiRuntime::Runtime worker_runtime = SushiRuntime::Runtime::create().value();
        Distributed::WorkerAgent agent(worker_runtime,
                                       Distributed::InProcessTransport::make_worker(fabric),
                                       worker_kernels);

        SushiRuntime::Runtime master_runtime = SushiRuntime::Runtime::create().value();
        Distributed::Cluster cluster =
            Distributed::Cluster::attach(master_runtime,
                                         Distributed::InProcessTransport::make_master(fabric),
                                         eager_options()).value();
        EXPECT_TRUE(agent.start().is_ok());
        EXPECT_TRUE(cluster.wait_for_workers(1, K_WAIT));

        SushiBLAS::ClusterBinding binding(cluster, refusing_kernels(kernel->operation()));
        SushiBLAS::TensorPack parameters(master_runtime, kernel->parameter_layout(),
                                         K_DEVICE);
        SushiBLAS::TensorPack results(master_runtime, kernel->result_layout(), K_DEVICE);
        binding.share(parameters);
        binding.share(results);

        SushiBLAS::Engine engine(master_runtime);
        const SushiBLAS::Tensor position_words =
            allocate_tensor(engine, Shape{4}, DType::Int64).value();
        SushiBLAS::TensorPack position(
            master_runtime,
            SushiBLAS::PackLayout::of(
                SushiRuntime::span<const SushiBLAS::Tensor>(&position_words, 1)),
            K_DEVICE);
        binding.share(position);
        const std::uint64_t named[4] = {0, batch_index, batch_index, 1};
        std::memcpy(position.data(), named, K_REPLICA_POSITION_BYTES);

        std::size_t element = 0;
        for (const SushiBLAS::PackEntry& entry : parameters.layout().entries())
        {
            float* const values = reinterpret_cast<float*>(
                static_cast<unsigned char*>(parameters.data()) + entry.offset_bytes);
            for (std::size_t index = 0; index < entry.element_count; ++index)
                values[index] = parameter_value(element++);
        }

        ReplicaTask task;
        task.replica_index = 0;
        task.replica_count = 1;
        task.run_index = K_RUN;
        task.seed = K_SEED;
        const auto words = task.encode();
        SushiRuntime::NodeOptions options;
        options.name = "replica 0";
        options.operation = kernel->operation();
        options.parameters = SushiRuntime::span<const std::uint64_t>(words.data(), words.size());
        options.placement_class = SushiRuntime::PlacementClass(K_REPLICA_PLACEMENT_CLASS.data(),
                                                               K_REPLICA_PLACEMENT_CLASS.size());
        options.placement_key = 0;

        const SushiBLAS::TensorPack* const inputs[2] = {&parameters, &position};
        const SushiBLAS::TensorPack* const outputs[1] = {&results};
        SushiRuntime::Graph graph = master_runtime.graph();
        graph.extend([&](SushiRuntime::Recorder& recorder)
        {
            SushiBLAS::record_remote(
                recorder, binding, options,
                SushiRuntime::span<const SushiBLAS::TensorPack* const>(inputs, 2),
                SushiRuntime::span<const SushiBLAS::TensorPack* const>(outputs, 1));
        });
        EXPECT_TRUE(graph.run().has_value());
        EXPECT_EQ(cluster.offloaded(), 1u) << "the replica task ran on the master";
        agent.stop();

        for (const SushiBLAS::PackEntry& entry : results.layout().entries())
        {
            const unsigned char* const first =
                static_cast<const unsigned char*>(results.data()) + entry.offset_bytes;
            received.emplace_back(first, first + entry.size_bytes);
        }
        return received;
    }

    /** @brief Returns the float32 elements of a result's bytes. */
    std::vector<float> as_floats(const std::vector<unsigned char>& bytes)
    {
        std::vector<float> values(bytes.size() / sizeof(float));
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
        return values;
    }

    /** @brief Expects each entry of @p received to equal the same entry of @p expected bit for bit. */
    void expect_results_equal(const std::vector<std::vector<unsigned char>>& received,
                              const std::vector<std::vector<unsigned char>>& expected)
    {
        ASSERT_EQ(received.size(), expected.size());
        for (std::size_t index = 0; index < received.size(); ++index)
            EXPECT_EQ(received[index], expected[index]) << "result " << index;
    }

    /** @brief Expects each float32 entry of @p received within the tolerances of @p expected. */
    void expect_results_near(const std::vector<std::vector<unsigned char>>& received,
                             const std::vector<std::vector<unsigned char>>& expected)
    {
        ASSERT_EQ(received.size(), expected.size());
        for (std::size_t index = 0; index < received.size(); ++index)
        {
            const std::vector<float> got = as_floats(received[index]);
            const std::vector<float> reference = as_floats(expected[index]);
            ASSERT_EQ(got.size(), reference.size()) << "result " << index;
            for (std::size_t element = 0; element < got.size(); ++element)
            {
                const double bound = K_ABSOLUTE_TOLERANCE
                                     + K_RELATIVE_TOLERANCE * std::fabs(reference[element]);
                EXPECT_NEAR(got[element], reference[element], bound)
                    << "result " << index << ", element " << element;
            }
        }
    }

    /** @brief Holds the elements of the masked parameter of DropoutModel. */
    constexpr std::int64_t K_MASKED_ELEMENTS = 64;

    /**
     * @brief Holds a dropout over one parameter, so the one result is the mask of the replay.
     *
     * The feed writes nothing: every byte of the result follows from the replay's draw index.
     */
    class DropoutModel final : public ReplicaModel
    {
        public:
            /** @brief Traces the dropout and binds the parameter and the result. */
            static Result<std::unique_ptr<ReplicaModel>> make(SushiBLAS::Engine& engine)
            {
                std::unique_ptr<DropoutModel> model(new DropoutModel(engine));
                const Graph::GraphBuilder builder(model->graph_);
                const Graph::ValueID ones = builder.parameter(Shape{K_MASKED_ELEMENTS}, "ones");
                SA_TRY_ASSIGN(const Graph::DropoutResult dropped,
                              builder.dropout(ones, 0.5, K_SEED));

                SA_TRY(model->pool_.materialise_leaves(model->graph_));
                model->parameters_ = {model->pool_.tensor(ones)};
                SA_TRY_ASSIGN(SushiBLAS::Tensor& masked,
                              model->pool_.materialise(dropped.output,
                                                       model->graph_.value(dropped.output)));
                model->results_ = {masked};
                return Result<std::unique_ptr<ReplicaModel>>(std::move(model));
            }

            const Graph::Graph& graph() const noexcept override
            {
                return graph_;
            }

            Graph::TensorPool& pool() noexcept override
            {
                return pool_;
            }

            SushiRuntime::span<const SushiBLAS::Tensor> parameters() const noexcept override
            {
                return SushiRuntime::span<const SushiBLAS::Tensor>(parameters_.data(),
                                                                   parameters_.size());
            }

            SushiRuntime::span<const SushiBLAS::Tensor> results() const noexcept override
            {
                return SushiRuntime::span<const SushiBLAS::Tensor>(results_.data(),
                                                                   results_.size());
            }

            std::uint64_t fingerprint() const noexcept override
            {
                return K_MODEL_FINGERPRINT;
            }

            Status feed(const ReplicaRows&) override
            {
                return Status();
            }

        private:
            /** @brief Builds the pool on @p engine; make() traces the graph. */
            explicit DropoutModel(SushiBLAS::Engine& engine) : pool_(engine)
            {

            }

            /// @brief The dropout over the parameter.
            Graph::Graph graph_;

            /// @brief The values of graph_.
            Graph::TensorPool pool_;

            /// @brief The parameter of ones.
            std::vector<SushiBLAS::Tensor> parameters_;

            /// @brief The masked parameter.
            std::vector<SushiBLAS::Tensor> results_;
    };

    /** @brief Returns a kernel of one replica of four rows in two micro-batches of DropoutModel. */
    std::unique_ptr<ReplicaKernel> make_dropout_kernel()
    {
        ReplicaPlan plan = ReplicaPlan::make({ReplicaShare{4, 2}}).value();
        ReplicaModelFactory factory = [](ExecutionBackend& backend, const ReplicaDraws&,
                                         std::int64_t)
        {
            return DropoutModel::make(backend.engine());
        };
        return ReplicaKernel::make(std::move(plan), std::move(factory),
                                   ReplicaDraws{K_SEED, 0, K_RUN}).value();
    }

    /** @brief Serves @p kernel the step @p step of epoch 0 directly and returns its results. */
    std::vector<unsigned char> serve_step(ReplicaKernel& kernel, std::uint64_t step)
    {
        std::vector<float> parameters(kernel.parameter_layout().size_bytes() / sizeof(float),
                                      1.0f);
        std::vector<unsigned char> results(kernel.result_layout().size_bytes());
        const ReplicaPosition position = ReplicaPosition::at_step(step, 1);
        const std::uint64_t words[4] = {position.epoch, position.batch_index, position.step,
                                        position.run_epochs};
        const Distributed::BufferView inputs[2] = {
            {parameters.data(), parameters.size() * sizeof(float)},
            {const_cast<std::uint64_t*>(words), sizeof(words)}};
        const Distributed::BufferView outputs[1] = {{results.data(), results.size()}};

        ReplicaTask task;
        task.replica_count = 1;
        task.run_index = K_RUN;
        task.seed = K_SEED;
        const auto encoded = task.encode();
        SushiRuntime::NodeOptions options;
        options.parameters =
            SushiRuntime::span<const std::uint64_t>(encoded.data(), encoded.size());

        SA_EXPECT_OK(kernel.serve(SushiRuntime::span<const Distributed::BufferView>(inputs, 2),
                                  SushiRuntime::span<const Distributed::BufferView>(outputs, 1),
                                  options));
        return results;
    }

    /** @brief Serves @p kernel steps 0 to @p last of epoch 0 and returns the results of each. */
    std::vector<std::vector<unsigned char>> serve_steps_up_to(ReplicaKernel& kernel,
                                                              std::uint64_t last)
    {
        std::vector<std::vector<unsigned char>> drawn;
        for (std::uint64_t step = 0; step <= last; ++step)
            drawn.push_back(serve_step(kernel, step));
        return drawn;
    }
} // namespace

namespace
{
    /** @brief Gives each case the one backend of the program. */
    class Medium_ReplicaKernel : public SushiAI::Test::EngineTest {};
} // namespace

/**
 * @brief Tests that one replica of one micro-batch, served by a worker, returns the gradients
 *        and the loss of the single-machine step over the same rows, bit for bit.
 */
TEST_F(Medium_ReplicaKernel, OneMicroBatchReturnsTheSingleMachineResultsBitForBit)
{
    constexpr std::int64_t K_ROWS = 4;
    const SingleMachineStep reference(backend(), K_ROWS);
    const std::vector<std::vector<unsigned char>> received = serve_one_replica(K_ROWS, K_ROWS);

    expect_results_equal(received, reference.results);
}

/**
 * @brief Tests that the kernel is registered as one that runs on the calling thread, where it
 *        copies out of and into its views.
 */
TEST_F(Medium_ReplicaKernel, RegressionTheKernelIsRegisteredAsAHostKernel)
{
    const std::unique_ptr<ReplicaKernel> kernel = make_dropout_kernel();
    const SushiRuntime::sushi_ptr<Distributed::KernelRegistry> registry =
        SushiRuntime::make_sushi<Distributed::KernelRegistry>();
    kernel->register_with(*registry);

    EXPECT_NE(registry->find_host(kernel->operation()), nullptr);
}

/**
 * @brief Tests that two micro-batches of two rows return the mean the single-machine step
 *        over four rows computes, within float32 tolerance, since the sum over rows is split.
 */
TEST_F(Medium_ReplicaKernel, TwoMicroBatchesReturnTheSingleMachineMeanWithinTolerance)
{
    const SingleMachineStep reference(backend(), 4);
    const std::vector<std::vector<unsigned char>> received = serve_one_replica(4, 2);

    expect_results_near(received, reference.results);
}

/** @brief Tests that the batch the position pack names picks the rows the replica runs. */
TEST_F(Medium_ReplicaKernel, ThePositionPackPicksTheBatch)
{
    constexpr std::int64_t K_ROWS = 4;
    const SingleMachineStep reference(backend(), K_ROWS, static_cast<std::uint64_t>(K_ROWS));
    const std::vector<std::vector<unsigned char>> received = serve_one_replica(K_ROWS, K_ROWS, 1);

    expect_results_equal(received, reference.results);
}

/** @brief Tests that a node with its two inputs and one output passes the buffer check. */
TEST(Small_ReplicaNodeBuffers, ATwoInputOneOutputNodeIsAccepted)
{
    SA_EXPECT_OK(check_node_buffers(2, 1));
}

/** @brief Tests that a node without its position pack is refused, naming both counts. */
TEST(Small_ReplicaNodeBuffers, ANodeWithoutItsPositionPackIsRefused)
{
    SA_EXPECT_FAILURE(check_node_buffers(1, 1), StatusCode::InvalidDescription,
                      "1 inputs and 1 outputs");
}

/** @brief Tests that a node that writes no result pack is refused, naming both counts. */
TEST(Small_ReplicaNodeBuffers, ANodeWithNoResultPackIsRefused)
{
    SA_EXPECT_FAILURE(check_node_buffers(2, 0), StatusCode::InvalidDescription,
                      "2 inputs and 0 outputs");
}

/** @brief Tests that a node that writes two result packs is refused, naming both counts. */
TEST(Small_ReplicaNodeBuffers, ANodeWithTwoResultPacksIsRefused)
{
    SA_EXPECT_FAILURE(check_node_buffers(2, 2), StatusCode::InvalidDescription,
                      "2 inputs and 2 outputs");
}

/**
 * @brief Tests that a replica started fresh at step k draws the masks an uninterrupted replica
 *        drew at step k, as after a resume or a worker restart.
 */
TEST_F(Medium_ReplicaKernel, AReplicaStartedAtAStepDrawsWhatAnUninterruptedRunDrewThere)
{
    constexpr std::uint64_t K_STEP = 3;
    const std::unique_ptr<ReplicaKernel> uninterrupted = make_dropout_kernel();
    const std::vector<std::vector<unsigned char>> drawn =
        serve_steps_up_to(*uninterrupted, K_STEP);

    const std::unique_ptr<ReplicaKernel> restarted = make_dropout_kernel();
    EXPECT_EQ(serve_step(*restarted, K_STEP), drawn[K_STEP]);
    EXPECT_NE(drawn[K_STEP], drawn[0]) << "two steps drew the same masks";
}
