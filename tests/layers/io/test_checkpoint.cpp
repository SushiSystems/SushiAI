/**************************************************************************/
/* test_checkpoint.cpp                                                    */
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
 * @file test_checkpoint.cpp
 * @brief Tests checkpoints: the parameters and buffers a save holds and a load restores.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layer_stack.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/layer_rows/layer_registry.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/buffer.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include "checkpoint_bytes.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    using Test::make_layer_registry;

    class Medium_Checkpoint : public SaTest::EngineTest {};

    constexpr std::string_view K_MODEL_JSON = R"({
        "sushiai_model": 1,
        "input": {"features": 6},
        "layers": [{"type": "linear", "units": 8},
                   {"type": "gelu"},
                   {"type": "linear", "units": 4}]
    })";

    /** @brief The same architecture, spelled at compile time. */
    using MLP = NN::Sequential<NN::Linear, NN::GELU, NN::Linear>;

    MLP make_sequential()
    {
        return MLP(NN::Linear{6, 8}, NN::GELU{}, NN::Linear{8, 4});
    }

    NN::LayerStack make_stack()
    {
        const Config::Value root = SaTest::require_value(Config::parse_json(K_MODEL_JSON, "<test>"));
        return SaTest::require_value(NN::build_layer_stack(
            make_layer_registry(), SaTest::require_value(Config::parse_model(root, "<test>"))));
    }

    /**
     * @brief Traces @p model into @p graph, then creates the state of the traced model.
     * @return The state; a failed create is reported and stops the process on value().
     */
    template<typename M>
    NN::ModelState traced_state(SushiBLAS::Engine& engine, M& model, Graph::Graph& graph)
    {
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(Shape{4, 6}, "inputs");
        SA_EXPECT_OK(model.forward(builder, x));

        Result<NN::ModelState> created = NN::ModelState::create(engine, model);
        SA_EXPECT_OK(created);
        return std::move(created).value();
    }

    /**
     * @class Materialised
     * @brief A traced and initialised model, and the state that holds its tensors.
     *
     * Owns the state, because every tensor a test holds has to outlive the comparison.
     */
    template<typename M>
    class Materialised
    {
        public:
            Materialised(SushiAI::ExecutionBackend& backend, M model, std::uint64_t seed)
                : model_(std::move(model)), state_(traced_state(backend.engine(), model_, graph_))
            {
                NN::InitPolicy policy;
                policy.seed = seed;
                policy.zero_final_layer = false;   // so every parameter carries real numbers
                SA_EXPECT_OK(NN::initialize(backend, state_, policy));
            }

            M& model() noexcept { return model_; }
            NN::ModelState& state() noexcept { return state_; }

            /** @brief Every parameter's raw bit patterns, in walk order. */
            std::vector<std::uint32_t> bits()
            {
                std::vector<std::uint32_t> out;
                NN::for_each_parameter(model_, [&](const std::string& name, NN::Parameter&)
                {
                    const SushiBLAS::Tensor& tensor = tensor_named(name);
                    const std::vector<float> values = ::SushiAI::read_elements<float>(tensor).value();
                    for (int64_t i = 0; i < tensor.num_elements; ++i)
                    {
                        std::uint32_t pattern = 0;
                        std::memcpy(&pattern, &values[i], sizeof(pattern));
                        out.push_back(pattern);
                    }
                });
                return out;
            }

            /** @brief Every parameter's dotted name, in walk order. */
            std::vector<std::string> names()
            {
                std::vector<std::string> out;
                NN::for_each_parameter(model_, [&out](const std::string& name, NN::Parameter&)
                {
                    out.push_back(name);
                });
                return out;
            }

        private:
            /**
             * @brief Returns the state tensor of the parameter called @p name.
             * @return The tensor; stops the process when no entry has that name, which the walk
             *         of the same model rules out.
             */
            SushiBLAS::Tensor& tensor_named(const std::string& name)
            {
                Result<SushiBLAS::Tensor*> found = state_.tensor(name);
                SA_EXPECT_OK(found);
                return *found.value();
            }

            M model_;
            Graph::Graph graph_{};
            NN::ModelState state_;
    };

    using SaTest::ScratchFile;
}

TEST_F(Medium_Checkpoint, SavesAndLoadsEveryParameterBitForBit)
{
    const ScratchFile file("sushiai_roundtrip.sushi");

    Materialised<MLP> trained(backend(), make_sequential(), 11);
    const std::vector<std::uint32_t> expected = trained.bits();

    SA_EXPECT_OK(IO::save_checkpoint(file.path(), trained.state()));

    // A different seed, so a load that did nothing at all would be visible.
    Materialised<MLP> fresh(backend(), make_sequential(), 22);
    ASSERT_NE(fresh.bits(), expected);

    SA_EXPECT_OK(IO::load_checkpoint(file.path(), fresh.state()));
    EXPECT_EQ(fresh.bits(), expected);
}

TEST_F(Medium_Checkpoint, ASequentialCheckpointLoadsIntoAnEquivalentLayerStackAndBack)
{
    // Both spellings of the model swap a checkpoint; see tests/layers/io/README.md.
    const ScratchFile from_sequential("sushiai_equivalence_a.sushi");
    const ScratchFile from_stack("sushiai_equivalence_b.sushi");

    Materialised<MLP> compile_time(backend(), make_sequential(), 7);
    Materialised<NN::LayerStack> run_time(backend(), make_stack(), 99);

    // Names must match before any load is compared; see tests/layers/io/README.md.
    ASSERT_EQ(compile_time.names(), run_time.names());
    ASSERT_EQ(compile_time.names(),
              (std::vector<std::string>{"0.weight", "0.bias", "2.weight", "2.bias"}));

    const std::vector<std::uint32_t> sequential_bits = compile_time.bits();
    ASSERT_NE(run_time.bits(), sequential_bits);

    // Sequential -> LayerStack
    SA_EXPECT_OK(IO::save_checkpoint(from_sequential.path(), compile_time.state()));
    SA_EXPECT_OK(IO::load_checkpoint(from_sequential.path(), run_time.state()));
    EXPECT_EQ(run_time.bits(), sequential_bits);

    // The return trip loads into a third model; see tests/layers/io/README.md.
    Materialised<MLP> third(backend(), make_sequential(), 123);
    ASSERT_NE(third.bits(), sequential_bits);

    SA_EXPECT_OK(IO::save_checkpoint(from_stack.path(), run_time.state()));
    SA_EXPECT_OK(IO::load_checkpoint(from_stack.path(), third.state()));
    EXPECT_EQ(third.bits(), sequential_bits);
}

namespace
{
    class Medium_StateCheckpoint : public SaTest::EngineTest {};

    /**
     * @struct NormModel
     * @brief A model holding one BatchNorm2d named "bn", with the graph and updates of its trace.
     */
    struct NormModel
    {
        /** @brief The model, whose samples are [4, 4, 3]. */
        NN::ModelGraph model{Shape{4, 4, 3}};

        /** @brief The graph the training trace fills. */
        Graph::Graph graph;

        /** @brief The updates the training trace requests. */
        NN::BufferUpdateList updates;
    };

    /** @brief Adds the BatchNorm2d to @p norm and traces a training pass through it. */
    void trace_norm(NormModel& norm)
    {
        SA_ASSERT_OK_AND_ASSIGN(const auto out,
                                norm.model.add("bn", NN::BatchNorm2d(3, NN::NormOptions{}),
                                               norm.model.input()));
        SA_EXPECT_OK(norm.model.output("normalised", out));

        const Graph::GraphBuilder builder(norm.graph);
        const Graph::ValueID x = builder.input(Shape{2, 4, 4, 3}, "x");
        SA_EXPECT_OK(norm.model.trace(NN::Trace::training(builder, norm.updates), x));
    }

    /** @brief Writes a distinct value into every element of every entry, buffers included. */
    void fill_state(NN::ModelState& state, float base)
    {
        float offset = base;
        for (const NN::StateEntry& entry : state.entries())
        {
            SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* tensor, state.tensor(entry.state));
            std::vector<float> values(static_cast<std::size_t>(tensor->num_elements));
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = offset + 0.25f * static_cast<float>(i);
            SA_EXPECT_OK(::SushiAI::write_elements(*tensor, values));
            offset += 1.0f;
        }
    }

    /** @brief Writes every element of every entry of @p state into @p out as bit patterns. */
    void collect_bits(NN::ModelState& state, std::vector<std::uint32_t>& out)
    {
        out.clear();
        for (const NN::StateEntry& entry : state.entries())
        {
            SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* tensor, state.tensor(entry.state));
            SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> values, ::SushiAI::read_elements<float>(*tensor));
            for (int64_t i = 0; i < tensor->num_elements; ++i)
            {
                std::uint32_t pattern = 0;
                std::memcpy(&pattern, &values[i], sizeof(pattern));
                out.push_back(pattern);
            }
        }
    }

    /** @brief Holds the names and payload lengths of the records of a checkpoint, in order. */
    struct FileListing
    {
        std::vector<std::string> names;             /**< The record names. */
        std::vector<std::uint64_t> payload_bytes;   /**< The payload length of each record. */
    };

    /** @brief Reads every record of the checkpoint at @p path and returns what it lists. */
    FileListing list_file(const std::filesystem::path& path)
    {
        FileListing listed;
        std::ifstream in(path, std::ios::binary);
        EXPECT_TRUE(in.is_open());
        IO::CheckpointReader reader = SaTest::require_value(IO::CheckpointReader::open(in));
        while (reader.read_count() < reader.count())
        {
            const IO::TensorRecord record = SaTest::require_value(reader.next());
            listed.names.push_back(record.name);
            listed.payload_bytes.push_back(record.payload_bytes());
            std::vector<std::uint8_t> payload(record.payload_bytes());
            SA_EXPECT_OK(reader.read_payload(record, payload.data()));
        }
        return listed;
    }

    /** @brief Returns the name of each entry of @p state, in its order. */
    std::vector<std::string> entry_names(NN::ModelState& state)
    {
        std::vector<std::string> names;
        for (const NN::StateEntry& entry : state.entries())
            names.push_back(entry.name);
        return names;
    }

    /** @brief Returns the byte length of the float32 tensor of each entry of @p state. */
    std::vector<std::uint64_t> entry_payload_bytes(NN::ModelState& state)
    {
        std::vector<std::uint64_t> lengths;
        for (const NN::StateEntry& entry : state.entries())
        {
            const SushiBLAS::Tensor& tensor = *state.tensor(entry.state).value();
            lengths.push_back(static_cast<std::uint64_t>(tensor.num_elements) * sizeof(float));
        }
        return lengths;
    }

} // namespace

/**
 * @brief Tests that every parameter and buffer of a state, statistics included, round-trips
 *        bit for bit through a checkpoint.
 */
TEST_F(Medium_StateCheckpoint, SavesAndLoadsParametersAndBuffersBitForBit)
{
    const ScratchFile file("sushiai_state_roundtrip.sushi");

    NormModel saved_model;
    trace_norm(saved_model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState saved,
                            NN::ModelState::create(*engine, saved_model.model));
    fill_state(saved, 1.0f);
    std::vector<std::uint32_t> expected;
    collect_bits(saved, expected);

    SA_EXPECT_OK(IO::save_checkpoint(file.path(), saved));

    NormModel loaded_model;
    trace_norm(loaded_model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState loaded,
                            NN::ModelState::create(*engine, loaded_model.model));
    fill_state(loaded, 2.0f);
    std::vector<std::uint32_t> before;
    collect_bits(loaded, before);
    ASSERT_NE(before, expected);

    SA_EXPECT_OK(IO::load_checkpoint(file.path(), loaded));
    std::vector<std::uint32_t> after;
    collect_bits(loaded, after);
    EXPECT_EQ(after, expected);
}

/**
 * @brief Tests that the file holds one record per entry, in the walk order of the state, and
 *        that each record's payload is the length its header declares.
 */
TEST_F(Medium_StateCheckpoint, TheFileListsEveryEntryInWalkOrder)
{
    const ScratchFile file("sushiai_state_walk_order.sushi");

    NormModel norm;
    trace_norm(norm);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, norm.model));
    fill_state(state, 1.0f);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), state));

    const FileListing listed = list_file(file.path());

    EXPECT_EQ(listed.names, entry_names(state));
    EXPECT_EQ(listed.payload_bytes, entry_payload_bytes(state));
}

/**
 * @brief Tests that a path whose directory does not exist is refused as an invalid file.
 */
TEST_F(Medium_StateCheckpoint, AnUnwritablePathIsInvalidFile)
{
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "sushiai_state_no_such_directory";
    std::error_code ignored;
    ASSERT_FALSE(std::filesystem::exists(directory, ignored));

    NormModel norm;
    trace_norm(norm);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, norm.model));

    SA_EXPECT_FAILURE(IO::save_checkpoint(directory / "state.sushi", state),
                      StatusCode::InvalidFile);
}

/** @brief Tests that a save over a file replaces it whole and leaves no partial file. */
TEST_F(Medium_StateCheckpoint, ASaveOverAFileReplacesItAndLeavesNoPartialFile)
{
    const ScratchFile file("sushiai_state_replace.sushi");

    NormModel saved_model;
    trace_norm(saved_model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState saved,
                            NN::ModelState::create(*engine, saved_model.model));
    fill_state(saved, 1.0f);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), saved));
    fill_state(saved, 2.0f);
    std::vector<std::uint32_t> expected;
    collect_bits(saved, expected);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), saved));

    NormModel loaded_model;
    trace_norm(loaded_model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState loaded,
                            NN::ModelState::create(*engine, loaded_model.model));
    SA_EXPECT_OK(IO::load_checkpoint(file.path(), loaded));
    std::vector<std::uint32_t> after;
    collect_bits(loaded, after);

    EXPECT_EQ(after, expected);
    std::error_code ignored;
    EXPECT_FALSE(std::filesystem::exists(file.path().string() + ".partial", ignored));
}

/** @brief Tests that a save onto a directory is refused and leaves the directory and no partial file. */
TEST_F(Medium_StateCheckpoint, ASaveOntoADirectoryIsRefusedAndLeavesNoPartialFile)
{
    const std::filesystem::path target =
        std::filesystem::temp_directory_path() / "sushiai_state_refused_target";
    std::error_code ignored;
    std::filesystem::remove_all(target, ignored);
    ASSERT_TRUE(std::filesystem::create_directories(target));
    {
        std::ofstream kept(target / "kept.txt");
        kept << "kept";
    }

    NormModel norm;
    trace_norm(norm);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, norm.model));
    fill_state(state, 1.0f);

    SA_EXPECT_FAILURE(IO::save_checkpoint(target, state), StatusCode::InvalidFile);

    EXPECT_TRUE(std::filesystem::is_directory(target, ignored));
    EXPECT_TRUE(std::filesystem::exists(target / "kept.txt", ignored));
    EXPECT_FALSE(std::filesystem::exists(target.string() + ".partial", ignored));
    std::filesystem::remove_all(target, ignored);
}

namespace
{
    using Shallow = NN::Sequential<NN::Linear>;

    /** @brief The refusals of a load, decided on names and shapes, over bytes and a host state. */
    class Small_CheckpointRefusal : public ::testing::Test
    {
        protected:
            /** @brief The host backend the states of a case are created on. */
            HostExecutionBackend backend;
    };
} // namespace

/** @brief Tests that an entry the file does not supply is refused, and the refusal names it. */
TEST_F(Small_CheckpointRefusal, AParameterTheFileDoesNotSupplyIsRefusedAndNamesIt)
{
    // A different architecture, so the file lacks 2.weight and 2.bias.
    Materialised<Shallow> shallow(backend, Shallow(NN::Linear{6, 8}), 5);
    const std::string file = SaTest::checkpoint_bytes(SaTest::records_of(shallow.state()));

    Materialised<MLP> deep(backend, make_sequential(), 6);
    SA_EXPECT_FAILURE(IO::load_checkpoint(SaTest::as_bytes(file), "shallow.sushi", deep.state()),
                      StatusCode::Incompatible, "does not supply", "2.weight");
}

/** @brief Tests that a record the model has no entry for is refused, and the refusal names it. */
TEST_F(Small_CheckpointRefusal, AParameterTheModelDoesNotHaveIsRefusedAndNamesIt)
{
    Materialised<MLP> deep(backend, make_sequential(), 5);
    const std::string file = SaTest::checkpoint_bytes(SaTest::records_of(deep.state()));

    Materialised<Shallow> shallow(backend, Shallow(NN::Linear{6, 8}), 6);
    SA_EXPECT_FAILURE(IO::load_checkpoint(SaTest::as_bytes(file), "deep.sushi", shallow.state()),
                      StatusCode::Incompatible, "2.weight", "this model has no such entry");
}

/** @brief Tests that shapes are compared, not element counts, and the refusal shows both. */
TEST_F(Small_CheckpointRefusal, AShapeMismatchIsRefusedWithBothShapes)
{
    Materialised<Shallow> wide(backend, Shallow(NN::Linear{6, 8}), 5);
    const std::string file = SaTest::checkpoint_bytes(SaTest::records_of(wide.state()));

    Materialised<Shallow> narrow(backend, Shallow(NN::Linear{6, 4}), 6);
    SA_EXPECT_FAILURE(IO::load_checkpoint(SaTest::as_bytes(file), "wide.sushi", narrow.state()),
                      StatusCode::Incompatible, "0.weight", "[8, 6]", "[4, 6]");
}

/** @brief Tests that a name the file supplies twice is refused, and the refusal names it. */
TEST_F(Small_CheckpointRefusal, ADuplicatedNameIsRefusedAndNamesTheDuplicate)
{
    // save_checkpoint cannot write a duplicated name, so the bytes are written by hand.
    Materialised<MLP> model(backend, make_sequential(), 5);
    const std::string file = SaTest::checkpoint_bytes(
        {IO::TensorRecord{"0.weight", DType::Float32, Shape{8, 6}},
         IO::TensorRecord{"0.bias", DType::Float32, Shape{8}},
         IO::TensorRecord{"0.bias", DType::Float32, Shape{8}},
         IO::TensorRecord{"2.bias", DType::Float32, Shape{4}}});

    SA_EXPECT_FAILURE(
        IO::load_checkpoint(SaTest::as_bytes(file), "duplicate.sushi", model.state()),
        StatusCode::Incompatible, "supplies", "0.bias", "twice");
}

/** @brief Tests that a checkpoint without the buffers is refused, naming the running mean. */
TEST_F(Small_CheckpointRefusal, ACheckpointWithoutBuffersIsRefusedAndNamesTheRunningMean)
{
    NormModel norm;
    trace_norm(norm);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend.engine(), norm.model));
    const std::string file = SaTest::checkpoint_bytes(SaTest::records_of(state, true));

    SA_EXPECT_FAILURE(IO::load_checkpoint(SaTest::as_bytes(file), "parameters.sushi", state),
                      StatusCode::Incompatible, "running_mean");
}

/** @brief Tests that fresh entries keep their values while the file supplies the rest. */
TEST_F(Medium_Checkpoint, FreshEntriesKeepTheirValuesAndMayDifferInShape)
{
    const ScratchFile file("sushiai_fresh_shape.sushi");
    using Wider = NN::Sequential<NN::Linear, NN::GELU, NN::Linear>;
    Materialised<MLP> source(backend(), make_sequential(), 11);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), source.state()));
    Materialised<Wider> target(backend(), Wider(NN::Linear{6, 8}, NN::GELU{}, NN::Linear{8, 6}),
                               22);
    const std::vector<std::uint32_t> drawn = target.bits();
    const std::vector<std::string> fresh = {"2.*"};

    SA_EXPECT_OK(IO::load_checkpoint(file.path(), target.state(), fresh));

    // The first layer holds 8 * 6 weights and 8 biases; the fresh layer follows them.
    const std::vector<std::uint32_t> loaded = target.bits();
    const std::vector<std::uint32_t> saved = source.bits();
    EXPECT_EQ(std::vector<std::uint32_t>(loaded.begin(), loaded.begin() + 56),
              std::vector<std::uint32_t>(saved.begin(), saved.begin() + 56));
    EXPECT_EQ(std::vector<std::uint32_t>(loaded.begin() + 56, loaded.end()),
              std::vector<std::uint32_t>(drawn.begin() + 56, drawn.end()));
}

/** @brief Tests that the file need not hold a fresh entry, and must hold every other one. */
TEST_F(Medium_Checkpoint, OnlyFreshEntriesMayBeAbsentFromTheFile)
{
    const ScratchFile file("sushiai_fresh_absent.sushi");
    using Shallow = NN::Sequential<NN::Linear>;
    Materialised<Shallow> source(backend(), Shallow(NN::Linear{6, 8}), 11);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), source.state()));
    Materialised<MLP> target(backend(), make_sequential(), 22);

    const std::vector<std::string> output_layer = {"2.*"};
    SA_EXPECT_OK(IO::load_checkpoint(file.path(), target.state(), output_layer));
    const std::vector<std::string> weight_only = {"2.weight"};
    SA_EXPECT_FAILURE(IO::load_checkpoint(file.path(), target.state(), weight_only),
                      StatusCode::Incompatible, "2.bias");
}

/** @brief Tests that a fresh pattern matching no entry of the model is refused. */
TEST_F(Medium_Checkpoint, AFreshPatternMatchingNoEntryIsRefused)
{
    const ScratchFile file("sushiai_fresh_unknown.sushi");
    Materialised<MLP> source(backend(), make_sequential(), 11);
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), source.state()));
    const std::vector<std::string> fresh = {"9.*"};

    SA_EXPECT_FAILURE(IO::load_checkpoint(file.path(), source.state(), fresh),
                      StatusCode::InvalidDescription, "9.*", "matches no entry");
}
