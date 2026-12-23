/**************************************************************************/
/* test_teacher_build.cpp                                                 */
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
 * @file test_teacher_build.cpp
 * @brief Tests the frozen teacher built from files and the roles of an averaged one.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "teacher_build.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    constexpr std::string_view K_MODEL =
        R"({"format_version": 2, "input": {"shape": [2]},
            "layers": [{"type": "linear", "units": 3}]})";

    /** @brief Writes a model whose output is its bias {1, 2, 3}, whatever it reads. */
    Config::TeacherSpec write_teacher(const std::filesystem::path& folder,
                                      const Apps::Registries& registries,
                                      ExecutionBackend& backend)
    {
        std::filesystem::create_directories(folder);
        std::ofstream(folder / "teacher.json") << K_MODEL;
        const Config::ModelSpec spec =
            SaTest::require_value(Config::load_model(folder / "teacher.json"));
        NN::ModelGraph model =
            SaTest::require_value(NN::build_model(registries.nodes, spec));
        SA_EXPECT_OK(Train::build_probe_graph(
                         model, SaTest::require_value(Train::batch_shape(1, spec.input_shape)),
                         Train::GraphOptions{})
                         .status());
        NN::ModelState state =
            SaTest::require_value(NN::ModelState::create(backend.engine(), model));
        for (const NN::StateEntry& entry : state.entries())
        {
            std::vector<double> values(static_cast<std::size_t>(entry.shape.num_elements()));
            if (values.size() == 3)
                values = {1.0, 2.0, 3.0};
            SA_EXPECT_OK(
                write_reals(*SaTest::require_value(state.tensor(entry.state)), values));
        }
        SA_EXPECT_OK(IO::save_checkpoint(folder / "teacher.sushi", state));

        Config::TeacherSpec teacher;
        teacher.model = folder / "teacher.json";
        teacher.weights = folder / "teacher.sushi";
        teacher.roles = {{"teacher_logits", ""}};
        return teacher;
    }
} // namespace

/** @brief Tests that a frozen teacher fills its role with its model's output. */
TEST(Medium_TeacherBuild, AFrozenTeacherFillsItsRoleWithItsOutput)
{
    const SaTest::ScratchDirectory folder("teacher_build");
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    const Config::TeacherSpec spec = write_teacher(folder.path(), registries, backend);

    SA_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<Train::Teacher> teacher,
                            Apps::make_frozen_teacher(registries, spec, backend, Shape{2, 2}));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor inputs,
                            allocate_tensor(backend.engine(), Shape{2, 2}, DType::Float32,
                                            TensorAccess::Host));
    SaTest::write_tensor(inputs, std::vector<double>{4, 5, 6, 7});
    std::vector<Data::BatchTarget> targets(1);
    targets[0].role = "teacher_logits";
    SA_ASSERT_OK_AND_ASSIGN(targets[0].values,
                            allocate_tensor(backend.engine(), Shape{2, 3}, DType::Float32,
                                            TensorAccess::Host));

    SA_EXPECT_OK(teacher->fill(inputs, targets));

    EXPECT_EQ(SaTest::read_tensor(targets[0].values),
              (std::vector<double>{1, 2, 3, 1, 2, 3}));
}

/** @brief Tests that an averaged teacher states the shapes of the student's outputs. */
TEST(Small_TeacherBuild, AnAveragedTeacherStatesTheShapesOfTheOutputs)
{
    Config::TeacherSpec spec;
    spec.averaged = true;
    spec.roles = {{"teacher_logits", ""}};
    const std::vector<Train::OutputShape> outputs{{"logits", Shape{4, 3}}};

    SA_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<Train::AveragedTeacher> teacher,
                            Apps::make_averaged_teacher(spec, outputs));
    spec.roles = {{"teacher_logits", "missing"}};

    ASSERT_EQ(teacher->targets().size(), 1u);
    EXPECT_EQ(teacher->targets()[0].sample_shape, (Shape{3}));
    SA_EXPECT_FAILURE(Apps::make_averaged_teacher(spec, outputs).status(),
                      StatusCode::InvalidDescription, "teacher_logits");
}
