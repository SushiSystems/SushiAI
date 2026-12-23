/**************************************************************************/
/* validated_tiny_run.hpp                                                 */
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
 * @file validated_tiny_run.hpp
 * @brief Declares the engine fixture the validation pass tests share over the tiny run.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string>
#include <utility>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>

#include "registries.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"
#include "training_setup.hpp"
#include "validation_pass.hpp"

/** @brief Holds the training file the split-step tests share over the tiny run's model. */
namespace SushiAI::Apps::TinyRunTest
{
    /** @brief Holds the tiny run's files, the RunBuild over them and a validation of them. */
    struct ValidatedTinyRun
    {
        Config::TrainSpec spec;                /**< The training file; outlives the build. */
        Config::TrainSpec validated;           /**< The same file with a "validation". */
        Config::ModelSpec model;               /**< The model file the training file names. */
        Registries registries;                 /**< The rows the data block is built from. */
        std::unique_ptr<RunBuild> build;       /**< What prepare_run() built over the file. */
    };

    /** @brief Gives a suite an engine and the passes over the tiny run. */
    class ValidatedTinyRunTest : public SushiAI::Test::EngineTest
    {
        protected:
            /**
             * @brief Prepares the tiny run and parses its file again with a validation of one
             *        batch of @p rows rows, evaluated every @p every_epochs epochs.
             */
            Result<std::unique_ptr<ValidatedTinyRun>> prepare_tiny(int rows, int every_epochs)
            {
                std::unique_ptr<ValidatedTinyRun> made = std::make_unique<ValidatedTinyRun>();
                made->spec = tiny_spec("", 7);
                made->validated = tiny_spec(
                    R"(, "validation": {"data": {"type": "rings", "batch_size": )" +
                        std::to_string(rows) + R"(, "batches": 2, "classes": 4, "seed": 11},
                        "every_epochs": )" + std::to_string(every_epochs) + "}",
                    7);
                SA_TRY_ASSIGN(made->model, Config::load_model(made->spec.model_path));
                SA_TRY_ASSIGN(made->registries, compose_registries());
                SA_TRY_ASSIGN(made->build,
                              prepare_run(made->registries, "<test>", made->spec, made->model,
                                          backend(), SetupScope::Step));
                return Result<std::unique_ptr<ValidatedTinyRun>>(std::move(made));
            }

            /** @brief Builds the pass of @p made over the setup of its build. */
            Result<std::unique_ptr<ValidationPass>> pass_of(
                ValidatedTinyRun& made, Optim::EvaluationWeights* weights = nullptr)
            {
                const ValidationForm* const form =
                    made.registries.runs.validation_of(made.validated.objective_type);
                return form->make(ValidationContext{made.registries, made.validated, made.model,
                                                    backend(), made.build->setup(), weights});
            }
    };
} // namespace SushiAI::Apps::TinyRunTest
