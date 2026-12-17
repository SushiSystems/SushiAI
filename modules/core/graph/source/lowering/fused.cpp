/**************************************************************************/
/* fused.cpp                                                              */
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
 * @file fused.cpp
 * @brief Implements the lowering rows of the fused operations.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/fused.hpp>

#include <cstddef>
#include <cstdint>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiAI/device_kernels/graph_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/lowering/context.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Names the in-place activation a fused GEMM row ends in. */
            using ActivationKernel =
                SushiBLAS::TaskHandle (SushiBLAS::NonLinearOps::*)(SushiBLAS::Tensor&);

            /**
             * @brief Records one GEMM node in the form the fusion selector chooses.
             * @param form The form the node matched; a member of the GEMM_BIAS family.
             * @param identity The operation the whole-match task is recorded under.
             * @param tail The activation after the bias, or null when @p form has none.
             * @param launch_whole Launches the fused GEMM kernel for @p form via sushiai_device.
             */
            template<typename LaunchWhole>
            [[nodiscard]] Status record_fused_gemm(const LoweringContext& context, FusedForm form,
                                                   const Ops::OpName& identity,
                                                   ActivationKernel tail,
                                                   LaunchWhole&& launch_whole)
            {
                const bool spills = fused_form_spills(form);
                context.require_arity(3, spills ? 2u : 1u);

                const Value& result = context.output_value(0);
                const Shape& out_shape = result.shape;
                const DType dtype = result.dtype;

                // The epilogue indexes one row and one column, so the result is unbatched.
                SA_FATAL_IF(out_shape.rank() != 2,
                            "{} (node {}) needs a rank-2 result; got {}",
                            context.name(), context.id(), out_shape.to_string());

                if (spills)
                {
                    const Value& spilled = context.output_value(1);
                    SA_FATAL_IF(spilled.shape != out_shape,
                                "{} (node {}) spills its pre-activation into a {} buffer, but its "
                                "result is {}; the two are the same tensor written twice",
                                context.name(), context.id(),
                                spilled.shape.to_string(), out_shape.to_string());
                    SA_FATAL_IF(spilled.dtype != dtype,
                                "{} (node {}) spills its pre-activation as {} but computes in {}; "
                                "the epilogue stores the value it is holding, in the element type "
                                "the GEMM was instantiated for",
                                context.name(), context.id(),
                                dtype_name(spilled.dtype), dtype_name(dtype));
                }

                const SushiBLAS::Tensor& a = context.input(0);
                const SushiBLAS::Tensor& b = context.input(1);
                const SushiBLAS::Tensor& bias = context.input(2);
                SA_TRY_ASSIGN(SushiBLAS::Tensor& c, context.output(0));

                SushiBLAS::Tensor* aux = nullptr;
                if (spills)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor& spill, context.output(1));
                    aux = &spill;
                }

                SushiBLAS::BLASOps blas(context.recorder());
                SushiBLAS::NonLinearOps nonlinear(context.recorder());

                const Node& node = context.node();
                const auto transpose_a = transpose_of(node.attributes.flag(0));
                const auto transpose_b = transpose_of(node.attributes.flag(1));

                FusionQuery query;
                query.matched = form;
                query.dtype = dtype;
                query.rows = out_shape[0];
                query.columns = out_shape[1];
                query.operand_is_contiguous = bias.is_contiguous();

                const FusionChoice choice = context.select(query);
                const std::size_t before = context.emitted();
                std::size_t tasks = 0;

                // context.select() refuses every answer but form, GEMMBias and None.
                if (choice.form == form)
                {
                    launch_whole(context.recorder(), a, b, bias, c, aux, transpose_a, transpose_b,
                                 identity.name.data(), identity.id);
                    tasks += 1;
                }
                else if (choice.form == FusedForm::GEMMBias)
                {
                    DeviceKernels::record_gemm_bias(context.recorder(), a, b, bias, c, transpose_a,
                                                    transpose_b, Ops::K_GEMM_BIAS.name.data(),
                                                    Ops::K_GEMM_BIAS.id);
                    tasks += 1;
                }
                else
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor& rows,
                                  context.ones(Shape{out_shape[0]}, dtype));

                    blas.gemm(a, b, c, transpose_a, transpose_b, 1.0, 0.0);
                    blas.ger(rows, bias, c, 1.0f);
                    tasks += 2;
                }

                // Only the whole match spills and folds the activation inside its epilogue.
                if (spills && choice.form != form)
                {
                    blas.copy(c, *aux);
                    tasks += 1;
                }

                if (tail != nullptr && choice.form != form)
                {
                    (nonlinear.*tail)(c);
                    tasks += 1;
                }

                context.count(tasks);
                context.close_selection(before);
                return Status();
            }
        } // namespace

        Status lower_gemm_bias(const LoweringContext& context) noexcept
        {
            return record_fused_gemm(
                context, FusedForm::GEMMBias, Ops::K_GEMM_BIAS, nullptr,
                [](SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& a,
                   const SushiBLAS::Tensor& b, const SushiBLAS::Tensor& bias,
                   SushiBLAS::Tensor& c, SushiBLAS::Tensor*,
                   SushiBLAS::Core::Transpose trans_a, SushiBLAS::Core::Transpose trans_b,
                   const char* name, SushiRuntime::OperationID op_id)
                {
                    DeviceKernels::record_gemm_bias(recorder, a, b, bias, c, trans_a, trans_b,
                                                    name, op_id);
                });
        }

        Status lower_gemm_bias_relu(const LoweringContext& context) noexcept
        {
            return record_fused_gemm(
                context, FusedForm::GEMMBiasReLU, Ops::K_GEMM_BIAS_RELU,
                &SushiBLAS::NonLinearOps::relu,
                [](SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& a,
                   const SushiBLAS::Tensor& b, const SushiBLAS::Tensor& bias,
                   SushiBLAS::Tensor& c, SushiBLAS::Tensor*,
                   SushiBLAS::Core::Transpose trans_a, SushiBLAS::Core::Transpose trans_b,
                   const char* name, SushiRuntime::OperationID op_id)
                {
                    DeviceKernels::record_gemm_bias_relu(recorder, a, b, bias, c, trans_a, trans_b,
                                                         name, op_id);
                });
        }

        Status lower_gemm_bias_sigmoid(const LoweringContext& context) noexcept
        {
            return record_fused_gemm(
                context, FusedForm::GEMMBiasSigmoid, Ops::K_GEMM_BIAS_SIGMOID,
                &SushiBLAS::NonLinearOps::sigmoid,
                [](SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& a,
                   const SushiBLAS::Tensor& b, const SushiBLAS::Tensor& bias,
                   SushiBLAS::Tensor& c, SushiBLAS::Tensor*,
                   SushiBLAS::Core::Transpose trans_a, SushiBLAS::Core::Transpose trans_b,
                   const char* name, SushiRuntime::OperationID op_id)
                {
                    DeviceKernels::record_gemm_bias_sigmoid(recorder, a, b, bias, c, trans_a,
                                                            trans_b, name, op_id);
                });
        }

        Status lower_gemm_bias_tanh(const LoweringContext& context) noexcept
        {
            return record_fused_gemm(
                context, FusedForm::GEMMBiasTanh, Ops::K_GEMM_BIAS_TANH,
                &SushiBLAS::NonLinearOps::tanh,
                [](SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& a,
                   const SushiBLAS::Tensor& b, const SushiBLAS::Tensor& bias,
                   SushiBLAS::Tensor& c, SushiBLAS::Tensor*,
                   SushiBLAS::Core::Transpose trans_a, SushiBLAS::Core::Transpose trans_b,
                   const char* name, SushiRuntime::OperationID op_id)
                {
                    DeviceKernels::record_gemm_bias_tanh(recorder, a, b, bias, c, trans_a, trans_b,
                                                         name, op_id);
                });
        }

        Status lower_gemm_bias_gelu(const LoweringContext& context) noexcept
        {
            return record_fused_gemm(
                context, FusedForm::GEMMBiasGELU, Ops::K_GEMM_BIAS_GELU,
                &SushiBLAS::NonLinearOps::gelu,
                [](SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& a,
                   const SushiBLAS::Tensor& b, const SushiBLAS::Tensor& bias,
                   SushiBLAS::Tensor& c, SushiBLAS::Tensor* aux,
                   SushiBLAS::Core::Transpose trans_a, SushiBLAS::Core::Transpose trans_b,
                   const char* name, SushiRuntime::OperationID op_id)
                {
                    DeviceKernels::record_gemm_bias_gelu(recorder, a, b, bias, c, *aux, trans_a,
                                                         trans_b, name, op_id);
                });
        }

        Status lower_exp_sub_scale(const LoweringContext& context) noexcept
        {
            context.require_arity(2, 1);

            const Value& result = context.output_value(0);
            const Shape& out_shape = result.shape;

            SushiBLAS::Tensor& a = context.mutable_input(0);
            SushiBLAS::Tensor& b = context.mutable_input(1);
            SA_TRY_ASSIGN(SushiBLAS::Tensor& out, context.output(0));

            SushiBLAS::BLASOps blas(context.recorder());
            SushiBLAS::ElementwiseOps elementwise(context.recorder());

            // Both arms multiply by the factor in the element type of the result.
            const double alpha = context.node().attributes.get(0);

            FusionQuery query;
            query.matched = FusedForm::ExpSubScale;
            query.dtype = result.dtype;
            query.rows = out_shape.rank() > 0 ? out_shape[0] : 0;
            query.columns = out_shape.rank() > 1 ? out_shape[1] : 1;

            const FusionChoice choice = context.select(query);
            const std::size_t before = context.emitted();
            std::size_t tasks = 0;

            if (choice.form == FusedForm::None)
            {
                blas.copy(a, out);
                elementwise.exp(out);
                elementwise.sub(out, b, out);
                blas.scal(alpha, out);
                tasks = 4;
            }
            else
            {
                DeviceKernels::record_exp_sub_scale(
                    context.recorder(), out, a, b, alpha, result.dtype == DType::Float64,
                    Ops::K_EXP_SUB_SCALE.name.data(), Ops::K_EXP_SUB_SCALE.id);
                tasks = 1;
            }

            context.count(tasks);
            context.close_selection(before);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
