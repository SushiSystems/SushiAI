/**************************************************************************/
/* onnx_norm_fold.hpp                                                     */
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
 * @file onnx_norm_fold.hpp
 * @brief Declares the folding of the normalisations of an ONNX graph into its convolutions.
 * @author Mustafa Garip
 * @see docs/design/MODEL_IMPORT/EXPORT.md
 */

#pragma once

#include <SushiAI/failure/status.hpp>
#include <SushiAI/interchange/onnx_graph.hpp>

namespace SushiAI
{
    namespace Vision::Exporters
    {
        namespace Detail
        {
            /**
             * @brief Folds each BatchNormalization into the Conv it alone reads: the filters and
             *        the bias take the scale and the shift, and the node goes.
             * @pre @p graph comes from the exporter's rows: float32 initializers, one reader each.
             * @return InvalidDescription for vectors that are not one value per filter.
             */
            [[nodiscard]] Status fold_onnx_normalisations(Interchange::OnnxGraph& graph);
        } // namespace Detail
    } // namespace Vision::Exporters
} // namespace SushiAI
