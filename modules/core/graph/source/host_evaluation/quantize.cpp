/**************************************************************************/
/* quantize.cpp                                                           */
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
 * @file quantize.cpp
 * @brief Computes the fake quantisation operations on the host.
 * @author Mustafa Garip
 */

#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            Status host_fake_quantize(const HostNodeContext& context) noexcept
            {
                const std::vector<double>& x = context.input(0);
                const std::vector<double>& scale = context.input(1);
                const FakeQuantGrid grid = read_fake_quant_grid(context.node().attributes);
                const OpID op = context.node().op;
                const double lo = grid.q_min;
                const double hi = grid.q_max;
                const double z = grid.zero_point;
                std::vector<double>& y = context.output(0);
                const std::size_t run = x.size() / scale.size();
                for (std::size_t i = 0; i < x.size(); ++i)
                {
                    const double s = grid.axis == QuantAxis::Leading ? scale[i / run]
                                                                     : scale[i % scale.size()];
                    const double ratio = x[i] / s;
                    const double rounded = std::nearbyint(ratio);
                    const double q = rounded + z;
                    if (op == Ops::K_FAKE_QUANTIZE.id)
                        y[i] = (std::min(std::max(q, lo), hi) - z) * s;
                    else if (op == Ops::K_FAKE_QUANTIZE_MASK.id)
                        y[i] = q >= lo && q <= hi ? 1.0 : 0.0;
                    else
                        y[i] = q < lo ? lo - z : q > hi ? hi - z : rounded - ratio;
                }

                return Status();
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
