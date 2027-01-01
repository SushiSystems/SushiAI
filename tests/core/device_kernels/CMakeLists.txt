# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Tests and compile-time checks of device_kernels headers; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER device_kernels
    SOURCES
        compile_assignment_kernels.cpp
        compile_detection_decode_kernels.cpp
        compile_detection_loss_kernels.cpp
        compile_export.cpp
        compile_graph_kernels.cpp
        compile_optim_kernels.cpp
        test_step_scalar_view.cpp
    LINKS
        $<COMPILE_ONLY:sushiai_module_device_kernels>)
