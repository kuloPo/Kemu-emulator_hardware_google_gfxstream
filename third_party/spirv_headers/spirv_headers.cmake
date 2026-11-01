# Copyright 2026 The Android Open Source Project
# SPDX-License-Identifier: Apache-2.0

if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
    if(DEPENDENCY_RESOLUTION STREQUAL "SYSTEM")
        find_package(SPIRV-Headers CONFIG REQUIRED)
    else()
        include(FetchContent)
        if(POLICY CMP0135)
            cmake_policy(SET CMP0135 NEW)
        endif()
        # Match the revision used by spirv_headers.MODULE.bazel.
        FetchContent_Declare(
            spirv_headers
            URL https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/b824a462d4256d720bebb40e78b9eb8f78bbb305
            URL_HASH SHA256=c693867f10a7760ef1bcf85419d51783586768cc2c601d03841bc6a8b2554b9c)
        FetchContent_MakeAvailable(spirv_headers)
        if(COMMAND android_license)
            android_license(
                TARGET SPIRV-Headers SPIRV-Headers::SPIRV-Headers
                LIBNAME SPIRV-Headers
                URL https://github.com/KhronosGroup/SPIRV-Headers
                SPDX MIT
                LICENSE https://github.com/KhronosGroup/SPIRV-Headers/blob/b824a462d4256d720bebb40e78b9eb8f78bbb305/LICENSE
                LOCAL "${spirv_headers_SOURCE_DIR}/LICENSE")
        endif()
    endif()
endif()
