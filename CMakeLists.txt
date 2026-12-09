cmake_minimum_required(VERSION 3.20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(perc17_dsp
    VERSION 0.1.0
    DESCRIPTION "A lightweight C++ DSP Library"
    LANGUAGES CXX
)
# Header-only library
add_library(perc17_dsp INTERFACE)
add_library(perc17::dsp ALIAS perc17_dsp)

target_include_directories(perc17_dsp
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(perc17_dsp INTERFACE cxx_std_20)

# Tests and docs belong to a standalone perc17_dsp build. A plugin that pulls this
# project in with add_subdirectory should not download googletest.
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    # Exclude googletest sources from compile_commands.json so clangd infers
    # header flags from our C++20 test targets rather than gtest's C++14/17 ones.
    set_target_properties(gtest gtest_main PROPERTIES EXPORT_COMPILE_COMMANDS OFF)

    add_subdirectory(tests)

    find_package(Doxygen OPTIONAL_COMPONENTS dot)

    if(DOXYGEN_FOUND)
        set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile)
        add_custom_target(docs
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_SOURCE_DIR}/docs/doxygen
            COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_IN}
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            COMMENT "Generiere API-Dokumentation mit Doxygen"
            VERBATIM
        )
    endif()
endif()
