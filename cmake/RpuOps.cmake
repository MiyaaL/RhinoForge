# Prefer the SDK installed for this Python over unrelated legacy CMake prefixes.
# sysconfig identifies the interpreter's installation even when pip's isolated
# build environment hides its site-packages from Python imports.
if(CMAKE_DISABLE_FIND_PACKAGE_rpu_ops)
    return()
endif()
if(NOT rpu_ops_DIR AND DEFINED ENV{rpu_ops_DIR})
    set(rpu_ops_DIR "$ENV{rpu_ops_DIR}")
endif()
if(NOT rpu_ops_DIR AND Python3_EXECUTABLE)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/find_rpu_ops.py"
        RESULT_VARIABLE _rpu_ops_discovery_status
        OUTPUT_VARIABLE _rpu_ops_python_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _rpu_ops_discovery_status EQUAL 0)
        message(FATAL_ERROR "Unable to inspect this Python's installed rpu-ops SDK")
    endif()
    if(_rpu_ops_python_dir)
        set(rpu_ops_DIR "${_rpu_ops_python_dir}")
        message(STATUS "Auto-detected Python rpu_ops SDK: ${rpu_ops_DIR}")
    endif()
endif()
if(rpu_ops_DIR)
    if(NOT EXISTS "${rpu_ops_DIR}/rpu_opsConfig.cmake"
            AND NOT EXISTS "${rpu_ops_DIR}/rpu_ops-config.cmake")
        message(FATAL_ERROR "Invalid rpu_ops_DIR: ${rpu_ops_DIR}")
    endif()
    find_package(rpu_ops 0.2 CONFIG REQUIRED PATHS "${rpu_ops_DIR}" NO_DEFAULT_PATH)
else()
    # Source operators remain optional for reference-only release installs.
    find_package(rpu_ops 0.2 CONFIG QUIET)
endif()
