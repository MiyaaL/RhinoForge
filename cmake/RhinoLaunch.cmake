# Use an explicit SDK selection first, then Launch packaged with this Python's
# rpu_ops SDK. Older local SDKs may use the sibling operator checkout instead.
set(RHINO_LAUNCH_DIR "" CACHE PATH "Launch root from an approved rpu_ops/runtime/launch")
if(NOT RHINO_LAUNCH_DIR AND DEFINED ENV{RHINO_LAUNCH_DIR})
    set(RHINO_LAUNCH_DIR "$ENV{RHINO_LAUNCH_DIR}")
endif()
if(NOT rhino_launch_DIR AND DEFINED ENV{rhino_launch_DIR})
    set(rhino_launch_DIR "$ENV{rhino_launch_DIR}")
endif()
if(NOT RHINO_LAUNCH_DIR AND NOT rhino_launch_DIR AND rpu_ops_DIR)
    get_filename_component(_rhino_python_package
        "${rpu_ops_DIR}/../rhino_launch" ABSOLUTE)
    if(EXISTS "${_rhino_python_package}/rhino_launchConfig.cmake")
        set(rhino_launch_DIR "${_rhino_python_package}")
        message(STATUS "Auto-detected Python Rhino Launch SDK: ${rhino_launch_DIR}")
    endif()
endif()
if(NOT RHINO_LAUNCH_DIR AND NOT rhino_launch_DIR)
    get_filename_component(_rhino_sibling
        "${CMAKE_SOURCE_DIR}/../rpu_ops/runtime/launch" ABSOLUTE)
    if(EXISTS "${_rhino_sibling}")
        set(RHINO_LAUNCH_DIR "${_rhino_sibling}")
        message(STATUS "Auto-detected sibling Rhino Launch SDK: ${RHINO_LAUNCH_DIR}")
    endif()
endif()
if(RHINO_LAUNCH_DIR)
    get_filename_component(RHINO_LAUNCH_DIR "${RHINO_LAUNCH_DIR}" ABSOLUTE)
    set(_rhino_release "${RHINO_LAUNCH_DIR}/../RELEASE.txt")
    if(NOT EXISTS "${_rhino_release}")
        message(FATAL_ERROR "RHINO_LAUNCH_DIR requires adjacent runtime/RELEASE.txt: ${_rhino_release}")
    endif()
    file(STRINGS "${_rhino_release}" _rhino_version REGEX "^launch_version=")
    if(NOT _rhino_version STREQUAL "launch_version=1.0.0")
        message(FATAL_ERROR "RHINO_LAUNCH_DIR requires launch_version=1.0.0 in ${_rhino_release}")
    endif()
    foreach(_rhino_header IN ITEMS
            rhino_launch_def.h rhino_launch_features.h rhino_launch_program.h
            rhino_launch_kernel.h rhino_launch_buffer.h rhino_launch_queue.h version.h)
        if(NOT EXISTS "${RHINO_LAUNCH_DIR}/include/${_rhino_header}")
            message(FATAL_ERROR "RHINO_LAUNCH_DIR is missing public header: ${_rhino_header}")
        endif()
    endforeach()
    # Clear a previous configure's cached result if the selected root changed.
    unset(_rhino_library CACHE)
    unset(_rhino_library)
    find_library(_rhino_library NAMES librhino_launch.so
        PATHS "${RHINO_LAUNCH_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
    add_library(rhino_launch::rhino_launch SHARED IMPORTED)
    set_target_properties(rhino_launch::rhino_launch PROPERTIES
        IMPORTED_LOCATION "${_rhino_library}"
        INTERFACE_INCLUDE_DIRECTORIES "${RHINO_LAUNCH_DIR}/include")
    message(STATUS "Rhino Launch 1.0.0 (repository runtime): ${_rhino_library}")
else()
    # A bad explicit package path must not silently select a different SDK.
    if(rhino_launch_DIR AND NOT EXISTS "${rhino_launch_DIR}/rhino_launchConfig.cmake"
            AND NOT EXISTS "${rhino_launch_DIR}/rhino_launch-config.cmake")
        message(FATAL_ERROR "Invalid rhino_launch_DIR: ${rhino_launch_DIR}")
    endif()
    if(rhino_launch_DIR)
        find_package(rhino_launch 1.0.0 EXACT CONFIG REQUIRED
            PATHS "${rhino_launch_DIR}" NO_DEFAULT_PATH)
    else()
        find_package(rhino_launch 1.0.0 EXACT CONFIG REQUIRED)
    endif()
endif()
