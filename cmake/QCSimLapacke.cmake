# QCSim is included as headers, so every consumer instantiating its tensor
# types must compile with the same SVD implementation and link its provider.
add_library(maestro_qcsim_lapacke INTERFACE)
set(QCSIM_USE_LAPACKE AUTO CACHE STRING "Use LAPACKE for larger QCSim tensor SVDs (AUTO, ON, OFF)")
set_property(CACHE QCSIM_USE_LAPACKE PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${QCSIM_USE_LAPACKE}" lapacke_mode)
if(lapacke_mode STREQUAL "OFF")
    message(STATUS "QCSim tensor SVD: Eigen (LAPACKE disabled)")
    return()
elseif(NOT lapacke_mode MATCHES "^(ON|AUTO)$")
    message(FATAL_ERROR "QCSIM_USE_LAPACKE must be AUTO, ON or OFF")
endif()

set(QCSIM_LAPACKE_ROOT "" CACHE PATH "Prefix containing the LAPACKE headers and libraries")
set(QCSIM_LAPACKE_LIBRARY "" CACHE FILEPATH "Override the LAPACKE provider library")
set(QCSIM_LAPACK_LIBRARIES "" CACHE STRING "Additional LAPACK/BLAS libraries for a split or static LAPACKE")
option(QCSIM_LAPACKE_SINGLE_THREADED "The supplied LAPACKE provider is guaranteed single-threaded" OFF)
set(lapacke_roots "${QCSIM_LAPACKE_ROOT}" "$ENV{QCSIM_LAPACKE_ROOT}" "${OpenBLAS_ROOT}" "$ENV{OpenBLAS_ROOT}")
# Reuse the BLAS already selected for Aer. This also finds the headers next to
# a Windows wheel build's explicit BLAS import library.
foreach(library IN LISTS BLAS_LIBRARIES)
    if(IS_ABSOLUTE "${library}")
        get_filename_component(libdir "${library}" DIRECTORY)
        list(APPEND lapacke_roots "${libdir}/..")
    endif()
endforeach()
find_path(QCSIM_LAPACKE_INCLUDE_DIR lapacke.h HINTS ${lapacke_roots} ${OpenBLAS_INCLUDE_DIRS}
    PATH_SUFFIXES include include/openblas openblas include/lapacke lapacke)

include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${QCSIM_LAPACKE_INCLUDE_DIR}")
set(lapacke_probe [=[
    #include <complex>
    #ifdef _MSC_VER
    #pragma warning(disable: 4190)
    #endif
    #define lapack_complex_float std::complex<float>
    #define lapack_complex_double std::complex<double>
    #include <lapacke.h>
    int main() {
        std::complex<double> matrix{};
        return LAPACKE_zgesdd(LAPACK_COL_MAJOR, 'N', 0, 0, &matrix, 1, nullptr, nullptr, 1, nullptr, 1);
    }
]=])
if(QCSIM_LAPACKE_INCLUDE_DIR)
    set(lapacke_blas ${BLAS_LIBRARIES})
    if(NOT lapacke_blas AND NOT QCSIM_LAPACKE_LIBRARY)
        find_library(QCSIM_OPENBLAS_LIBRARY NAMES openblas libopenblas HINTS ${lapacke_roots} PATH_SUFFIXES lib lib64)
        if(QCSIM_OPENBLAS_LIBRARY)
            set(lapacke_blas "${QCSIM_OPENBLAS_LIBRARY}")
        endif()
    endif()
    # OpenBLAS can provide LAPACKE directly. Also support a separate C
    # interface (e.g. Debian liblapacke) and explicit provider selections.
    unset(MAESTRO_BLAS_HAS_LAPACKE CACHE)
    if(lapacke_blas AND NOT QCSIM_LAPACKE_LIBRARY)
        set(CMAKE_REQUIRED_LIBRARIES ${lapacke_blas} ${QCSIM_LAPACK_LIBRARIES})
        check_cxx_source_compiles("${lapacke_probe}" MAESTRO_BLAS_HAS_LAPACKE)
    endif()
    if(MAESTRO_BLAS_HAS_LAPACKE)
        set(lapacke_libraries ${CMAKE_REQUIRED_LIBRARIES})
    else()
        if(QCSIM_LAPACKE_LIBRARY)
            set(lapacke_library "${QCSIM_LAPACKE_LIBRARY}")
        else()
            find_library(QCSIM_NETLIB_LAPACKE_LIBRARY NAMES lapacke liblapacke HINTS ${lapacke_roots} PATH_SUFFIXES lib lib64)
            set(lapacke_library "${QCSIM_NETLIB_LAPACKE_LIBRARY}")
        endif()
        if(lapacke_library)
            set(CMAKE_REQUIRED_LIBRARIES "${lapacke_library}" ${QCSIM_LAPACK_LIBRARIES} ${lapacke_blas})
            unset(MAESTRO_HAS_LAPACKE CACHE)
            check_cxx_source_compiles("${lapacke_probe}" MAESTRO_HAS_LAPACKE)
            if(MAESTRO_HAS_LAPACKE)
                set(lapacke_libraries ${CMAKE_REQUIRED_LIBRARIES})
            endif()
        endif()
    endif()
endif()

if(lapacke_libraries)
    message(STATUS "QCSim tensor SVD: LAPACKE (${lapacke_libraries})")
    if(NOT QCSIM_LAPACKE_INCLUDE_DIR IN_LIST CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
        target_include_directories(maestro_qcsim_lapacke SYSTEM INTERFACE "${QCSIM_LAPACKE_INCLUDE_DIR}")
    endif()
    target_link_libraries(maestro_qcsim_lapacke INTERFACE ${lapacke_libraries})
    target_compile_definitions(maestro_qcsim_lapacke INTERFACE QCSIM_USE_LAPACKE)
    if(QCSIM_LAPACKE_SINGLE_THREADED)
        target_compile_definitions(maestro_qcsim_lapacke INTERFACE QCSIM_LAPACKE_SINGLE_THREADED)
    else()
        unset(MAESTRO_LAPACKE_OPENBLAS CACHE)
        check_cxx_source_compiles("extern \"C\" int openblas_get_num_threads();
            int main() { return openblas_get_num_threads(); }" MAESTRO_LAPACKE_OPENBLAS)
        if(MAESTRO_LAPACKE_OPENBLAS)
            target_compile_definitions(maestro_qcsim_lapacke INTERFACE QCSIM_LAPACKE_OPENBLAS)
        endif()
    endif()
    if(WIN32)
        foreach(library IN LISTS lapacke_libraries)
            if(NOT EXISTS "${library}")
                continue()
            endif()
            # Some OpenBLAS import libraries name libopenblas.exp.dll even
            # though the package ships libopenblas.dll.
            file(STRINGS "${library}" dll_name LIMIT_COUNT 1
                REGEX "^(lib)?([Oo]pen[Bb][Ll][Aa][Ss]|lapacke)[a-zA-Z0-9_.-]*[.][Dd][Ll][Ll]$")
            if(dll_name AND NOT TARGET maestro_stage_${dll_name})
                get_filename_component(libdir "${library}" DIRECTORY)
                string(REPLACE ".exp.dll" ".dll" package_name "${dll_name}")
                unset(provider_dll CACHE)
                find_file(provider_dll NAMES "${dll_name}" "${package_name}" PATHS "${libdir}" "${libdir}/../bin" NO_DEFAULT_PATH)
                if(provider_dll)
                    # Standalone benchmarks also load the DLL when built on
                    # their own. Generate its destination for the active config.
                    set(stage_script "${CMAKE_CURRENT_BINARY_DIR}/stage-${dll_name}-$<CONFIG>.cmake")
                    file(GENERATE OUTPUT "${stage_script}" CONTENT
                        "file(MAKE_DIRECTORY \"$<TARGET_FILE_DIR:maestro>\")\nconfigure_file(\"${provider_dll}\" \"$<TARGET_FILE_DIR:maestro>/${dll_name}\" COPYONLY)\n")
                    add_custom_target(maestro_stage_${dll_name} COMMAND ${CMAKE_COMMAND} -P "${stage_script}" VERBATIM)
                    add_dependencies(maestro_qcsim_lapacke maestro_stage_${dll_name})
                    if(SKBUILD)
                        set(dll_destination maestro)
                    else()
                        set(dll_destination .)
                    endif()
                    install(FILES "${provider_dll}" DESTINATION "${dll_destination}" RENAME "${dll_name}")
                endif()
            endif()
        endforeach()
    endif()
elseif(lapacke_mode STREQUAL "ON")
    message(FATAL_ERROR "Cannot compile and link LAPACKE_zgesdd. Set QCSIM_LAPACKE_ROOT or provide QCSIM_LAPACKE_INCLUDE_DIR, QCSIM_LAPACKE_LIBRARY and any required QCSIM_LAPACK_LIBRARIES.")
else()
    message(STATUS "QCSim tensor SVD: Eigen (usable LAPACKE not found)")
endif()
cmake_pop_check_state()
