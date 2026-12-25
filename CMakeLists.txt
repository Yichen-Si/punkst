cmake_minimum_required(VERSION 3.15...3.23)
project(punkst)

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(CheckIPOSupported)

# Default single-config generators to Release for better runtime performance.
if (NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the build type." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
  message(STATUS "No build type selected; defaulting to Release for runtime performance.")
endif()

# TBB
option(FETCH_TBB
  "If ON, download & build oneTBB via FetchContent when no system TBB is found"
  OFF
)
# punkst uses the oneTBB API (e.g. <tbb/parallel_pipeline.h>), which legacy
# TBB (2020 and older, e.g. Ubuntu's libtbb2-dev) does not provide. Asking for
# 2021 makes CMake skip a legacy install and keep looking for a newer one.
find_package(TBB 2021 QUIET)
if (NOT TBB_FOUND)
  if (NOT FETCH_TBB)
    message(FATAL_ERROR
      "oneTBB (TBB 2021 or newer) was not found on your system; a legacy TBB (2020 or older, e.g. libtbb2-dev) is not sufficient.\n"
      "Please install oneTBB (e.g. libtbb-dev / brew install tbb) and/or provide the path using -DTBB_DIR or -DCMAKE_PREFIX_PATH (see README.md or docs/install.md).\n"
      "Not recommended slow option: re-run CMake with -DFETCH_TBB=ON to download and build oneTBB from source."
    )
  endif()
  # Only reached when FETCH_TBB=ON
  include(FetchContent)
  FetchContent_Declare(
    oneTBB
    GIT_REPOSITORY https://github.com/uxlfoundation/oneTBB.git
    GIT_TAG        v2023.0.0
  )
  set(TBB_TEST OFF CACHE BOOL "Build oneTBB tests" FORCE)
  FetchContent_MakeAvailable(oneTBB)
endif()

set(APP_EXE punkst)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PUNKST_RUNTIME_OUTPUT_DIRECTORY
  "${CMAKE_CURRENT_SOURCE_DIR}/bin"
  CACHE PATH "Directory for punkst executable output"
)

# Eigen
set(EIGEN3_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ext/eigen")
if (NOT EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/Dense")
    message(FATAL_ERROR "Eigen submodule missing. Did you run 'git submodule update --init'?")
endif()
add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")

# Developer-only comparison for tiled exact inner-product k-NN.
option(PUNKST_EXPERIMENTAL_CBLAS "Build the developer-only CBLAS comparison kernel" OFF)
mark_as_advanced(PUNKST_EXPERIMENTAL_CBLAS)
set(PUNKST_HAVE_CBLAS 0)
set(PUNKST_HAVE_OPENBLAS 0)
if (PUNKST_EXPERIMENTAL_CBLAS)
  find_package(BLAS QUIET)
  find_path(PUNKST_CBLAS_INCLUDE_DIR cblas.h
    PATH_SUFFIXES openblas openblas-pthread)
  if (BLAS_FOUND AND PUNKST_CBLAS_INCLUDE_DIR)
    set(CMAKE_REQUIRED_INCLUDES "${PUNKST_CBLAS_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES "${BLAS_LIBRARIES}")
    check_cxx_source_compiles(
      "#include <cblas.h>\nint main() { double a=1,b=1,c=0; cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,1,1,1,1,&a,1,&b,1,0,&c,1); return c == 1 ? 0 : 1; }"
      PUNKST_CBLAS_WORKS)
    if (PUNKST_CBLAS_WORKS)
      set(PUNKST_HAVE_CBLAS 1)
      check_cxx_source_compiles(
        "#include <cblas.h>\nint main() { int n=openblas_get_num_threads(); openblas_set_num_threads(n); return 0; }"
        PUNKST_OPENBLAS_THREAD_API_WORKS)
      if (PUNKST_OPENBLAS_THREAD_API_WORKS)
        set(PUNKST_HAVE_OPENBLAS 1)
      endif()
      message(STATUS "Enabled developer-only CBLAS inner-product k-NN comparison kernel")
    else()
      message(STATUS "BLAS found without a usable CBLAS interface; using Eigen k-NN")
    endif()
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
  else()
    message(STATUS "CBLAS not found; using Eigen k-NN")
  endif()
else()
  message(STATUS "Using Eigen k-NN (developer CBLAS comparison disabled)")
endif()

option(ENABLE_PORTABLE_BUILD "Disable architecture-specific tuning flags for maximum CPU portability" OFF)
option(ENABLE_X86_64_V3 "Enable -march=x86-64-v3 (requires compatible x86_64 CPU at runtime)" OFF)
option(ENABLE_X86_64_V4 "Enable -march=x86-64-v4 (requires compatible AVX-512 x86_64 CPU at runtime)" OFF)
if (ENABLE_X86_64_V3 AND ENABLE_X86_64_V4)
  message(FATAL_ERROR "ENABLE_X86_64_V3 and ENABLE_X86_64_V4 are mutually exclusive.")
endif()

# Optional Faiss approximate-neighbor indexes. The pinned source checkout is
# expected at ext/faiss for production builds; PUNKST_FAISS_SOURCE_DIR permits
# an external checkout for development and packaging. AUTO enables Faiss when
# its source and build prerequisites are available, while explicit ON is strict.
set(PUNKST_ENABLE_FAISS_ANN AUTO CACHE STRING
  "Build Faiss HNSW and NN-descent k-NN backends: AUTO, ON, or OFF")
set_property(CACHE PUNKST_ENABLE_FAISS_ANN PROPERTY STRINGS AUTO ON OFF)
set(PUNKST_FAISS_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ext/faiss"
  CACHE PATH "Pinned Faiss source checkout used by PUNKST_ENABLE_FAISS_ANN")

string(TOUPPER "${PUNKST_ENABLE_FAISS_ANN}" PUNKST_FAISS_ANN_MODE)
if (NOT PUNKST_FAISS_ANN_MODE STREQUAL "AUTO"
    AND NOT PUNKST_FAISS_ANN_MODE STREQUAL "ON"
    AND NOT PUNKST_FAISS_ANN_MODE STREQUAL "OFF")
  message(FATAL_ERROR
    "PUNKST_ENABLE_FAISS_ANN must be AUTO, ON, or OFF; got '${PUNKST_ENABLE_FAISS_ANN}'")
endif()

set(PUNKST_HAVE_FAISS_ANN 0 CACHE INTERNAL
  "Whether Faiss ANN support is available in this build" FORCE)
set(PUNKST_FAISS_UNAVAILABLE_REASONS)
if (NOT PUNKST_FAISS_ANN_MODE STREQUAL "OFF")
  if (CMAKE_VERSION VERSION_LESS 3.24)
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS "CMake 3.24 or newer is required")
  endif()
  if (NOT EXISTS "${PUNKST_FAISS_SOURCE_DIR}/CMakeLists.txt"
      OR NOT EXISTS "${PUNKST_FAISS_SOURCE_DIR}/faiss/IndexHNSW.h"
      OR NOT EXISTS "${PUNKST_FAISS_SOURCE_DIR}/faiss/IndexNNDescent.h")
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS
      "the pinned Faiss source is missing or incomplete at ${PUNKST_FAISS_SOURCE_DIR}")
  endif()
  if (NOT "cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS
      "the C++ compiler does not advertise C++20 support")
  endif()

  find_package(OpenMP QUIET COMPONENTS CXX)
  if (NOT OpenMP_CXX_FOUND)
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS "OpenMP C++ was not found")
  endif()
  find_package(BLAS QUIET)
  if (NOT BLAS_FOUND)
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS "BLAS was not found")
  endif()
  find_package(LAPACK QUIET)
  if (NOT LAPACK_FOUND)
    list(APPEND PUNKST_FAISS_UNAVAILABLE_REASONS "LAPACK was not found")
  endif()

  if (PUNKST_FAISS_UNAVAILABLE_REASONS)
    list(JOIN PUNKST_FAISS_UNAVAILABLE_REASONS "; " PUNKST_FAISS_UNAVAILABLE_MESSAGE)
    if (PUNKST_FAISS_ANN_MODE STREQUAL "ON")
      message(FATAL_ERROR
        "PUNKST_ENABLE_FAISS_ANN=ON, but Faiss cannot be configured: ${PUNKST_FAISS_UNAVAILABLE_MESSAGE}")
    endif()
    message(STATUS
      "Faiss ANN unavailable; building without it: ${PUNKST_FAISS_UNAVAILABLE_MESSAGE}")
  else()
    set(PUNKST_HAVE_FAISS_ANN 1 CACHE INTERNAL
      "Whether Faiss ANN support is available in this build" FORCE)
  endif()
endif()

if (PUNKST_HAVE_FAISS_ANN)
  set(FAISS_ENABLE_GPU OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_CUVS OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_ROCM OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_MKL OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_METAL OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_SVS OFF CACHE BOOL "" FORCE)
  set(FAISS_USE_LTO OFF CACHE BOOL "" FORCE)
  if (ENABLE_PORTABLE_BUILD)
    set(FAISS_OPT_LEVEL generic CACHE STRING "" FORCE)
    set(PUNKST_FAISS_TARGET faiss)
  elseif (ENABLE_X86_64_V4)
    set(FAISS_OPT_LEVEL avx512 CACHE STRING "" FORCE)
    set(PUNKST_FAISS_TARGET faiss_avx512)
  elseif (ENABLE_X86_64_V3)
    set(FAISS_OPT_LEVEL avx2 CACHE STRING "" FORCE)
    set(PUNKST_FAISS_TARGET faiss_avx2)
  else()
    set(FAISS_OPT_LEVEL generic CACHE STRING "" FORCE)
    set(PUNKST_FAISS_TARGET faiss)
  endif()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  add_subdirectory("${PUNKST_FAISS_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/faiss" EXCLUDE_FROM_ALL)
  message(STATUS
    "Enabled Faiss HNSW and NN-descent k-NN backends (${PUNKST_FAISS_ANN_MODE})")
else()
  if (PUNKST_FAISS_ANN_MODE STREQUAL "OFF")
    message(STATUS "Faiss HNSW and NN-descent k-NN backends are disabled (OFF)")
  endif()
endif()

option(ENABLE_IMAGE_OUTPUT "Build PNG image output commands" ON)
if (ENABLE_IMAGE_OUTPUT)
  find_package(PNG REQUIRED)
  message(STATUS "Found libpng version ${PNG_VERSION_STRING}")
else()
  message(STATUS "ENABLE_IMAGE_OUTPUT=OFF: PNG image output commands disabled.")
endif()

# Clipper2
set(CLIPPER2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ext/clipper2")
if (NOT EXISTS "${CLIPPER2_DIR}/CPP/Clipper2Lib/include/clipper2/clipper.h")
  message(FATAL_ERROR "Clipper2 submodule missing. Did you run 'git submodule update --init --recursive'?")
endif()
add_library(Clipper2_core STATIC
  ${CLIPPER2_DIR}/CPP/Clipper2Lib/src/clipper.engine.cpp
  ${CLIPPER2_DIR}/CPP/Clipper2Lib/src/clipper.offset.cpp
  ${CLIPPER2_DIR}/CPP/Clipper2Lib/src/clipper.rectclip.cpp
  ${CLIPPER2_DIR}/CPP/Clipper2Lib/src/clipper.triangulation.cpp
)
target_include_directories(Clipper2_core PUBLIC
  ${CLIPPER2_DIR}/CPP/Clipper2Lib/include
)

set(CLUSTERING_CORE_SOURCE_FILES
    src/clustering_core/dense_kmeans.hpp
    src/clustering_core/dense_kmeans.cpp
    src/clustering_core/knn.hpp
    src/clustering_core/knn_internal.hpp
    src/clustering_core/knn.cpp
    src/clustering_core/cosine_clustering.hpp
    src/clustering_core/cosine_clustering.cpp
    src/clustering_core/leiden.hpp
    src/clustering_core/leiden.cpp
    src/clustering_core/projection.hpp
    src/clustering_core/projection.cpp
    src/clustering_core/qda_projection.hpp
    src/clustering_core/qda_projection.cpp
    src/clustering_core/partition_classifier.hpp
    src/clustering_core/partition_classifier.cpp
    src/clustering_core/partition_classifier_lrvb.hpp
    src/clustering_core/partition_classifier_lrvb.cpp
    src/multires_core/diffusion_graph.hpp
    src/multires_core/diffusion_graph.cpp
    src/multires_core/artifacts.hpp
    src/multires_core/artifacts.cpp
    src/multires_core/graph_artifact_io.hpp
    src/multires_core/graph_artifact_io.cpp
    src/multires_core/metric_graph.hpp
    src/multires_core/metric_graph.cpp
    src/multires_core/graph_coarsening.hpp
    src/multires_core/graph_coarsening.cpp
    src/multires_core/raw_affinity_graph.hpp
    src/multires_core/raw_affinity_graph.cpp
    src/multires_core/resolution_selection.hpp
    src/multires_core/resolution_selection.cpp
    src/multires_core/selection_artifact.hpp
    src/multires_core/selection_artifact.cpp
    src/multires_core/scene_construction.hpp
    src/multires_core/scene_construction.cpp
    src/multires_core/scene_artifact.hpp
    src/multires_core/scene_artifact.cpp
    src/multires_core/scene_artifact_io.hpp
    src/multires_core/scene_artifact_io.cpp
    src/multires_core/scene_projection.hpp
    src/multires_core/scene_projection.cpp
    src/multires_core/scene_projection_artifact.hpp
    src/multires_core/scene_projection_artifact.cpp
)

if (PUNKST_HAVE_FAISS_ANN)
  add_library(punkst_faiss_ann STATIC
    src/clustering_core/faiss_ann.hpp
    src/clustering_core/faiss_ann.cpp
  )
  set_target_properties(punkst_faiss_ann PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(punkst_faiss_ann PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(punkst_faiss_ann PRIVATE
    Eigen3::Eigen ${PUNKST_FAISS_TARGET})
endif()

set(SOURCE_FILES
    script/test.cpp
    src/commands.hpp
    src/punkst.h
    src/punkst.cpp
    src/utils.h
    src/utils.cpp
    src/geometry_utils.hpp
    src/kdtree_utils.hpp
    src/utils_sys.hpp
    src/utils_sys.cpp
    src/hexgrid.h
    src/bccgrid.hpp
    src/threads.hpp
    src/tile_io.hpp
    src/tile_io.cpp
    src/tilereader.hpp
    src/tilereader.cpp
    src/tilereader_binary.hpp
    src/tiles2bins.hpp
    src/tiles2bins.cpp
    src/dataunits.hpp
    src/dataunits.cpp
    src/document_spool.hpp
    src/document_spool.cpp
    src/lda.hpp
    src/lda.cpp
    src/lda_state.hpp
    src/lda_state.cpp
    src/lda_svb.cpp
    src/lda_scvb0.cpp
    src/gamma_pois_common.hpp
    src/gamma_pois_topic.hpp
    src/gamma_pois_topic.cpp
    src/gamma_pois_topic_v1.hpp
    src/gamma_pois_topic_v1.cpp
    src/gamma_pois_dispersion.hpp
    src/gamma_pois_dispersion.cpp
    ${CLUSTERING_CORE_SOURCE_FILES}
    src/linear_embedding.hpp
    src/linear_embedding.cpp
    src/hdp.hpp
    src/hdp.cpp
    src/topic_svb.hpp
    src/topic_svb.cpp
    src/numerical_utils.hpp
    src/numerical_utils.cpp
    src/pts2tiles.hpp
    script/preprocess_options.hpp
    script/factor_eval_common.hpp
    script/factor_eval_common.cpp
    script/count_cache_options.hpp
    script/pts2tiles.cpp
    script/pts2tiles_binary.cpp
    script/tiles2hex.cpp
    script/tiles2rois.cpp
    script/fit_lda.cpp
    script/fit_gampois.cpp
    script/fit_gampois_v1.cpp
    script/transform_gampois.cpp
    script/cli_common.cpp
    script/linear_embedding_cli.hpp
    script/leiden.cpp
    script/linear_embed.cpp
    script/partition_classifier.cpp
    script/multires.cpp
    script/multires_selection.cpp
    script/multires_scenes.cpp
    script/multires_scene_projections.cpp
    script/fit_hdp.cpp
    script/transform_lda.cpp
    script/lda_prob_dot.cpp
    script/factor_evaluation.cpp
    script/reference_screen.cpp
    script/factor_eval_naive.cpp
    src/slda.hpp
    src/tiles2minibatch.hpp
    src/tiles2minibatch.cpp
    src/tiles2slda.hpp
    src/tiles2slda.cpp
    script/pixel_decode.cpp
    src/tiles2cooccurrence.hpp
    script/coocurrence.cpp
    script/cooc_init.cpp
    src/cooc_init.cpp
    src/cooc_init.hpp
    src/cooc_matrix.cpp
    src/cooc_matrix.hpp
    src/markerselection.hpp
    script/coloc2markers.cpp
    script/convert_dge.cpp
    script/multisample_pipeline.cpp
    script/merge_units.cpp
    src/cndtest.hpp
    src/poisreg.hpp
    src/poisreg.cpp
    src/mixpois.hpp
    src/mixpois.cpp
    src/newtons.hpp
    src/poisnmf.hpp
    src/poisnmf.cpp
    script/fit_nmf.cpp
    script/transform_nmf.cpp
    src/vst.hpp
    src/glm.hpp
    src/glm.cpp
    script/feature_selection.cpp
    script/gene_bins.cpp
    src/tiles2nmf.hpp
    src/tiles2nmf.cpp
    src/region_query.hpp
    src/region_query.cpp
    src/gene_bin_utils.hpp
    script/de_chisq.cpp
    src/tileoperator.hpp
    src/tileoperator_common.hpp
    src/tileoperator_io.cpp
    src/tileoperator_base.cpp
    src/tileoperator_inner.cpp
    src/tileoperator_mlt.cpp
    src/tileoperator_sglmol.cpp
    src/tileoperator_masks.cpp
    src/tileoperator_spatial.cpp
    src/tileoperator.cpp
    src/flex_io.hpp
    src/flex_io.cpp
    src/mlt_utils.hpp
    src/mlt_utils.cpp
    src/vector_tile_utils.hpp
    src/vector_tile_utils.cpp
    src/mvt_utils.hpp
    src/mvt_utils.cpp
    src/pmtiles_utils.hpp
    src/pmtiles_utils.cpp
    src/pmtiles_export.cpp
    src/pmtiles_points.cpp
    src/pmtiles_analysis.cpp
    src/analysis_points.cpp
    src/weighted_tiles.cpp
    src/pmtiles_raster.cpp
    src/factor_raster_pmtiles.cpp
    src/pmtiles_pyramid.hpp
    src/pmtiles_pyramid.cpp
    src/simple_polygon_pmtiles.hpp
    src/simple_polygon_pmtiles.cpp
    src/factor_polygon_pmtiles.hpp
    src/factor_polygon_pmtiles.cpp
    src/tiles2mono.hpp
    src/tiles2mono.cpp
    script/manipulate_tiles.cpp
    script/build_pyramid.cpp
    script/export_pmtiles.cpp
    script/poly2pmtiles.cpp
    script/poly2pmtiles_generic.cpp
    script/cells2pmtiles.cpp
    script/tiles2mono.cpp
    script/deploy_cartoscope.cpp
    script/multi_cde_lowres_common.hpp
    script/multi_cde_lowres_common.cpp
    script/multi_cde_lowres.cpp
    script/multi_cde_lowres_nb.cpp
    script/multi_cde_pixel_common.cpp
    script/multi_cde_pixel.cpp
    script/multi_cde_region_pixel.cpp
  )

if (ENABLE_IMAGE_OUTPUT)
  list(APPEND SOURCE_FILES
    src/image_utils.hpp
    src/png_utils.cpp
    src/tiff_utils.cpp
    src/image_pmtiles.hpp
    src/image_pmtiles.cpp
    script/draw_pixel_factors.cpp
    script/draw_lowres_factors.cpp
    script/draw_pixel_genes.cpp
    script/image2pmtiles.cpp
  )
else()
  list(APPEND SOURCE_FILES
    script/image_output_disabled.cpp
  )
endif()

add_executable(${APP_EXE} ${SOURCE_FILES})
set_target_properties(${APP_EXE} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PUNKST_RUNTIME_OUTPUT_DIRECTORY}"
)

target_include_directories(${APP_EXE} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/script
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/ext
    ${CMAKE_CURRENT_SOURCE_DIR}/ext/cimg
    ${CMAKE_CURRENT_SOURCE_DIR}/ext/nanoflann
    ${CMAKE_CURRENT_SOURCE_DIR}/ext/nlohmann
    $<$<BOOL:${PUNKST_HAVE_CBLAS}>:${PUNKST_CBLAS_INCLUDE_DIR}>
)
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_package(BZip2 REQUIRED)
find_package(LibLZMA)
option(ENABLE_REMOTE_IO "Enable libcurl-backed http(s)/s3 random-access readers" ON)
# Release tarballs link a static libcurl + OpenSSL so that https works on any
# Linux distribution without run-time TLS plug-ins. Build the prefix with
# script/build_static_curl.sh. Empty (the default) uses the system libcurl.
set(PUNKST_STATIC_CURL_PREFIX "" CACHE PATH
  "Prefix with a static libcurl and OpenSSL (see script/build_static_curl.sh); empty uses the system libcurl")
if (ENABLE_REMOTE_IO AND PUNKST_STATIC_CURL_PREFIX)
  foreach (required_file include/curl/curl.h lib/libcurl.a lib/libssl.a lib/libcrypto.a)
    if (NOT EXISTS "${PUNKST_STATIC_CURL_PREFIX}/${required_file}")
      message(FATAL_ERROR
        "PUNKST_STATIC_CURL_PREFIX=${PUNKST_STATIC_CURL_PREFIX} has no ${required_file}. "
        "Run script/build_static_curl.sh --prefix ${PUNKST_STATIC_CURL_PREFIX} first.")
    endif()
  endforeach()
  # Full paths keep the order curl -> ssl -> crypto -> system libraries, which
  # static linking needs.
  add_library(punkst_static_curl INTERFACE)
  target_include_directories(punkst_static_curl INTERFACE
    "${PUNKST_STATIC_CURL_PREFIX}/include")
  target_compile_definitions(punkst_static_curl INTERFACE CURL_STATICLIB)
  target_link_libraries(punkst_static_curl INTERFACE
    "${PUNKST_STATIC_CURL_PREFIX}/lib/libcurl.a"
    "${PUNKST_STATIC_CURL_PREFIX}/lib/libssl.a"
    "${PUNKST_STATIC_CURL_PREFIX}/lib/libcrypto.a"
    ZLIB::ZLIB
    Threads::Threads
    ${CMAKE_DL_LIBS})
  if (APPLE)
    target_link_libraries(punkst_static_curl INTERFACE
      "-framework CoreFoundation" "-framework CoreServices" "-framework SystemConfiguration")
  endif()
  message(STATUS "ENABLE_REMOTE_IO=ON: static libcurl + OpenSSL from ${PUNKST_STATIC_CURL_PREFIX}.")
elseif (ENABLE_REMOTE_IO)
  find_package(CURL REQUIRED)
  message(STATUS "ENABLE_REMOTE_IO=ON: libcurl-backed remote readers enabled.")
else()
  message(STATUS "ENABLE_REMOTE_IO=OFF: building without libcurl-backed remote readers.")
endif()

target_compile_options(${APP_EXE} PRIVATE
  $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O3>
)
target_compile_definitions(${APP_EXE} PRIVATE
  PUNKST_ENABLE_REMOTE_IO=$<BOOL:${ENABLE_REMOTE_IO}>
  PUNKST_ENABLE_IMAGE_OUTPUT=$<BOOL:${ENABLE_IMAGE_OUTPUT}>
  PUNKST_HAVE_CBLAS=${PUNKST_HAVE_CBLAS}
  PUNKST_HAVE_OPENBLAS=${PUNKST_HAVE_OPENBLAS}
  PUNKST_HAVE_FAISS_ANN=${PUNKST_HAVE_FAISS_ANN}
)

# Faster Debug builds
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DFAST_DEBUG_BUILD=ON
option(FAST_DEBUG_BUILD "Enable faster Debug builds (lld/split-dwarf/reduced debug info where available)" OFF)
if (FAST_DEBUG_BUILD AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  # Reduce debug info volume
  target_compile_options(${APP_EXE} PRIVATE $<$<CONFIG:Debug>:-Og -g1>)
  target_compile_options(Clipper2_core PRIVATE $<$<CONFIG:Debug>:-Og -g0>)
  # Split DWARF
  check_cxx_compiler_flag("-gsplit-dwarf" HAS_GSPLIT_DWARF)
  if (HAS_GSPLIT_DWARF)
    target_compile_options(${APP_EXE} PRIVATE $<$<CONFIG:Debug>:-gsplit-dwarf>)
    target_compile_options(Clipper2_core PRIVATE $<$<CONFIG:Debug>:-gsplit-dwarf>)
  endif()
  # Prefer lld for faster links
  find_program(LLD_LINKER ld.lld)
  if (LLD_LINKER)
    target_link_options(${APP_EXE} PRIVATE $<$<CONFIG:Debug>:-fuse-ld=lld>)
  endif()
endif()

option(ENABLE_LTO "Enable link-time optimization (IPO/LTO) in Release" ON)
if (ENABLE_LTO)
  check_ipo_supported(RESULT ipo_ok OUTPUT ipo_msg)
  if (ipo_ok)
    set_property(TARGET ${APP_EXE} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
  else()
    message(WARNING "IPO/LTO not supported: ${ipo_msg}")
  endif()
endif()

option(ENABLE_NATIVE_ARCH "Enable -march=native (not portable across different CPUs)" ON)
if (ENABLE_PORTABLE_BUILD)
  message(STATUS "ENABLE_PORTABLE_BUILD=ON: skipping -march=native, -march=x86-64-v3, and -march=x86-64-v4.")
elseif (ENABLE_NATIVE_ARCH)
  check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
  if (HAS_MARCH_NATIVE)
    target_compile_options(${APP_EXE} PRIVATE -march=native)
    message(STATUS "Enabled -march=native (build is NOT portable across CPUs).")
  else()
    message(WARNING "Compiler does not support -march=native; ignoring.")
  endif()
endif()

if (ENABLE_PORTABLE_BUILD)
  # handled above
elseif (ENABLE_X86_64_V3)
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
    check_cxx_compiler_flag("-march=x86-64-v3" HAS_X86_64_V3)
    if (HAS_X86_64_V3)
      target_compile_options(${APP_EXE} PRIVATE -march=x86-64-v3)
      message(STATUS "Enabled -march=x86-64-v3 (requires compatible CPU at runtime).")
    else()
      message(FATAL_ERROR "Compiler does not support the requested -march=x86-64-v3.")
    endif()
  else()
    message(STATUS "Non-x86 processor (${CMAKE_SYSTEM_PROCESSOR}); not enabling x86-64-v3.")
  endif()
elseif (ENABLE_X86_64_V4)
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
    check_cxx_compiler_flag("-march=x86-64-v4" HAS_X86_64_V4)
    if (HAS_X86_64_V4)
      target_compile_options(${APP_EXE} PRIVATE -march=x86-64-v4)
      message(STATUS "Enabled -march=x86-64-v4 (requires compatible AVX-512 CPU at runtime).")
    else()
      message(FATAL_ERROR "Compiler does not support the requested -march=x86-64-v4.")
    endif()
  else()
    message(STATUS "Non-x86 processor (${CMAKE_SYSTEM_PROCESSOR}); not enabling x86-64-v4.")
  endif()
endif()

option(PUNKST_USE_ORIGIN_RPATH "Use an executable rpath relative to the punkst binary for bundled release tarballs" OFF)
if (PUNKST_USE_ORIGIN_RPATH)
  set_target_properties(${APP_EXE} PROPERTIES
    BUILD_RPATH "\$ORIGIN/../lib"
    INSTALL_RPATH "\$ORIGIN/../lib"
  )
endif()

target_link_libraries(${APP_EXE} PRIVATE
    Eigen3::Eigen
    Clipper2_core
    TBB::tbb
    Threads::Threads
    ZLIB::ZLIB
    BZip2::BZip2
    ${LibLZMA_LIBRARIES}
    $<$<CXX_COMPILER_ID:GNU>:stdc++fs>
    $<$<CXX_COMPILER_ID:IntelLLVM>:stdc++fs>
)

if (PUNKST_HAVE_FAISS_ANN)
  target_link_libraries(${APP_EXE} PRIVATE
    punkst_faiss_ann ${PUNKST_FAISS_TARGET})
endif()

if (PUNKST_HAVE_CBLAS)
  target_link_libraries(${APP_EXE} PRIVATE ${BLAS_LIBRARIES})
endif()

if (ENABLE_IMAGE_OUTPUT)
  target_link_libraries(${APP_EXE} PRIVATE PNG::PNG)
endif()

if (ENABLE_REMOTE_IO AND PUNKST_STATIC_CURL_PREFIX)
  target_link_libraries(${APP_EXE} PRIVATE punkst_static_curl)
elseif (ENABLE_REMOTE_IO)
  target_link_libraries(${APP_EXE} PRIVATE CURL::libcurl)
endif()


install(TARGETS ${APP_EXE} RUNTIME DESTINATION bin)
