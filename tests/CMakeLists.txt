add_executable(umb_tests
  main.cpp
  test_affinity.cpp
  test_cli.cpp
  test_json_lite.cpp
  test_kv_experiment.cpp
  test_kv_model.cpp
  test_kv_sweep.cpp
  test_kv_ops.cpp
  test_metadata_consistency.cpp
  test_parallel_reps.cpp
  test_contention.cpp
  test_config.cpp
  test_cpu_workloads.cpp
  test_runner_smoke.cpp
  test_serialize.cpp
  test_stats.cpp
  test_sweep.cpp
  test_workload.cpp
)
target_include_directories(umb_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                       ${CMAKE_CURRENT_SOURCE_DIR}/../src
                                       ${CMAKE_CURRENT_SOURCE_DIR}/../src/kv)
target_link_libraries(umb_tests PRIVATE umembench_core)

add_test(NAME umb_tests COMMAND umb_tests)
# A hung worker thread must fail the suite, not block CI forever.
set_tests_properties(umb_tests PROPERTIES TIMEOUT 300)

# ---------------------------------------------------------------------------
# Analysis pipeline (pandas + matplotlib). Only registered when both the
# interpreter and the scientific stack are available; the pipeline is never a
# hard requirement of the C++ build.
# ---------------------------------------------------------------------------
# The CMake-found interpreter may differ from the one that has pandas (e.g. a
# system python vs a user install), so the interpreter is overridable.
set(UMB_ANALYSIS_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH
    "Python interpreter used for the analysis-pipeline test")
find_package(Python3 COMPONENTS Interpreter QUIET)
if(UMB_ANALYSIS_PYTHON AND EXISTS "${UMB_ANALYSIS_PYTHON}")
  execute_process(COMMAND ${UMB_ANALYSIS_PYTHON} -c "import pandas, matplotlib, numpy"
                  RESULT_VARIABLE UMB_ANALYSIS_DEPS
                  OUTPUT_QUIET ERROR_QUIET)
  if(UMB_ANALYSIS_DEPS EQUAL 0)
    add_test(NAME umb_analysis_pipeline
             COMMAND ${UMB_ANALYSIS_PYTHON}
                     ${CMAKE_SOURCE_DIR}/analysis/tests/run_pipeline_check.py
                     ${CMAKE_SOURCE_DIR}
                     ${CMAKE_CURRENT_BINARY_DIR}/analysis-report)
    set_tests_properties(umb_analysis_pipeline PROPERTIES TIMEOUT 600
                         ENVIRONMENT "MPLBACKEND=Agg")
    # M7: the paper pipeline (Modeled NMC tables, four IEEE-width figures, dataset audit)
    # runs end-to-end on a labelled synthetic fixture, so a broken figure fails CI.
    add_test(NAME umb_paper_pipeline
             COMMAND ${UMB_ANALYSIS_PYTHON}
                     ${CMAKE_SOURCE_DIR}/analysis/tests/run_paper_check.py
                     ${CMAKE_SOURCE_DIR}
                     ${CMAKE_CURRENT_BINARY_DIR}/paper-check)
    set_tests_properties(umb_paper_pipeline PROPERTIES TIMEOUT 600
                         ENVIRONMENT "MPLBACKEND=Agg")
  else()
    message(STATUS "Analysis pipeline tests: skipped (${UMB_ANALYSIS_PYTHON} cannot import "
                   "pandas/matplotlib/numpy; override with -DUMB_ANALYSIS_PYTHON=... )")
  endif()
endif()
