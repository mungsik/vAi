# Built explicitly with --target qwen38-conv-test.
add_executable(qwen38-conv-test EXCLUDE_FROM_ALL tests/runner.cpp)
add_dependencies(qwen38-conv-test experimental-qwen38-shaders)

# Use the active Python environment, just like the reference tests.
add_custom_target(check-qwen38-conv
    COMMAND ${CMAKE_COMMAND} -E env
        "QWEN38_CONV_TEST=$<TARGET_FILE:qwen38-conv-test>"
        "OMP_NUM_THREADS=2"
        "PYTHONDONTWRITEBYTECODE=1"
        python3 -m pytest -qs -p no:cacheprovider "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    DEPENDS qwen38-conv-test
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    VERBATIM
)
