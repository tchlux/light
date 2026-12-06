add_library(light_protocol INTERFACE)
target_include_directories(light_protocol INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/vendor/nlohmann")

add_library(light_http STATIC vendor/cpp-httplib/httplib.cpp)
target_include_directories(light_http PUBLIC vendor/cpp-httplib)
target_link_libraries(light_http PUBLIC light_protocol)

add_library(light_telemetry STATIC src/light_telemetry.cpp)
target_link_libraries(light_telemetry PUBLIC light_protocol)

if(WIN32)
  target_link_libraries(light_http PUBLIC ws2_32)
  add_executable(light_manager WIN32 src/light_manager.cpp)
  target_link_libraries(light_manager PRIVATE light_http winhttp psapi shell32 user32 advapi32 dxgi pdh)
  add_executable(light_crash_monitor src/light_crash_monitor.cpp)
  target_link_libraries(light_crash_monitor PRIVATE light_protocol dbghelp psapi winhttp)
endif()

if(BUILD_TESTING)
  set(protocol_tests serial_gate telemetry_writer)
  if(WIN32)
    list(APPEND protocol_tests manager_lifecycle manager_request_id game_detector)
    add_executable(manager_fake_game tests/manager_fake_game.cpp)
    add_executable(crash_probe tests/crash_probe.cpp)
  endif()
  foreach(test IN LISTS protocol_tests)
    add_executable(test_${test} tests/test_${test}.cpp)
    target_link_libraries(test_${test} PRIVATE light_telemetry)
    light_enable_test_assertions(test_${test})
    add_test(NAME ${test} COMMAND test_${test})
  endforeach()
  if(WIN32)
    target_link_libraries(test_game_detector PRIVATE advapi32)
  endif()
  if(Python3_Interpreter_FOUND)
    add_test(NAME tool_loop COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tool_loop.py")
    if(WIN32)
      add_test(NAME public_routes COMMAND "${CMAKE_COMMAND}" -E env
        "LIGHT_TEST_MANAGER=$<TARGET_FILE:light_manager>" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_public_routes.py")
    endif()
  endif()
endif()
