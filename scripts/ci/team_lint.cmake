# Loaded only by Team CI via CMAKE_PROJECT_VSAG_INCLUDE. Wait for the archive
# (including generated headers), then let Ninja overlap lint with final links.
add_custom_target (team_lint ALL
    COMMAND bash scripts/ci/team_lint.sh
    COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_BINARY_DIR}/team-lint.ok"
    DEPENDS "$<TARGET_FILE:vsag_static>"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Lint changed sources"
    VERBATIM)
