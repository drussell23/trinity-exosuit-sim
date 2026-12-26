# ExosuitWorkspace.cmake -- warn loudly when the source tree sits in a folder a
# cloud service syncs (iCloud Drive, OneDrive, Dropbox). Building there makes the
# sync client churn through every object file and can stall or corrupt .git.
# The detection lives once, in scripts/workspace_guard.py; this only calls it.
include_guard(GLOBAL)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${EXOSUIT_REPO_ROOT}/scripts/workspace_guard.py" "${EXOSUIT_REPO_ROOT}"
        RESULT_VARIABLE _exosuit_guard_rc
        OUTPUT_VARIABLE _exosuit_guard_out
        ERROR_VARIABLE  _exosuit_guard_out)
    if(NOT _exosuit_guard_rc EQUAL 0)
        message(WARNING "${_exosuit_guard_out}")
    endif()
else()
    message(WARNING "Python 3 not found: cannot check whether this tree is in a cloud-synced folder")
endif()
