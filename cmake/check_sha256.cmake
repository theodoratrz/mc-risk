# cmake -DFILE=path -DEXPECTED=hex -P check_sha256.cmake
# Fails unless FILE's SHA-256 is EXPECTED: the committed data snapshot is the
# reproducible source, so any change to it must be deliberate.
file(SHA256 "${FILE}" actual)
if(NOT actual STREQUAL EXPECTED)
  message(FATAL_ERROR "${FILE}: SHA-256 ${actual}, expected ${EXPECTED}")
endif()
message(STATUS "${FILE}: SHA-256 ok")
