# The real-data example end to end, offline: calibrate the committed FX snapshot
# into a job and run it with mcr_risk. (test_price_csv.cpp compares the
# calibration with the committed examples/fx-book.job.)
#   cmake -DCALIBRATE=... -DRISK=... -DSRC=... -DOUT=... -P fx_example.cmake
execute_process(
  COMMAND "${CALIBRATE}" "${SRC}/data/fx/h10_daily_2021-12-01_2026-11-30.csv"
          --per-usd JPY,CHF,CAD,SEK --job "${OUT}/fx-book.job" --paths 200000
  RESULT_VARIABLE rc OUTPUT_VARIABLE report)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "mcr_calibrate failed (${rc})")
endif()
foreach(text "Jarque-Bera" "historical simulation" "Wrote")
  string(FIND "${report}" "${text}" at)
  if(at EQUAL -1)
    message(FATAL_ERROR "calibration report lacks '${text}'")
  endif()
endforeach()
execute_process(COMMAND "${RISK}" single "${OUT}/fx-book.job" RESULT_VARIABLE rc
                OUTPUT_VARIABLE out)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "mcr_risk single failed on the calibrated job (${rc})")
endif()
string(FIND "${out}" "tail 0.999" at)
if(at EQUAL -1)
  message(FATAL_ERROR "mcr_risk printed no 99.9% tail")
endif()
