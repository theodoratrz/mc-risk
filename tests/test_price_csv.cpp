// Price CSV reading, and the committed FX example: snapshot -> calibration -> job.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include "mcr/price_csv.hpp"
#include "mcr/returns.hpp"
#include "mcr/risk_io.hpp"

TEST(PriceCsv, ReadsHeaderRowsAndSkipsComments) {
  std::istringstream in(
      "# a comment\n"
      "date,A,B\n"
      "2024-01-02,1.5,200\r\n"
      "# another\n"
      "\n"
      "2024-01-03,1.25,0x1p+7\n");
  const auto t = mcr::read_price_csv(in);
  ASSERT_EQ(t.names, (std::vector<std::string>{"A", "B"}));
  ASSERT_EQ(t.dates, (std::vector<std::string>{"2024-01-02", "2024-01-03"}));
  EXPECT_EQ(t.prices(0, 0), 1.5);
  EXPECT_EQ(t.prices(0, 1), 200.0);
  EXPECT_EQ(t.prices(1, 0), 1.25);
  EXPECT_EQ(t.prices(1, 1), 128.0);
}

TEST(PriceCsv, RejectsMalformedInput) {
  const char* bad[] = {
      "",                                // no header
      "A,B\n1,2\n",                      // header must start with date
      "date,A,B\n2024-01-02,1\n",        // too few cells
      "date,A\n2024-01-02,1,2\n",        // too many
      "date,A\n2024-01-02,ND\n",         // not a number
      "date,A\n2024-01-02,\n",           // empty
      "date,A\n2024-01-02,1.5x\n",       // trailing junk
  };
  for (const char* text : bad) {
    std::istringstream in(text);
    EXPECT_THROW((void)mcr::read_price_csv(in), std::invalid_argument) << text;
  }
}

TEST(FxExample, CommittedJobIsTheCalibrationOfTheCommittedSnapshot) {
  std::ifstream csv(MCR_SOURCE_DIR "/data/fx/h10_daily_2021-12-01_2026-11-30.csv");
  ASSERT_TRUE(csv) << "snapshot missing";
  auto t = mcr::read_price_csv(csv);
  ASSERT_EQ(t.names, (std::vector<std::string>{"EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "SEK"}));
  ASSERT_EQ(t.dates.size(), 1249u);
  for (std::size_t j : {2u, 3u, 4u, 6u})  // quoted per USD
    for (std::size_t i = 0; i < t.dates.size(); ++i) t.prices(i, j) = 1.0 / t.prices(i, j);
  const auto cal = mcr::calibrate_gbm(t.prices, 252.0);

  std::ifstream jf(MCR_SOURCE_DIR "/examples/fx-book.job");
  ASSERT_TRUE(jf) << "examples/fx-book.job missing";
  const auto job = mcr::read_job(jf);
  ASSERT_EQ(job.assets.size(), 7u);
  // The calibration uses libm's log, which may differ by an ulp between
  // platforms, so compare to a relative 1e-12 rather than bit for bit.
  for (std::size_t i = 0; i < 7; ++i) {
    EXPECT_EQ(job.assets[i].spot, cal.assets[i].spot) << i;
    EXPECT_EQ(job.assets[i].drift, 0.0) << i;
    EXPECT_NEAR(job.assets[i].vol, cal.assets[i].vol, 1e-12 * cal.assets[i].vol) << i;
    EXPECT_NEAR(job.positions[i], 1e6 / cal.assets[i].spot, 1e-9) << i;
    for (std::size_t j = 0; j < 7; ++j)
      EXPECT_NEAR(job.correlation[i][j], cal.correlation(i, j), 1e-12) << i << "," << j;
  }
  EXPECT_NO_THROW((void)job.model());
}
