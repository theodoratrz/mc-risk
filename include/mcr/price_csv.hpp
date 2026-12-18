#pragma once
// A price history as CSV: lines starting with '#' are comments, the first
// other line is the header "date,NAME,NAME,...", then one row per date with a
// number per column. Dates are kept as text, in file order.

#include <cstdlib>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/linalg.hpp"

namespace mcr {

struct PriceTable {
  std::vector<std::string> names;  // one per column after the date
  std::vector<std::string> dates;  // one per row
  Matrix prices;                   // dates x names
};

namespace detail {

inline std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::string cell;
  for (char c : line) {
    if (c == ',') {
      out.push_back(cell);
      cell.clear();
    } else if (c != '\r') {
      cell += c;
    }
  }
  out.push_back(cell);
  return out;
}

}  // namespace detail

// Throws std::invalid_argument on a missing header, a row with the wrong number
// of cells, or a cell that is not a whole number (for example "ND").
[[nodiscard]] inline PriceTable read_price_csv(std::istream& in) {
  PriceTable t{{}, {}, Matrix(0, 0)};
  std::vector<double> values;
  std::string line;
  bool header = false;
  std::size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#' || line == "\r") continue;
    auto cells = detail::split_csv_line(line);
    if (!header) {
      if (cells.size() < 2 || cells[0] != "date")
        throw std::invalid_argument("read_price_csv: the header must be date,NAME,...");
      t.names.assign(cells.begin() + 1, cells.end());
      header = true;
      continue;
    }
    if (cells.size() != t.names.size() + 1)
      throw std::invalid_argument("read_price_csv: line " + std::to_string(line_no) + " has " +
                                  std::to_string(cells.size()) + " cells, expected " +
                                  std::to_string(t.names.size() + 1));
    t.dates.push_back(cells[0]);
    for (std::size_t j = 1; j < cells.size(); ++j) {
      const char* s = cells[j].c_str();
      char* end = nullptr;
      const double v = std::strtod(s, &end);
      if (cells[j].empty() || *end != '\0')
        throw std::invalid_argument("read_price_csv: line " + std::to_string(line_no) +
                                    ": '" + cells[j] + "' is not a number");
      values.push_back(v);
    }
  }
  if (!header) throw std::invalid_argument("read_price_csv: no header line");
  t.prices = Matrix(t.dates.size(), t.names.size());
  for (std::size_t i = 0; i < t.dates.size(); ++i)
    for (std::size_t j = 0; j < t.names.size(); ++j) t.prices(i, j) = values[i * t.names.size() + j];
  return t;
}

}  // namespace mcr
