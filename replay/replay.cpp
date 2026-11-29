// Event-time replay: rebuilds each 5-minute contract's Polymarket "Up" order book
// and the Coinbase BTC-USD tape, and writes one feature row per contract per second.
//
// Every row at second t uses only events stamped strictly before window_start + t.
// That is the whole leakage rule; tests/test_pipeline.py checks it by deleting every
// event at or after a cutoff and requiring identical features up to that cutoff.
//
// Usage: replay <contracts.csv> <poly_events.csv | -> <cb_trades.csv> <out.csv> [last_second]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

#include "orderbook.hpp"

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

struct Contract {
    int64_t window_start_s;
    std::string up_token;
    int outcome_up;
};

struct PolyEvent {
    int64_t ts_ms;
    int64_t seq;
    std::string token;
    char kind;  // R = snapshot reset, L = level update, T = trade print
    char side;  // B = bid, A = ask (L rows only)
    double price;
    double size;
};

struct CbTrade {
    int64_t ts_ms;
    double price;
    double size;
    int taker_sign;  // +1 taker bought, -1 taker sold
};

struct Sample {
    int64_t ts_ms;    // features use events with ts < ts_ms
    size_t contract;  // index into contracts
    int t;            // seconds since window start; 0 = anchor row, not written
};

std::vector<std::string> split(const std::string& line) {
    // Keeps empty fields, including a trailing one ("a,,b," -> 4 cells).
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t comma = line.find(',', start);
        out.push_back(line.substr(start, comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (!out.empty() && !out.back().empty() && out.back().back() == '\r') out.back().pop_back();
    return out;
}

std::ifstream open_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }
    std::string header;
    std::getline(in, header);
    return in;
}

std::vector<Contract> read_contracts(const std::string& path) {
    auto in = open_csv(path);
    std::vector<Contract> out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        auto c = split(line);
        out.push_back({std::stoll(c[0]), c[1], std::stoi(c[2])});
    }
    return out;
}

PolyEvent parse_poly(const std::string& line) {
    auto c = split(line);
    return {std::stoll(c[0]), std::stoll(c[1]), c[2], c[3][0], c[4].empty() ? '-' : c[4][0],
            c[5].empty() ? 0.0 : std::stod(c[5]), c[6].empty() ? 0.0 : std::stod(c[6])};
}

// Streams Polymarket events in (timestamp, seq) order without loading a day into memory.
// The file is in arrival order, which can trail exchange timestamps by a little; a reorder
// buffer holds everything read up to kSlackMs past the current sample time. Any event that
// still arrives after a later one was already applied is counted and reported.
class PolyStream {
public:
    explicit PolyStream(std::istream& in) : in_(in) {
        std::string header;
        std::getline(in_, header);
    }

    // Moves every event with ts < until_ms into `out`, in time order.
    template <class F>
    void drain_before(int64_t until_ms, F&& apply) {
        while (!eof_ && max_read_ts_ < until_ms + kSlackMs) {
            std::string line;
            if (!std::getline(in_, line)) {
                eof_ = true;
                break;
            }
            if (line.empty()) continue;
            PolyEvent e = parse_poly(line);
            ++read_;
            if (e.ts_ms < last_applied_ts_) ++late_;
            max_read_ts_ = std::max(max_read_ts_, e.ts_ms);
            heap_.push(std::move(e));
        }
        while (!heap_.empty() && heap_.top().ts_ms < until_ms) {
            last_applied_ts_ = heap_.top().ts_ms;
            apply(heap_.top());
            heap_.pop();
        }
    }

    size_t read() const { return read_; }
    size_t late() const { return late_; }

private:
    struct Later {
        bool operator()(const PolyEvent& a, const PolyEvent& b) const {
            return a.ts_ms != b.ts_ms ? a.ts_ms > b.ts_ms : a.seq > b.seq;
        }
    };
    static constexpr int64_t kSlackMs = 30000;
    std::istream& in_;
    std::priority_queue<PolyEvent, std::vector<PolyEvent>, Later> heap_;
    int64_t max_read_ts_ = std::numeric_limits<int64_t>::min() / 2;
    int64_t last_applied_ts_ = std::numeric_limits<int64_t>::min();
    bool eof_ = false;
    size_t read_ = 0, late_ = 0;
};

std::vector<CbTrade> read_cb(const std::string& path) {
    auto in = open_csv(path);
    std::vector<CbTrade> out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        auto c = split(line);
        out.push_back({std::stoll(c[0]), std::stod(c[1]), std::stod(c[2]), std::stoi(c[3])});
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const CbTrade& a, const CbTrade& b) { return a.ts_ms < b.ts_ms; });
    return out;
}

// Coinbase tape kept for the last 60 seconds, plus the last price before that window.
class Tape {
public:
    void add(const CbTrade& tr) {
        recent_.push_back(tr);
        last_price_ = tr.price;
    }

    void expire(int64_t now_ms) {
        while (!recent_.empty() && recent_.front().ts_ms < now_ms - kKeepMs) {
            older_price_ = recent_.front().price;
            recent_.pop_front();
        }
    }

    double last_price() const { return last_price_; }

    // Last trade price strictly before at_ms (at_ms must lie inside the kept window).
    double price_before(int64_t at_ms) const {
        double p = older_price_;
        for (const auto& tr : recent_) {
            if (tr.ts_ms >= at_ms) break;
            p = tr.price;
        }
        return p;
    }

    double signed_volume(int64_t from_ms) const {
        double v = 0.0;
        for (const auto& tr : recent_)
            if (tr.ts_ms >= from_ms) v += tr.taker_sign * tr.size;
        return v;
    }

    int count(int64_t from_ms) const {
        int n = 0;
        for (const auto& tr : recent_)
            if (tr.ts_ms >= from_ms) ++n;
        return n;
    }

    // Realised volatility of 1-second log returns over the last 60 seconds, in bp.
    double realised_vol_bp(int64_t now_ms) const {
        // One pass: last price before each of the 61 one-second marks now-60s ... now.
        double grid[61];
        double p = older_price_;
        auto it = recent_.begin();
        for (int k = 0; k <= 60; ++k) {
            const int64_t mark = now_ms - (60 - k) * 1000;
            while (it != recent_.end() && it->ts_ms < mark) p = (it++)->price;
            grid[k] = p;
        }
        double sum_sq = 0.0;
        int used = 0;
        for (int k = 1; k <= 60; ++k) {
            if (grid[k - 1] > 0 && grid[k] > 0) {
                double r = std::log(grid[k] / grid[k - 1]);
                sum_sq += r * r;
                ++used;
            }
        }
        return used == 0 ? NaN : std::sqrt(sum_sq) * 1e4;
    }

private:
    static constexpr int64_t kKeepMs = 61000;
    std::deque<CbTrade> recent_;
    double last_price_ = NaN;
    double older_price_ = NaN;
};

double log_bp(double now, double then) {
    if (!(now > 0) || !(then > 0)) return NaN;
    return std::log(now / then) * 1e4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: replay contracts.csv poly_events.csv cb_trades.csv out.csv [last_second]\n";
        return 2;
    }
    const int last_second = argc > 5 ? std::stoi(argv[5]) : 240;

    auto contracts = read_contracts(argv[1]);
    std::ifstream poly_file;
    const std::string poly_path = argv[2];  // "-" reads standard input (e.g. from gzip -dc)
    if (poly_path != "-") {
        poly_file.open(poly_path);
        if (!poly_file) {
            std::cerr << "cannot open " << poly_path << "\n";
            return 1;
        }
    }
    PolyStream poly(poly_path == "-" ? std::cin : poly_file);
    auto cb = read_cb(argv[3]);

    std::vector<Sample> samples;
    samples.reserve(contracts.size() * (last_second + 1));
    for (size_t i = 0; i < contracts.size(); ++i)
        for (int t = 0; t <= last_second; ++t)
            samples.push_back({(contracts[i].window_start_s + t) * 1000, i, t});
    std::stable_sort(samples.begin(), samples.end(),
                     [](const Sample& a, const Sample& b) { return a.ts_ms < b.ts_ms; });

    std::unordered_map<std::string, OrderBook> books;
    std::unordered_map<std::string, std::deque<int64_t>> token_trades;
    std::vector<double> start_price(contracts.size(), NaN);
    Tape tape;

    std::ofstream out(argv[4]);
    out << "window_start_s,t,outcome_up,poly_bid,poly_ask,poly_mid,poly_spread,"
           "poly_bid_size,poly_ask_size,poly_imbalance,poly_trades_10s,"
           "cb_ret_bp,cb_ret_10s_bp,cb_flow_10s,cb_flow_60s,cb_trades_10s,cb_rv_60s_bp\n";
    out.precision(10);

    size_t ic = 0;
    for (const auto& s : samples) {
        // Apply every event strictly before the sample time, in time order.
        poly.drain_before(s.ts_ms, [&](const PolyEvent& e) {
            if (e.kind == 'R') {
                books[e.token].reset();
            } else if (e.kind == 'L') {
                books[e.token].set_level(e.side == 'B', e.price, e.size);
            } else if (e.kind == 'T') {
                token_trades[e.token].push_back(e.ts_ms);
            }
        });
        while (ic < cb.size() && cb[ic].ts_ms < s.ts_ms) tape.add(cb[ic++]);
        tape.expire(s.ts_ms);

        const auto& c = contracts[s.contract];
        if (s.t == 0) {
            start_price[s.contract] = tape.last_price();
            continue;
        }

        double bid = NaN, ask = NaN, mid = NaN, spread = NaN, bsz = NaN, asz = NaN, imb = NaN;
        auto it = books.find(c.up_token);
        if (it != books.end()) {
            const auto& b = it->second;
            if (b.has_bid()) bid = b.best_bid(), bsz = b.best_bid_size();
            if (b.has_ask()) ask = b.best_ask(), asz = b.best_ask_size();
            if (b.two_sided()) {
                mid = 0.5 * (bid + ask);
                spread = ask - bid;
                imb = (bsz - asz) / (bsz + asz);
            }
        }
        auto& tt = token_trades[c.up_token];
        while (!tt.empty() && tt.front() < s.ts_ms - 10000) tt.pop_front();

        out << c.window_start_s << ',' << s.t << ',' << c.outcome_up << ',' << bid << ',' << ask
            << ',' << mid << ',' << spread << ',' << bsz << ',' << asz << ',' << imb << ','
            << tt.size() << ',' << log_bp(tape.last_price(), start_price[s.contract]) << ','
            << log_bp(tape.last_price(), tape.price_before(s.ts_ms - 10000)) << ','
            << tape.signed_volume(s.ts_ms - 10000) << ',' << tape.signed_volume(s.ts_ms - 60000)
            << ',' << tape.count(s.ts_ms - 10000) << ',' << tape.realised_vol_bp(s.ts_ms) << '\n';
    }
    std::cerr << "replayed " << poly.read() << " Polymarket events and " << cb.size()
              << " Coinbase trades into " << contracts.size() << " contracts; "
              << poly.late() << " events arrived too late to apply in order\n";
    return 0;
}
