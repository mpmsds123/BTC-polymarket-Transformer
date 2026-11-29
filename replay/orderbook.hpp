// Level-2 order book for one Polymarket outcome token.
// Prices are probabilities in [0, 1]; each level holds the total resting size.
#pragma once

#include <functional>
#include <map>

class OrderBook {
public:
    // A full snapshot replaces both sides.
    void reset() {
        bids_.clear();
        asks_.clear();
    }

    // Set the total size at one price level; size <= 0 removes the level.
    void set_level(bool is_bid, double price, double size) {
        if (is_bid) {
            apply(bids_, price, size);
        } else {
            apply(asks_, price, size);
        }
    }

    bool has_bid() const { return !bids_.empty(); }
    bool has_ask() const { return !asks_.empty(); }
    double best_bid() const { return bids_.begin()->first; }
    double best_ask() const { return asks_.begin()->first; }
    double best_bid_size() const { return bids_.begin()->second; }
    double best_ask_size() const { return asks_.begin()->second; }

    // A one-sided or crossed book has no usable midpoint.
    bool two_sided() const { return has_bid() && has_ask() && best_bid() < best_ask(); }

private:
    template <class Side>
    static void apply(Side& side, double price, double size) {
        if (size <= 0.0) {
            side.erase(price);
        } else {
            side[price] = size;
        }
    }

    std::map<double, double, std::greater<double>> bids_;  // highest first
    std::map<double, double> asks_;                         // lowest first
};
