// Order-book invariants: snapshots replace, zero size removes, best levels sort correctly.
#include <cassert>
#include <iostream>

#include "orderbook.hpp"

int main() {
    OrderBook b;
    b.set_level(true, 0.40, 100);
    b.set_level(true, 0.45, 50);
    b.set_level(false, 0.55, 30);
    b.set_level(false, 0.50, 20);
    assert(b.best_bid() == 0.45 && b.best_bid_size() == 50);
    assert(b.best_ask() == 0.50 && b.best_ask_size() == 20);
    assert(b.two_sided());

    b.set_level(true, 0.45, 0);  // level removed
    assert(b.best_bid() == 0.40);
    b.set_level(true, 0.40, 75);  // total size replaced, not added
    assert(b.best_bid_size() == 75);

    b.set_level(true, 0.60, 10);  // crossed book has no usable midpoint
    assert(!b.two_sided());

    b.reset();
    assert(!b.has_bid() && !b.has_ask() && !b.two_sided());
    std::cout << "orderbook tests passed\n";
    return 0;
}
