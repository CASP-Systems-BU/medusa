#include <algorithm>

#include "cdough.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);
    // The party's unique id
    auto pID = engine.getPartyID();

#ifndef MPC_PROTOCOL_SPDZ_2K_NPC
    // **************************************** //
    //             Test swapping                //
    // **************************************** //

    // Input plaintext data for testing secure comparison
    cdough::Vector<int> data_a = {111, -14, 0, -156, INT_MAX, 18};
    cdough::Vector<int> data_b = {98, -4, 0, 2847, INT_MIN, -4491};
    // Input bits to test secure swapping (1 means that the respective elements in data_a and data_b
    // will be swapped)
    cdough::Vector<int> bits = {0, 1, 1, 1, 1, 0};

    // Secret-share original vectors using boolean sharing
    BSharedVector<int> v1 = engine.secret_share_b(data_a, 0);
    BSharedVector<int> v2 = engine.secret_share_b(data_b, 0);
    // Secret-share original bits using boolean sharing
    BSharedVector<int> vb = engine.secret_share_b(bits, 0);

    single_cout_nonl("Swapping... ");

    // Apply elementwise Secure swap according to the given bits
    cdough::operators::swap(v1, v2, vb);
    // Compare swapped vectors with ground truth
    auto v1_open = v1.open();
    auto v2_open = v2.open();
    assert(v1_open.same_as({111, -4, 0, 2847, INT_MIN, 18}) &&
           v2_open.same_as({98, -14, 0, -156, INT_MAX, -4491}));

    single_cout("OK");

    // **************************************** //
    //                Test sort                 //
    // **************************************** //

    // Input plaintext data for testing secure sort
    cdough::Vector<int> unordered = {0, 5, 4, 7, -1, -2, 8, 1};

    // Secret-share original vector using boolean sharing
    BSharedVector<int> v = engine.secret_share_b(unordered, 0);

    single_cout_nonl("Sort asc... ");

    // Sort vector in ASC order
    cdough::operators::bitonic_sort(v);
    // Compare sorted vector with ground truth
    auto asc_open = v.open();
    assert(asc_open.same_as({-2, -1, 0, 1, 4, 5, 7, 8}));

    single_cout("OK");

    single_cout_nonl("Sort desc... ");

    // Sort vector in DESC order
    cdough::operators::bitonic_sort(v, SortOrder::DESC);
    // Compare sorted vector with ground truth
    auto desc_open = v.open();
    assert(desc_open.same_as({8, 7, 5, 4, 1, 0, -1, -2}));

    single_cout("OK");

    single_cout_nonl("Sort with INT_MAX / 2... ");
    {
        cdough::Vector<int> x = {0, INT_MAX / 2, -1, 42, 87, 100, -444, -13};
        BSharedVector<int> v = engine.secret_share_b(x, 0);

        cdough::operators::bitonic_sort(v);
        auto open = v.open();
        assert(std::is_sorted(std::begin(open), std::end(open)));
    }
    single_cout("OK");

    single_cout_nonl("Sort with INT_MAX / 2 + 1... ");
    {
        cdough::Vector<int> x = {0, INT_MAX / 2 + 1, -1, 42, 87, 100, -444, -13};
        BSharedVector<int> v = engine.secret_share_b(x, 0);

        cdough::operators::bitonic_sort(v);
        auto open = v.open();

        assert(std::is_sorted(std::begin(open), std::end(open)));
    }
    single_cout("OK");

    // **************************************** //
    //             Test table sort              //
    // **************************************** //

    // // // WARNING // // //
    // These tests are pretty unreliable, because they rely on the order of
    // columns being returned by the table library. This is dependent on the
    // iterator order of the map, which should be consistent but may be
    // arbitrary. This is only a temporary solution until we implement a
    // plaintext table type.

    std::vector<cdough::Vector<int>> columns = {{111, 111, 0, 111, INT_MAX, 5, 5, 5},
                                                {-14, -4, 0, -14, INT_MIN, 13, 20, 13},
                                                {INT_MIN, 0, 6423, -11233, INT_MIN, 7, 7, 7}};

    // Sort on a single column
    single_cout_nonl("Table sort on one column...");
    {
        auto expected = (columns[0] * columns[1] * columns[2]);
        expected.prefix_sum();

        EncodedTable<int> t = engine.secret_share_table(columns, {"[A]", "[B]", "[C]"});
        t.sort({"[A]"}, ASC, cdough::SortingProtocol::NETWORK);
        auto open = t.open_with_schema();

        auto col_a = t.get_column(open, "[A]");
        auto col_b = t.get_column(open, "[B]");
        auto col_c = t.get_column(open, "[C]");

        assert(std::is_sorted(std::begin(col_a), std::end(col_a)));

        auto got_dot_prod = (col_a * col_b * col_c);
        got_dot_prod.prefix_sum();

        assert(got_dot_prod.back() == expected.back());
    }
    single_cout("OK");

    single_cout_nonl("Table sort DESC on one column...");
    {
        auto expected = (columns[0] * columns[1] * columns[2]);
        expected.prefix_sum();

        EncodedTable<int> t = engine.secret_share_table(columns, {"[A]", "[B]", "[C]"});
        t.sort({"[A]"}, DESC, cdough::SortingProtocol::NETWORK);
        auto open = t.open_with_schema();

        auto col_a = t.get_column(open, "[A]");
        auto col_b = t.get_column(open, "[B]");
        auto col_c = t.get_column(open, "[C]");

        auto got_dot_prod = (col_a * col_b * col_c);
        got_dot_prod.prefix_sum();

        assert(got_dot_prod.back() == expected.back());

        col_a.reverse();

        assert(std::is_sorted(std::begin(col_a), std::end(col_a)));
    }
    single_cout("OK");

    // Input plaintext table to test secure sort on multiple columns:
    //
    // | col1   |   col2    |   col3 |
    // -------------------------------
    // 111      | -14       | INT_MIN
    // 111      | -4        | 0
    // 0        | 0         | 6423
    // 111      | -14       | -11233
    // INT_MAX  | INT_MIN   | INT_MIN
    // 5        | 13        | 7
    // 5        | 13        | 7
    // 5        | 13        | 7
    single_cout_nonl("Table sort on multiple columns... ");
    EncodedTable<int> t = engine.secret_share_table(columns, {"[col_1]", "[col_2]", "[col_3]"});

    // Sort table on all columns in DESC->ASC->DESC order
    t.sort({{"[col_1]", DESC}, {"[col_2]", ASC}, {"[col_3]", DESC}},
           cdough::SortingProtocol::NETWORK);

    // Compare sorted table with ground truth:
    //
    // | col1   |   col2    |   col3 |
    // -------------------------------
    // INT_MAX  | INT_MIN   | INT_MIN
    // 111      | -14       | -11233
    // 111      | -14       | INT_MIN
    // 111      | -4        | 0
    // 5        | 13        | 7
    // 5        | 13        | 7
    // 5        | 13        | 7
    // 0        | 0         | 6423
    DataTable<int> truth = {{INT_MAX, 111, 111, 111, 5, 5, 5, 0},
                            {INT_MIN, -14, -14, -4, 13, 13, 20, 0},
                            {INT_MIN, -11233, INT_MIN, 0, 7, 7, 7, 6423}};

    // print_table(t.open_with_schema(), pID);

    DataTable<int> t_open = t.open();
    for (int i = 0; i < truth.size(); i++) {
        assert(t_open[i].same_as(truth[i]));
    }

    single_cout("OK");

    single_cout_nonl("Table sort with some AShared columns... ");

    // Repeat test on table with A-shared columns
    t = engine.secret_share_table(columns, {"[col_1]", "col_2", "[col_3]"});
    // Sort table on two columns in DESC->ASC order
    t.sort({{"[col_1]", DESC}, {"[col_3]", ASC}}, cdough::SortingProtocol::NETWORK);

    // Compare sorted table with ground truth:
    //
    // | col1   |   col2    |   col3 |
    // -------------------------------
    // INT_MAX  | INT_MIN   | INT_MIN
    // 111      | -14       | INT_MIN
    // 111      | -14       | -11233
    // 111      | -4        | 0
    // 5        | 13        | 7
    // 5        | 13        | 7
    // 5        | 13        | 7
    // 0        | 0         | 6423
    truth = {
        {INT_MAX, 111, 111, 111, 5, 5, 5, 0},
        {INT_MIN, INT_MIN, -11233, 0, 7, 7, 7, 6423},
        {INT_MIN, -14, -14, -4, 13, 20, 13, 0},
    };

    t_open = t.open();
    for (int i = 0; i < truth.size(); i++) {
        assert(t_open[i].same_as(truth[i]));
    }

    single_cout("OK");
#else
    // **************************************** //
    //      Arithmetic (SPDZ2k) bitonic sort    //
    // **************************************** //
    //
    // The packed-Boolean sorter above needs ops SPDZ2k does not implement; `bitonic_sort_edabits`
    // is the arithmetic replacement. Sort a key with two payload columns and check both the sorted
    // keys and that each payload value still travels with its own key.
    single_cout("MPC_PROTOCOL_SPDZ_2K_NPC is defined. Testing bitonic_sort_edabits instead.");

    for (size_t n : {size_t(1), size_t(2), size_t(8), size_t(64), size_t(1024), size_t(4096)}) {
        cdough::Vector<int> key_plain(n), pay_plain(n), idx_plain(n);
        for (size_t i = 0; i < n; i++) {
            // 37 is odd and every n here is a power of two, so i*37 mod n is a bijection: keys are
            // distinct. Distinct keys make the checks below strict -- with duplicate keys a
            // payload scrambled within an equal-key group would go unnoticed. Shifted negative so
            // the signed comparison path is exercised.
            key_plain[i] = static_cast<int>((i * 37) % n) - static_cast<int>(n / 2);
            pay_plain[i] = key_plain[i] * 3;  // payload is a function of its own key
            idx_plain[i] = static_cast<int>(i);
        }

        auto key = engine.secret_share_a(key_plain, 0);
        auto pay = engine.secret_share_a(pay_plain, 0);
        auto idx = engine.secret_share_a(idx_plain, 0);
        auto pidx = engine.public_share_a(idx_plain);

        std::vector<decltype(&key)> payload = {&pay, &idx, &pidx};
        cdough::operators::bitonic_sort_edabits(key, payload);

        auto key_open = key.open();
        auto pay_open = pay.open();
        auto idx_open = idx.open();
        auto pidx_open = pidx.open();

        std::vector<int> expected(key_plain.begin(), key_plain.end());
        std::sort(expected.begin(), expected.end());

        for (size_t i = 0; i < n; i++) {
            assert(key_open[i] == expected[i]);
            // payload travelled with its key
            assert(pay_open[i] == key_open[i] * 3);
            // the carried index still points at the row this key came from
            assert(key_plain[idx_open[i]] == key_open[i]);
            assert(pidx_open[i] == idx_open[i]);
        }

        single_cout("Bitonic sort (edabits, n=" + std::to_string(n) + ")...OK");
    }
#endif

    return 0;
}