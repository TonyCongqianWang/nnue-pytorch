// Link against the MOE11 engine objects, excluding main.o. Stdin alternates FEN
// and UCI move sequence lines. Emits context, selected expert and active H3 rows.
#include <array>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "nnue/features/k32h3.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "uci.h"

using namespace Stockfish;
using namespace Stockfish::Eval::NNUE;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3)
        return 2;
    auto     net = std::make_unique<Network>();
    EvalFile file;
    net->load("", argv[1], file);
    if (!file.current)
        return 3;
    if (argc == 3 && !net->save(file, argv[2]))
        return 4;

    auto        cache      = std::make_unique<AccumulatorCaches>(*net);
    auto        freshCache = std::make_unique<AccumulatorCaches>(*net);
    auto        acc        = std::make_unique<AccumulatorStack>();
    auto        fresh      = std::make_unique<AccumulatorStack>();
    std::string fen, moves;
    while (std::getline(std::cin, fen) && std::getline(std::cin, moves))
    {
        Position pos;
        if (auto error = pos.set(fen, false))
        {
            std::cerr << "Invalid fixture FEN: " << fen << '\n';
            return 5;
        }
        acc->reset();
        auto check = [&] {
            fresh->reset();
            freshCache->clear(*net);
            const auto incremental = net->evaluate(pos, *acc, *cache);
            const auto rebuilt     = net->evaluate(pos, *fresh, *freshCache);
            const auto trace       = net->trace_evaluate(pos, *fresh, *freshCache);
            if (incremental != rebuilt || trace.positional[trace.correctBucket] != rebuilt
                || acc->latest().accumulation != fresh->latest().accumulation)
            {
                std::cerr << "Refresh mismatch: " << pos.fen() << '\n';
                return false;
            }
            std::cout << "POS " << trace.contextId << ' ' << trace.correctBucket << ' ' << rebuilt;
            for (Color perspective : {WHITE, BLACK})
            {
                const int block = Features::K32H3::block(pos, perspective);
                std::cout << " | " << block;
                Bitboard pieces = pos.pieces();
                while (pieces)
                {
                    const Square sq = pop_lsb(pieces);
                    std::cout << ' '
                              << Features::K32H3::block_offset(block)
                                   + Features::K32H3::make_index(perspective, sq, pos.piece_on(sq),
                                                                 pos.square<KING>(perspective));
                }
            }
            std::cout << " | " << pos.fen() << '\n';
            return true;
        };

        if (!check())
            return 6;
        std::istringstream input(moves);
        std::string        token;
        std::vector<Move>  played;
        while (input >> token)
        {
            const Move move = UCIEngine::to_move(pos, token);
            if (move == Move::none())
                return 7;
            played.push_back(move);
            pos.do_move(move, pos.gives_check(move), acc->push(pos));
            if (!check())
                return 8;
        }
        while (!played.empty())
        {
            pos.undo_move(played.back());
            acc->pop();
            played.pop_back();
            if (!check())
                return 9;
        }
    }
}
