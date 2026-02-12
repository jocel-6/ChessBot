"""builds opening book instead of relying on trained algo"""

import os
import json
import pandas as pd
import chess
from collections import defaultdict, Counter

def main():
    input_csv = "data/raw/games.csv"
    output_json = "data/processed/opening_book.json" # FIX: variable name corrected
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    max_ply = 12 # how many half-moves to include, so total 6 full moves(white+black)
    min_rating = 1600 # only use stronger games

    df = pd.read_csv(input_csv)
    df = df.dropna(subset=["moves"]) # removing rows missing moves

    if "white_rating" in df.columns and "black_rating" in df.columns:
        df = df[
            (df["white_rating"]>=min_rating) &
            (df["black_rating"]>=min_rating)
        ]

    # book_counts stores book_count[fen_string] = Counter({"uci_move1": count, }), basically a dictionary and move counts
    book_counts = defaultdict(Counter)

    for _, row in df.iterrows():
        moves_str = str(row["moves"]).strip()
        moves = moves_str.split()
        board = chess.Board()
        
        for ply, san in enumerate(moves):
            if ply >= max_ply: # stop if past opening phase
                break

            fen = board.fen()
            try:
                move_obj = board.parse_san(san)
            except Exception:
                # if move is corrupt, skip game
                break

            uci_move = move_obj.uci()
            book_counts[fen][uci_move] += 1

            board.push(move_obj) # moves the board

    opening_book = {}
    # we choose most common move per position
    for fen, counter in book_counts.items():
        best_move, best_count = counter.most_common(1)[0]

        opening_book[fen] = {
            "move": best_move,
            "count": int(best_count)
        }

    # save book to json
    with open(output_json, "w") as f:
        json.dump({
            "max_ply": max_ply,
            "min_rating": min_rating,
            "book": opening_book
        }, f)

    print("Opening book saved to:", output_json)
    print("Total stored positions:", len(opening_book))

if __name__ == "__main__":
    main()
