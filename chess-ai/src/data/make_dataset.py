"""Cleans the data and compresses into numpy file for storing"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import chess

LABELS = {"white":0,  #white wins in the end
          "draw": 1,  # draw
          "black": 2} # black wins

PIECE_TO_PLANE = {
    (chess.PAWN, True): 0,
    (chess.KNIGHT, True): 1,
    (chess.BISHOP, True): 2,
    (chess.ROOK, True): 3,
    (chess.QUEEN, True): 4,
    (chess.KING, True): 5,
    (chess.PAWN, False): 6,
    (chess.KNIGHT, False): 7,
    (chess.BISHOP, False): 8,
    (chess.ROOK, False): 9,
    (chess.QUEEN, False): 10,
    (chess.KING, False): 11,
}


# encodes current board into tensor!
def encode_board(board: chess.Board) -> np.ndarray:
    x = np.zeros((18,8,8), dtype=np.uint8)

    for square, piece in board.piece_map().items():
        r = 7 - chess.square_rank(square) # get corresponding rows and cols
        c = chess.square_file(square)
        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        # mark 1 where this piece is
        x[plane, r, c] = 1

    if board.turn == chess.WHITE:
        # fill entire 12 plane w ones 
        x[12, :, :] = 1

    if board.has_kingside_castling_rights(chess.WHITE):
        x[13, :, :] = 1
    if board.has_queenside_castling_rights(chess.WHITE):
        x[14, :, :] = 1
    if board.has_kingside_castling_rights(chess.BLACK):
        x[15, :, :] = 1
    if board.has_queenside_castling_rights(chess.BLACK):
        x[16, :, :] = 1
    
    # en passant plane
    # if ep square exists, mark it with one
    if board.ep_square is not None:
        r = 7-chess.square_rank(board.ep_square)
        c = chess.square_file(board.ep_square)
        x[17, r, c] = 1
    return x


def outcome_label_for_side_to_move(winner: str, side_to_move: bool) -> int: 
    # we make labels so that 0 means "side to move wins"
    # 2 means "side to move loses"
    # side_to_move is true/ false representing chess.WHITE or chess.BLACK
    base = LABELS[winner]
    if winner =="draw":
        return 1
    
    if side_to_move == chess.WHITE:
        return base
    else:
        # swap white and black
        if base==0: return 2
        elif base ==2: return 0
    return 1


def main():
    in_csv = "data/raw/games.csv"

    out_npz = "data/processed/chess_positions.npz"

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)

    df = pd.read_csv(in_csv)

    # data cleaning!
    df = df.dropna(subset=["moves", "winner"])
    df = df[df["winner"].isin(["white", "black", "draw"])]

    # keeps stronger games
    df = df[(df["white_rating"] >=1600) & (df["black_rating"] >= 1600)]

    X_list = []
    y_list = []
    ply_list = []

    # df = df.sample(2000, random_state=0)   # for testing purposes so runs quicker
    for _, row in tqdm(df.iterrows(), total=len(df)):
        moves = str(row["moves"]).strip().split()
        if len(moves)<8:  # remove games w not that many moves
            continue

        winner = row["winner"]

        # start w empty board
        board = chess.Board()

        for ply, san in enumerate(moves):
            # encode current board as model input
            x = encode_board(board)

            # label winner based on current player's perspective
            y = outcome_label_for_side_to_move(winner, board.turn)

            X_list.append(x)
            y_list.append(y)

            # save the ply number for this example
            # This lets training later "weight" early-game positions lower
            ply_list.append(ply)

            try:
                board.push_san(san)
            except Exception:
                # If we fail to apply the move, we should remove the example
                # we just appended, because it might correspond to a corrupted move.
                X_list = X_list[:-1]
                y_list = y_list[:-1]
                ply_list = ply_list[:-1]

                break

    X = np.stack(X_list) # like (N, 18, 8, 8)
    y = np.array(y_list, dtype=np.int64)

    #  convert ply_list into numpy array
    ply_arr = np.array(ply_list, dtype=np.int16)

    #save ply into the .npz file
    np.savez_compressed(out_npz, X=X, y=y, ply=ply_arr)

    print(f"Saved: {out_npz}")
    print("X:", X.shape, "y:", y.shape, "ply:", ply_arr.shape, "label counts:", np.bincount(y))


if __name__ == "__main__":
    main()
