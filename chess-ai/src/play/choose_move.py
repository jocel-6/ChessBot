"""chooses the bot's move during the game, combining opening book and NN evaluation
simulates each legal move and then picks the move that will give highest chance of winning"""

"""
uses models/best.pt for trained weights
data/processed/opening_book.json - opening book from dataset
"""

import json
import numpy as np
import torch
import torch.nn.functional as F # softmax
import chess
from src.model.net import ChessValueCNN

PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,

    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}


# same exact encoding function as before
def encode_board(board: chess.Board) -> torch.Tensor:
    x = np.zeros((18,8,8), dtype=np.uint8)
    for square, piece in board.pieece_map().items():
        r = 7 - chess.square_rank(square)
        c = chess.square_file(square)

        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        x[plane, r, c] = 1

    if board.turn == chess.WHITE:
        x[12, :, :] = 1
    
    if board.has_kingside_castling_rights(chess.WHITE):
        x[13, :, :] = 1
    if board.has_queenside_castling_rights(chess.WHITE):
        x[14, :, :] = 1
    if board.has_kingside_castling_rights(chess.BLACK):
        x[15, :, :] = 1
    if board.has_queenside_castling_rights(chess.BLACK):
        x[16, :, :] = 1

    # En passant plane:
    if board.ep_square is not None:
        r = 7 - chess.square_rank(board.ep_square)
        c = chess.square_file(board.ep_square)
        x[17, r, c] = 1

    return torch.from_numpy(x).float().unsqueeze(0) # adds new leading dimension of (1, 18, 8 8) for batching


def load_opening_book(path: str) -> dict:
    # reads opening book and converts json to dictionary
    with open(path, "r") as f:
        data = json.load(f)
    return data["book"]

def choose_book_move(board: chess.Board, opening_book: dict):
    # convert cur board to FEN string
    fen = board.fen()

    if fen not in opening_book:
        return None
    
    uci = opening_book[fen]["move"]
    mv = chess.Move.from_uci(uci)
    mv = chess.Move.from_uci(uci)
    if mv in board.legal_moves:
        return mv
    
    return None



@torch.no_grad() # doesn't comppute gradients, forward prop
def probs_side_to_move(model, board: chess.Board, device: str) -> np.ndarrayy:
    # outputs logits, not probabilities
    #probs[0] is side-to-move wins, probs[1] is probability of draw, etc.

    x = encode_board(board).to(device) # (1, 18, 8, 8)

    logits = model(x)
    probs = F.softmax(logits, dim=1) # (1, 3) but each row sums to 1

    return probs.squeeze(0).cpu().numpy() # converts back to numpy and removes batch dim


def win_prob_for_player(model, board: chess.Board, player_color: bool, device: str) -> float:
    # predicts probability that bot wins
    # case 1: player's turn adn probability player wins is probs[0]
    # case 2: opponents turn, probs[2] is probability of opponent losing or player winning
    probs = probs_side_to_move(model, board, device)

    if board.turn ==player_color:
        return float(probs[0])
    else:
        return float(probs[2])
    

@torch.no_grad()
def choose_best_move_model(model, board: chess.Board, bot_color: bool, device:str) -> chess.Move:
    # 1-ply search, meaning look ahead exactly one move
    # for each legal move, simulate it, then compute bot win probability, and choose move w highest probs

    best_move = None
    best_score = -1.0

    for mv in board.legal_moves:
        board.push(mv)
        score = win_prob_for_player(model, board, bot_color, device)
        board.pop()
        
        if score>best_score:
            best_score = score
            best_move = mv

        
    return best_move


def load_model(checkpoint_path: str, device: str):
    # load saved weights
    ckpt = torch.load(checkpoint_path, map_location=device) # loads file into dict of parameter names to tensors
    model = ChessValueCNN(in_channels=18, hidden=64).to(device) # creates new empty model, and moves to CPU or GPU depending on devidce 
    model.load_state_dict(ckpt["model_state"]) # loads saved weights into the model
    model.eval() # swtiches model to evaluation mdode instead of training
    return model

def choose_move(model, board: chess.Board, bot_color: bool, device: str, opening_book: dict):
    mv = choose_book_move(board, opening_book)
    if mv is not None:
        return mv, "book"
    
    mv = choose_best_move_model(model, board, bot_color, device)
    return mv, "model"

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model("models/best.pt", device)
    opening_book = load_opening_book("data/processed/opening_book.json")

    board = chess.Board()

    board.push_san("e4")
    mv, source = choose_move(model, board, bot_color=chess.BLACK, device=device, opening_book=opening_book)
    print(f"Bot chose from {source}: {board.san(mv)} (UCI: {mv.uci()})")