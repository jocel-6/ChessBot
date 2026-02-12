"""
Interactive python-chess sandbox.

What you can do:
- view the board
- play moves in SAN (human notation) using push_san
- play moves in UCI (coordinate notation) by creating Move objects then push
- list legal moves in SAN and UCI
- undo moves (pop)
- inspect piece_map (where pieces are)

Install: pip install python-chess
Run:     python sandbox_chess.py
"""

import chess

def print_help():
    print(
        """
Commands:
  help                       Show this help
  board                      Print the board (ASCII)
  fen                        Print FEN (full position string)
  turn                       Print whose turn it is
  legal                      List legal moves (both SAN and UCI)
  san <MOVE>                 Play a move in SAN, e.g. san e4  | san Nf3 | san O-O
  uci <MOVE>                 Play a move in UCI, e.g. uci e2e4 | uci g1f3 | uci e7e8q
  pop                        Undo last move
  history                    Show move history (SAN)
  map                        Show piece_map (square -> piece)
  explain_san <MOVE>          Show how SAN gets parsed (what move object it becomes)
  explain_uci <MOVE>          Show what Move.from_uci creates

Tips:
- SAN is human chess notation (e4, Nf3, Bxe6, O-O).
- UCI is coordinate notation (e2e4, g1f3, e7e8q).
- board.push_san("e4") parses SAN text then applies the move.
- chess.Move.from_uci("e2e4") creates a Move object (may or may not be legal).
- board.push(move_obj) applies that Move object (must be legal in this position).
"""
    )

def turn_name(board: chess.Board) -> str:
    # chess.WHITE is True, chess.BLACK is False
    return "White" if board.turn == chess.WHITE else "Black"

def list_legal_moves(board: chess.Board, max_show: int = 50):
    # board.legal_moves is an iterator/generator of Move objects
    moves = list(board.legal_moves)
    print(f"Legal moves count: {len(moves)}")
    print(f"Showing up to {max_show}:\n")

    for i, mv in enumerate(moves[:max_show], start=1):
        # mv.uci() converts the Move object to UCI string like 'e2e4'
        uci = mv.uci()

        # board.san(mv) converts the Move object to SAN string like 'e4' or 'Nf3'
        san = board.san(mv)

        print(f"{i:2d}. SAN: {san:6s}   UCI: {uci}")

    if len(moves) > max_show:
        print(f"\n... (not showing {len(moves) - max_show} more)")

def show_piece_map(board: chess.Board):
    pm = board.piece_map()  # dict: {square_index: Piece}
    print(f"piece_map has {len(pm)} pieces.")
    print("Format: <square> : <piece>")
    for sq, piece in sorted(pm.items()):
        # chess.square_name converts 0..63 to 'a1'..'h8'
        print(f"  {chess.square_name(sq)} : {piece.symbol()}  (type={piece.piece_type}, color={'W' if piece.color else 'B'})")

def main():
    board = chess.Board()
    move_stack_san = []  # keep SAN history ourselves for readability

    print("python-chess sandbox. Type 'help' for commands.\n")
    print(board)
    print(f"\nTurn: {turn_name(board)}\n")

    while True:
        try:
            cmd = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not cmd:
            continue

        parts = cmd.split()
        action = parts[0].lower()

        if action in ("help", "h", "?"):
            print_help()

        elif action == "board":
            print(board)
            print(f"\nTurn: {turn_name(board)}")

        elif action == "fen":
            print(board.fen())

        elif action == "turn":
            print(turn_name(board))

        elif action == "legal":
            list_legal_moves(board)

        elif action == "history":
            print("Moves played (SAN):", " ".join(move_stack_san) if move_stack_san else "(none)")

        elif action == "map":
            show_piece_map(board)

        elif action == "pop":
            if len(board.move_stack) == 0:
                print("Nothing to undo.")
                continue
            board.pop()  # undo last move
            if move_stack_san:
                move_stack_san.pop()
            print("Undid last move.")
            print(board)
            print(f"\nTurn: {turn_name(board)}")

        elif action == "san":
            if len(parts) < 2:
                print("Usage: san <MOVE>   e.g. san e4")
                continue
            san_text = " ".join(parts[1:])  # allow things like "san O-O" safely
            try:
                # push_san PARSES SAN TEXT -> finds the unique legal Move -> pushes it
                board.push_san(san_text)
                move_stack_san.append(san_text)
                print(f"Played SAN move: {san_text}")
                print(board)
                print(f"\nTurn: {turn_name(board)}")
            except Exception as e:
                print(f"Could not play SAN move '{san_text}'. Error: {e}")

        elif action == "uci":
            if len(parts) < 2:
                print("Usage: uci <MOVE>   e.g. uci e2e4")
                continue
            uci_text = parts[1]

            try:
                # from_uci CREATES a Move object from coordinates (does NOT guarantee legality)
                mv = chess.Move.from_uci(uci_text)

                # Check legality before pushing, so you see what’s happening:
                if mv not in board.legal_moves:
                    print(f"Move {uci_text} created Move object {mv}, but it is NOT legal in this position.")
                    continue

                # push APPLIES the Move object to the board
                san_text = board.san(mv)  # convert to SAN for nice history
                board.push(mv)
                move_stack_san.append(san_text)
                print(f"Played UCI move: {uci_text} (SAN: {san_text})")
                print(board)
                print(f"\nTurn: {turn_name(board)}")
            except Exception as e:
                print(f"Could not play UCI move '{uci_text}'. Error: {e}")

        elif action == "explain_san":
            if len(parts) < 2:
                print("Usage: explain_san <MOVE>   e.g. explain_san e4")
                continue
            san_text = " ".join(parts[1:])
            try:
                # parse_san returns the Move object that SAN corresponds to (without pushing)
                mv = board.parse_san(san_text)
                print(f"SAN '{san_text}' parses to Move object: {mv}")
                print(f"UCI form: {mv.uci()}")
                print(f"Is it legal? {'YES' if mv in board.legal_moves else 'no'}")
            except Exception as e:
                print(f"Could not parse SAN '{san_text}'. Error: {e}")

        elif action == "explain_uci":
            if len(parts) < 2:
                print("Usage: explain_uci <MOVE>   e.g. explain_uci e2e4")
                continue
            uci_text = parts[1]
            try:
                mv = chess.Move.from_uci(uci_text)
                print(f"UCI '{uci_text}' creates Move object: {mv}")
                print(f"From-square: {chess.square_name(mv.from_square)}")
                print(f"To-square:   {chess.square_name(mv.to_square)}")
                print(f"Promotion:   {mv.promotion}  (None means no promotion)")
                print(f"Is it legal right now? {'YES' if mv in board.legal_moves else 'no'}")
                if mv in board.legal_moves:
                    print(f"SAN in this position would be: {board.san(mv)}")
            except Exception as e:
                print(f"Could not interpret UCI '{uci_text}'. Error: {e}")

        elif action in ("quit", "exit"):
            print("Exiting.")
            break

        else:
            print("Unknown command. Type 'help' for options.")

if __name__ == "__main__":
    main()
