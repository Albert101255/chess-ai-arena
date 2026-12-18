"""Fast bitboard-based chess feature extraction for trainable evaluation."""

from __future__ import annotations
import chess
import numpy as np

FEATURE_NAMES = [
    "material_pawn",
    "material_knight",
    "material_bishop",
    "material_rook",
    "material_queen",
    "pst_mg",
    "pst_eg",
    "bishop_pair",
    "center_control",
    "mobility",
    "king_shield",
    "king_attack",
    "doubled_pawns",
    "isolated_pawns",
    "passed_pawns",
    "rook_open_file",
    "tempo",
]

NUM_FEATURES = len(FEATURE_NAMES)

# Precomputed bitmasks
CENTER_SQUARES = [chess.D4, chess.E4, chess.D5, chess.E5]
EXTENDED_CENTER = [
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4, chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
]

FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
ADJACENT_FILE_MASKS = [
    (FILE_MASKS[f - 1] if f > 0 else 0) | (FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
]

# Passed pawn masks: squares ahead on same or adjacent files
WHITE_PASSED_MASKS = [0] * 64
BLACK_PASSED_MASKS = [0] * 64
for sq in range(64):
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    files_bb = FILE_MASKS[f] | ADJACENT_FILE_MASKS[f]
    w_ahead = 0
    for rr in range(r + 1, 8):
        w_ahead |= chess.BB_RANKS[rr]
    b_ahead = 0
    for rr in range(0, r):
        b_ahead |= chess.BB_RANKS[rr]
    WHITE_PASSED_MASKS[sq] = files_bb & w_ahead
    BLACK_PASSED_MASKS[sq] = files_bb & b_ahead

# Piece-Square Tables (from White's perspective, a1=0..h8=63; rank 0 is White's 1st rank)
# Stored in centipawns, divided by 100.0 at lookup
_PAWN_MG = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
]

_KNIGHT_MG = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

_BISHOP_MG = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

_ROOK_MG = [
     0,  0,  0,  5,  5,  0,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 10, 10, 10, 10, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

_QUEEN_MG = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -10,  5,  5,  5,  5,  5,  0,-10,
      0,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

_KING_MG = [
     20, 30, 10,  0,  0, 10, 30, 20,
     20, 20,  0,  0,  0,  0, 20, 20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
]

_KING_EG = [
    -50,-30,-30,-30,-30,-30,-30,-50,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -50,-40,-30,-20,-20,-30,-40,-50,
]

PST_MG = {
    chess.PAWN: [v / 100.0 for v in _PAWN_MG],
    chess.KNIGHT: [v / 100.0 for v in _KNIGHT_MG],
    chess.BISHOP: [v / 100.0 for v in _BISHOP_MG],
    chess.ROOK: [v / 100.0 for v in _ROOK_MG],
    chess.QUEEN: [v / 100.0 for v in _QUEEN_MG],
    chess.KING: [v / 100.0 for v in _KING_MG],
}

PST_EG = {
    chess.PAWN: [v / 100.0 for v in _PAWN_MG],
    chess.KNIGHT: [v / 100.0 for v in _KNIGHT_MG],
    chess.BISHOP: [v / 100.0 for v in _BISHOP_MG],
    chess.ROOK: [v / 100.0 for v in _ROOK_MG],
    chess.QUEEN: [v / 100.0 for v in _QUEEN_MG],
    chess.KING: [v / 100.0 for v in _KING_EG],
}


def game_phase(board: chess.Board) -> float:
    """Return 1.0 in opening/middlegame, 0.0 in pure endgame."""
    n = chess.popcount(board.knights)
    b = chess.popcount(board.bishops)
    r = chess.popcount(board.rooks)
    q = chess.popcount(board.queens)
    phase = n * 1 + b * 1 + r * 2 + q * 4
    return min(1.0, phase / 24.0)


def extract_features(board: chess.Board) -> np.ndarray:
    """Extract 17-dim feature vector (White minus Black, in pawn-equivalent units)."""
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]

    # 1-5: Material counts
    wp = chess.popcount(board.pawns & w_occ)
    bp = chess.popcount(board.pawns & b_occ)
    wn = chess.popcount(board.knights & w_occ)
    bn = chess.popcount(board.knights & b_occ)
    wb = chess.popcount(board.bishops & w_occ)
    bb = chess.popcount(board.bishops & b_occ)
    wr = chess.popcount(board.rooks & w_occ)
    br = chess.popcount(board.rooks & b_occ)
    wq = chess.popcount(board.queens & w_occ)
    bq = chess.popcount(board.queens & b_occ)

    mat_p = float(wp - bp)
    mat_n = (wn - bn) * 3.2
    mat_b = (wb - bb) * 3.3
    mat_r = (wr - br) * 5.0
    mat_q = (wq - bq) * 9.0

    # 6-7: PST middlegame and endgame
    pst_mg = 0.0
    pst_eg = 0.0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        w_bb = board.pieces_mask(pt, chess.WHITE)
        b_bb = board.pieces_mask(pt, chess.BLACK)
        mg_tbl = PST_MG[pt]
        eg_tbl = PST_EG[pt]
        for sq in chess.scan_forward(w_bb):
            pst_mg += mg_tbl[sq]
            pst_eg += eg_tbl[sq]
        for sq in chess.scan_forward(b_bb):
            m_sq = chess.square_mirror(sq)
            pst_mg -= mg_tbl[m_sq]
            pst_eg -= eg_tbl[m_sq]

    # 8: Bishop pair
    bishop_pair = (0.5 if wb >= 2 else 0.0) - (0.5 if bb >= 2 else 0.0)

    # 9: Center control & 10: Mobility
    center_ctrl = 0.0
    for sq in CENTER_SQUARES:
        w_att = chess.popcount(board.attackers_mask(chess.WHITE, sq))
        b_att = chess.popcount(board.attackers_mask(chess.BLACK, sq))
        center_ctrl += (w_att - b_att) * 0.15
    for sq in EXTENDED_CENTER:
        w_att = chess.popcount(board.attackers_mask(chess.WHITE, sq))
        b_att = chess.popcount(board.attackers_mask(chess.BLACK, sq))
        center_ctrl += (w_att - b_att) * 0.05

    w_mob = 0
    b_mob = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.WHITE)):
            w_mob += chess.popcount(board.attacks_mask(sq) & ~w_occ)
        for sq in chess.scan_forward(board.pieces_mask(pt, chess.BLACK)):
            b_mob += chess.popcount(board.attacks_mask(sq) & ~b_occ)
    mobility = (w_mob - b_mob) * 0.04

    # 11-12: King shield & king attack
    w_king = board.king(chess.WHITE)
    b_king = board.king(chess.BLACK)
    w_pawns_bb = board.pawns & w_occ
    b_pawns_bb = board.pawns & b_occ

    king_shield = 0.0
    king_attack = 0.0
    if w_king is not None:
        wk_zone = chess.BB_KING_ATTACKS[w_king]
        # Pawns in front of White king
        wk_rank = chess.square_rank(w_king)
        if wk_rank <= 1:
            shield_mask = wk_zone & (chess.BB_RANKS[wk_rank + 1] | chess.BB_RANKS[min(7, wk_rank + 2)])
            king_shield += chess.popcount(shield_mask & w_pawns_bb) * 0.2
        for sq in chess.scan_forward(wk_zone):
            if board.is_attacked_by(chess.BLACK, sq):
                king_attack -= 0.15

    if b_king is not None:
        bk_zone = chess.BB_KING_ATTACKS[b_king]
        bk_rank = chess.square_rank(b_king)
        if bk_rank >= 6:
            shield_mask = bk_zone & (chess.BB_RANKS[bk_rank - 1] | chess.BB_RANKS[max(0, bk_rank - 2)])
            king_shield -= chess.popcount(shield_mask & b_pawns_bb) * 0.2
        for sq in chess.scan_forward(bk_zone):
            if board.is_attacked_by(chess.WHITE, sq):
                king_attack += 0.15

    # 13-15: Pawn structure (doubled, isolated, passed)
    w_doubled = 0
    b_doubled = 0
    w_isolated = 0
    b_isolated = 0
    for f in range(8):
        f_mask = FILE_MASKS[f]
        adj_mask = ADJACENT_FILE_MASKS[f]
        wc = chess.popcount(w_pawns_bb & f_mask)
        bc = chess.popcount(b_pawns_bb & f_mask)
        if wc > 1:
            w_doubled += wc - 1
        if bc > 1:
            b_doubled += bc - 1
        if wc > 0 and (w_pawns_bb & adj_mask) == 0:
            w_isolated += wc
        if bc > 0 and (b_pawns_bb & adj_mask) == 0:
            b_isolated += bc

    doubled_pawns = (w_doubled - b_doubled) * 0.35
    isolated_pawns = (w_isolated - b_isolated) * 0.30

    passed_pawns = 0.0
    for sq in chess.scan_forward(w_pawns_bb):
        if (WHITE_PASSED_MASKS[sq] & b_pawns_bb) == 0:
            r = chess.square_rank(sq)
            passed_pawns += 0.2 + 0.12 * r
    for sq in chess.scan_forward(b_pawns_bb):
        if (BLACK_PASSED_MASKS[sq] & w_pawns_bb) == 0:
            r = 7 - chess.square_rank(sq)
            passed_pawns -= 0.2 + 0.12 * r

    # 16: Rooks on open / semi-open files
    rook_open = 0.0
    all_pawns_bb = board.pawns
    for sq in chess.scan_forward(board.rooks & w_occ):
        f_mask = FILE_MASKS[chess.square_file(sq)]
        if (all_pawns_bb & f_mask) == 0:
            rook_open += 0.35
        elif (w_pawns_bb & f_mask) == 0:
            rook_open += 0.18
    for sq in chess.scan_forward(board.rooks & b_occ):
        f_mask = FILE_MASKS[chess.square_file(sq)]
        if (all_pawns_bb & f_mask) == 0:
            rook_open -= 0.35
        elif (b_pawns_bb & f_mask) == 0:
            rook_open -= 0.18

    # 17: Tempo
    tempo = 0.15 if board.turn == chess.WHITE else -0.15

    return np.array(
        [
            mat_p,
            mat_n,
            mat_b,
            mat_r,
            mat_q,
            pst_mg,
            pst_eg,
            bishop_pair,
            center_ctrl,
            mobility,
            king_shield,
            king_attack,
            doubled_pawns,
            isolated_pawns,
            passed_pawns,
            rook_open,
            tempo,
        ],
        dtype=np.float64,
    )
