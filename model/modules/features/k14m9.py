"""K14M9: own king bucket (14, mirrored to files e..h) x material state x piece-square.

The heavy state of a side is 2 with a queen, otherwise 1 with a rook and otherwise 0. Every piece type
only distinguishes the material states that are relevant for it:

    knights, bishops: both heavy states, and which sides have pawns if there is no queen (17)
    rooks:            the same, restricted to the states with such a rook (10)
    queens:           the heavy state of the other side (3)
    pawns:            which sides have a rook or queen (4)
    kings:            the exact squares of both kings and both heavy states (9); one feature

The rows are trained in two regular blocks, which the data loader indexes:

    weight       14 king buckets x 102 planes x 64 squares
    king_weight  32 own king squares x 9 heavy states x 64 enemy king squares

The engine stores the king rows of an own king square within its king bucket, behind the piece rows.
get_export_weights() and load_export_weights() convert between the two orders.

The factorizer adds shared rows to them, at two levels:

    virtual_weight        by piece and square, for all king buckets and material states
    virtual_state_weight  by piece, square and material state, for all king buckets

King rows add the shared rows of both kings.
"""

import torch
from torch import nn

from .input_feature import InputFeature

# King bucket by own king square: rank by rank from the first, files e..h.
KING_BUCKETS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10] + [11] * 4 + [12] * 8 + [13] * 8


class K14M9(InputFeature):
    HASH = 0x3D92C5B7
    FEATURE_NAME = "K14M9^"
    INPUT_FEATURE_NAME = "K14M9"
    MAX_ACTIVE_FEATURES = 31  # both kings share a feature

    NUM_SQ = 64
    NUM_KING_BUCKETS = 14
    NUM_KING_SQUARES = 32
    NUM_HEAVY_STATES = 9

    # (virtual plane, number of material states) in the order of the piece planes. Virtual planes
    # are numbered 2 * piece type + (enemy piece).
    # fmt: off
    PIECE_PLANES = (
        (2, 17), (3, 17),  # knights
        (4, 17), (5, 17),  # bishops
        (6, 10), (7, 10),  # rooks
        (8, 3), (9, 3),    # queens
        (0, 4), (1, 4),    # pawns
    )
    # fmt: on
    OWN_KING_PLANE = 10
    ENEMY_KING_PLANE = 11

    PIECE_ROWS = NUM_SQ * sum(n for _, n in PIECE_PLANES)  # 6,528 per king bucket
    KING_ROWS = NUM_SQ * NUM_HEAVY_STATES  # 576 per own king square
    NUM_PIECE_INPUTS = NUM_KING_BUCKETS * PIECE_ROWS  # 91,392
    NUM_KING_INPUTS = NUM_KING_SQUARES * KING_ROWS  # 18,432
    NUM_INPUTS = NUM_PIECE_INPUTS + NUM_KING_INPUTS  # 109,824
    NUM_INPUTS_VIRTUAL = 12 * NUM_SQ  # 768
    # Piece rows as in a king bucket, 9 x 64 enemy king squares, 9 x 32 own king squares
    NUM_INPUTS_VIRTUAL_STATE = (
        PIECE_ROWS + KING_ROWS + NUM_HEAVY_STATES * NUM_KING_SQUARES
    )  # 7,392
    NUM_REAL_FEATURES = NUM_INPUTS
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.weight = nn.Parameter(
            torch.empty(self.NUM_PIECE_INPUTS, num_outputs, dtype=torch.float32)
        )
        self.king_weight = nn.Parameter(
            torch.empty(self.NUM_KING_INPUTS, num_outputs, dtype=torch.float32)
        )
        self.virtual_weight = nn.Parameter(
            torch.zeros(self.NUM_INPUTS_VIRTUAL, num_outputs, dtype=torch.float32)
        )
        self.virtual_state_weight = nn.Parameter(
            torch.zeros(self.NUM_INPUTS_VIRTUAL_STATE, num_outputs, dtype=torch.float32)
        )

        # K14M9 keeps its native two levels. In a hierarchical FT the fused
        # kernel needs a row index for each piece and king segment.
        if hier_factors:
            self.register_buffer(
                "piece_map",
                torch.arange(self.NUM_PIECE_INPUTS, dtype=torch.int32)
                % self.PIECE_ROWS,
                persistent=False,
            )
            self.register_buffer(
                "king_map",
                torch.arange(self.NUM_KING_INPUTS, dtype=torch.int32),
                persistent=False,
            )
        self.reset_parameters()

    def mapped_segments(self):
        return [
            (self.weight, [(self._virtual_piece_rows(), self.piece_map)]),
            (self.king_weight, [(self._virtual_king_rows(), self.king_map)]),
        ]

    def list_buckets(self) -> tuple[int, int]:
        # Every perspective has one king row, and it is the highest one. Group by own king square and
        # own heavy state.
        return self.NUM_PIECE_INPUTS, 3 * self.NUM_SQ

    def _virtual_piece_rows(self) -> torch.Tensor:
        """The virtual weight of the piece rows, which is the same for all king buckets."""
        planes = self.virtual_weight.view(-1, self.NUM_SQ, self.num_outputs)
        shared = torch.cat(
            [planes[p].repeat(num_states, 1) for p, num_states in self.PIECE_PLANES]
        )
        return shared + self.virtual_state_weight[: self.PIECE_ROWS]

    def _virtual_king_rows(self) -> torch.Tensor:
        """The virtual weight of the king rows: the sum of the shared rows of both kings."""
        planes = self.virtual_weight.view(-1, 8, 8, self.num_outputs)
        own = planes[self.OWN_KING_PLANE, :, 4:].reshape(-1, 1, 1, self.num_outputs)
        enemy = planes[self.ENEMY_KING_PLANE].reshape(1, 1, -1, self.num_outputs)

        states = self.virtual_state_weight[self.PIECE_ROWS :]
        enemy_states = states[: self.KING_ROWS].view(
            1, self.NUM_HEAVY_STATES, self.NUM_SQ, self.num_outputs
        )
        own_states = (
            states[self.KING_ROWS :]
            .view(self.NUM_HEAVY_STATES, self.NUM_KING_SQUARES, 1, self.num_outputs)
            .transpose(0, 1)
        )
        # own king square x heavy state x enemy king square
        rows = (own + own_states) + (enemy + enemy_states)
        return rows.reshape(self.NUM_KING_INPUTS, self.num_outputs)

    def weight_segments(self) -> list[tuple[torch.Tensor, torch.Tensor | None, int]]:
        return [
            (self.weight, self._virtual_piece_rows(), self.NUM_KING_BUCKETS),
            (self.king_weight, self._virtual_king_rows(), 1),
        ]

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            sigma = self.NUM_INPUTS**-0.5
            self.king_weight.uniform_(-sigma, sigma)

    @torch.no_grad()
    def coalesce(self) -> None:
        for weight, virtual, num_buckets in self.weight_segments():
            weight.view(num_buckets, *virtual.shape).add_(virtual)
        self.zero_virtual_weights()

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.virtual_weight.zero_()
        self.virtual_state_weight.zero_()

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize virtual weights to zero."""
        self.zero_virtual_weights()

    @torch.no_grad()
    def clip_weights(self, quantization) -> None:
        """Clip the merged weight, by adjusting the bucketed rows."""
        min_weight, max_weight = quantization.get_ft_weight_bounds(
            self.EXPORT_WEIGHT_DTYPE
        )
        for weight, virtual, num_buckets in self.weight_segments():
            rows = weight.view(num_buckets, *virtual.shape)
            rows.add_(virtual).clamp_(min_weight, max_weight).sub_(virtual)

    @classmethod
    def _export_blocks(cls):
        """(first row, end) of consecutive blocks of the engine's row order, in training rows."""
        for bucket in range(cls.NUM_KING_BUCKETS):
            yield bucket * cls.PIECE_ROWS, (bucket + 1) * cls.PIECE_ROWS
            for square, king_bucket in enumerate(KING_BUCKETS):
                if king_bucket == bucket:
                    first = cls.NUM_PIECE_INPUTS + square * cls.KING_ROWS
                    yield first, first + cls.KING_ROWS

    @torch.no_grad()
    def get_export_weights(self) -> torch.Tensor:
        """Return the merged weight in the engine's row order."""
        merged = self.merged_weight()
        return torch.cat([merged[first:end] for first, end in self._export_blocks()])

    @torch.no_grad()
    def load_export_weights(self, export_weight: torch.Tensor) -> None:
        """Load weights in the engine's row order. Zeros the virtual weights."""
        rows = torch.empty_like(export_weight)
        offset = 0
        for first, end in self._export_blocks():
            rows[first:end] = export_weight[offset : offset + end - first]
            offset += end - first

        self.weight.copy_(rows[: self.NUM_PIECE_INPUTS])
        self.king_weight.copy_(rows[self.NUM_PIECE_INPUTS :])
        self.zero_virtual_weights()
