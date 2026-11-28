"""MoE11's validation-ranked view of its complete-stack routing table."""

import numpy as np

from ..modules.moe11 import EXPERTS, KING_STATES, MATERIAL, MATERIAL_STATES, WING_STATES


def routing_profile(lut, validation_counts, training_counts):
    """Return a compact table in the same format as the MoE10 routing profile."""
    ids = np.asarray(lut, dtype=np.int64).reshape(-1)
    counts = np.bincount(ids, minlength=EXPERTS)
    val = np.asarray(validation_counts, dtype=np.int64)
    train = np.asarray(training_counts, dtype=np.int64)
    geometry_states = KING_STATES * WING_STATES
    material = np.asarray(MATERIAL)
    sums = np.zeros((4, EXPERTS))
    heavy = np.zeros((2, EXPERTS, 6), dtype=np.int64)
    wings = np.zeros((EXPERTS, WING_STATES), dtype=np.int64)
    for start in range(0, ids.size, 65536):
        chunk = ids[start : start + 65536]
        context = np.arange(start, start + chunk.size)
        pair = context // geometry_states
        own = material[pair // MATERIAL_STATES]
        opp = material[pair % MATERIAL_STATES]
        for i, field in enumerate((own[:, 0], opp[:, 0], own[:, 1], opp[:, 1])):
            sums[i] += np.bincount(chunk, weights=field, minlength=EXPERTS)
        for i, side in enumerate((own, opp)):
            heavy[i] += np.bincount(
                chunk * 6 + side[:, 2], minlength=EXPERTS * 6
            ).reshape(EXPERTS, 6)
        wing = (context % geometry_states) // KING_STATES
        wings += np.bincount(
            chunk * WING_STATES + wing, minlength=EXPERTS * WING_STATES
        ).reshape(EXPERTS, WING_STATES)
    means = sums / counts.clip(min=1)

    def shares(values, total):
        return "/".join(f"{100 * value / total:.0f}" for value in values)

    def percent(value, total):
        return f"{100 * value / total:.2f}" if total else "-"

    headers = (
        "ID",
        "LUT %",
        "Val %",
        "Train %",
        "T us/opp",
        "RelP us/opp",
        "Heavy % STM : OPP (Q-/Q+/R-/R+/E-/E+)",
        "Wing % (0/1/2/3/4)",
    )
    order = (
        np.argsort(-val, kind="stable")
        if val.sum()
        else np.argsort(-counts, kind="stable")
    )
    val_total = val.sum()
    train_total = train.sum()
    rows = []
    for expert in order:
        material_data = ("-", "-", "-", "-")
        if counts[expert]:
            t_us, t_opp, p_us, p_opp = (column[expert] for column in means)
            material_data = (
                f"{t_us:.1f}/{t_opp:.1f}",
                f"{p_us:.1f}/{p_opp:.1f}",
                " : ".join(shares(side[expert], counts[expert]) for side in heavy),
                shares(wings[expert], counts[expert]),
            )
        rows.append(
            (
                str(expert),
                percent(counts[expert], ids.size),
                percent(val[expert], val_total),
                percent(train[expert], train_total),
                *material_data,
            )
        )

    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(row, align):
        return (
            "| "
            + " | ".join(f"{value:{align}{width}}" for value, width in zip(row, widths))
            + " |"
        )

    title = f"MOE11 routing profile. {val_total:,} validation positions, {ids.size:,} LUT contexts."
    caption = "Rows follow validation traffic when available. Train is recent primary traffic. Material and wing fields weight LUT contexts equally."
    return "\n".join(
        (
            title,
            caption,
            border,
            line(headers, "^"),
            border,
            *(line(row, ">") for row in rows),
            border,
        )
    )
