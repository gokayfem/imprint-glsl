"""Five original identities. Coordinates in the unrolled product plane."""

from math import cos, pi, sin

import numpy as np

from outline import Die


def riva():
    d = Die(218, 552)
    t = d.text
    t("S P R I T Z", 109, 86, 92, 10, "grotesk", 0.04)
    t("Riva", 109, 133, 177, 83, "italic", -0.029)
    # Swept underline
    u = np.linspace(0, 1, 180)
    x = 27 + 164 * u
    y = 234 - 3 * np.sin(2 * np.pi * u)
    d.poly(
        np.vstack(
            [np.c_[x, y], np.c_[x, y + np.sin(u * pi) ** 0.65 * (10 - 6 * u)][::-1]]
        ),
        1,
    )
    t("ARANCIA ROSSA", 109, 273, 153, 13, "grotesk", 0.06)
    t("SICILIAN BLOOD ORANGE", 109, 297, 147, 8.2, "sans", 0.085)
    # Citrus slice above a rippled horizon
    for k in range(9):
        a = np.linspace(pi + pi * (k + 0.09) / 9, pi + pi * (k + 0.91) / 9, 25)
        d.poly(
            np.vstack(
                [
                    np.c_[109 + 35 * np.cos(a), 377 + 35 * np.sin(a)],
                    np.c_[109 + 6 * np.cos(a), 377 + 6 * np.sin(a)][::-1],
                ]
            ),
            1,
        )
    a = np.linspace(pi, 2 * pi, 150)
    d.line(np.c_[109 + 40 * np.cos(a), 377 + 40 * np.sin(a)], 3, 1)
    for k in range(4):
        x = np.linspace(-51 + 5 * k, 51 - 5 * k, 180)
        d.line(
            np.c_[109 + x, 383 + k * 6 + 1.7 * np.sin(0.2 * x + 0.3 * k)],
            2.4 - k * 0.27,
        )
    t("BITTER  ·  SPARKLING", 109, 433, 141, 7.8, "sans", 0.06)
    t("330 mL   /   11.2 FL OZ", 109, 456, 139, 10, "grotesk", 0.06)
    t("LOT  07   19   /   IT", 109, 482, 93, 7.2, "boldmono", 0.04)
    return d


def veil():
    d = Die(324, 342)
    t = d.text
    # Delicate guilloche medallion of 17 crossing ovals.
    a = np.linspace(0, 2 * pi, 161)
    for z in np.arange(17) * pi / 17:
        x, y = 27 * np.cos(a), 10 * np.sin(a)
        d.line(
            np.c_[162 + x * cos(z) - y * sin(z), 73 + x * sin(z) + y * cos(z)], 1.05, 1
        )
    t("VEIL", 162, 116, 210, 54, "display", 0.10)
    t("F E U I L L E   D ’ O R", 162, 188, 148, 9, "sans", 0.026)
    t("EAU DE PARFUM", 162, 224, 120, 8.7, "sans", 0.15)
    t("75 ML    2.5 FL. OZ.", 162, 241, 107, 7.6, "grotesk", 0.115)
    return d


def relay():
    d = Die(510, 270)
    t = d.text
    # Three diagonal folded fins.
    for k in range(3):
        x = 24 + k * 20
        d.poly([[x, 80], [x + 23, 26], [x + 39, 26], [x + 16, 80]])
    t("RELAY", 115, 26, 235, 54, "focal", 0.003, align=0)
    t("02", 481, 25, 72, 37, "boldmono", -0.077, align=1)
    t("TERABYTES", 481, 72, 72, 8, "boldmono", 0.015, align=1)
    d.box(24, 102, 457, 1.7)
    t("PORTABLE SOLID STATE DRIVE", 24, 115, 216, 10, "boldmono", 0.03, align=0)
    t("R–20   /   FIELD SERIES", 481, 115, 185, 10, "boldmono", 0.02, align=1)
    d.box(24, 136, 457, 1.3)
    t("USB 3.2 GEN 2×2", 24, 162, 148, 13, "grotesk", 0.01, align=0)
    t("20 Gbps   /   USB-C", 24, 187, 139, 11, "boldmono", 0, align=0)
    t("INPUT  5 V  DC  1.5 A", 24, 211, 148, 8.8, "mono", 0, align=0)
    t("MADE IN JAPAN", 24, 230, 96, 8, "mono", 0, align=0)
    t("S/N    RY02–K9–004831", 481, 163, 171, 10, "boldmono", 0.02, align=1)
    # UPC-A encoding of a sample number, including module widths and check digit.
    L = [
        "0001101",
        "0011001",
        "0010011",
        "0111101",
        "0100011",
        "0110001",
        "0101111",
        "0111011",
        "0110111",
        "0001011",
    ]
    data = "04815200204"
    data += str(
        -sum(int(n) * (3 if j % 2 == 0 else 1) for j, n in enumerate(data)) % 10
    )
    bits = (
        "101"
        + "".join(L[int(n)] for n in data[:6])
        + "01010"
        + "".join(L[int(n)] for n in data[6:]).translate(str.maketrans("01", "10"))
        + "101"
    )
    for k, digit in enumerate(bits):
        if digit == "1":
            d.box(310 + 1.8 * k, 186, 1.8, 34 if k in [0, 2, 46, 48, 92, 94] else 31)
    t("0  48152   00204  " + data[-1], 481, 228, 171, 10, "boldmono", 0.12, align=1)
    # Precision alignment symbol
    for k in [0, 1, 2, 3]:
        a = np.linspace(0.12 + pi * k / 2, pi * (k + 1) / 2 - 0.12, 40)
        d.line(np.c_[241 + 16 * np.cos(a), 200 + 16 * np.sin(a)], 1.9)
    d.box(218, 199.1, 46, 1.8)
    d.box(240.1, 177, 1.8, 46)
    return d


def nival():
    d = Die(178, 484)
    t = d.text
    t("Nival", 89, 66, 148, 44, "grotesk", -0.032)
    t("ALPINE  SKIN  LAB", 89, 126, 131, 8.5, "sans", 0.11)
    # Topographic ridge lines
    x = np.linspace(-66, 66, 201)
    for k in range(14):
        y = 244 + k * 5.0
        v = y - (1 - k / 15) * (
            43 * np.exp(-(((x - 13 + k * 1.7) / 18) ** 2))
            + 19 * np.exp(-(((x + 22 + k) / 13) ** 2))
            + 9 * np.exp(-(((x - 40) / 11) ** 2))
            + 7 * np.cos((x - k * 1.3) / 17)
        )
        d.line(np.c_[89 + x, v], 1.7, 1)
    t("04    /    REPAIR", 89, 172, 101, 9, "boldmono", 0.02)
    t("HAND BALM", 89, 342, 121, 13, "grotesk", 0.01)
    t("BAUME MAINS", 89, 367, 106, 8.3, "sans", 0.08)
    t("GLYCERIN  +  OAT", 89, 392, 114, 7.4, "boldmono", 0.015)
    d.box(40, 412, 98, 1.15)
    t("60 mL   2.0 FL OZ", 89, 426, 108, 9.5, "grotesk", 0.045)
    return d


def oru():
    d = Die(248, 490)
    t = d.text
    t("S I N G L E   O R I G I N", 124, 43, 148, 8.3, "grotesk", 0.025)
    t("Oru", 124, 80, 165, 72, "roman", 0.002)
    # A red sun over contour-engraved tea fields. White space separates the ridges.
    d.circle(147, 225, 29, 1)
    x = np.linspace(-85, 85, 280)
    for k in range(17):
        u = k / 16
        y = (
            262
            + u * 66
            + np.sin(x * 0.032 + 2.3 * u) * 19 * (1 - u * 0.64)
            + np.cos(x * 0.065 - 2 * u) * 5
        )
        y -= 10 * np.exp(-(((x + 26) / 19) ** 2)) * (1 - u)
        keep = x * x + ((y - 274) / 0.83) ** 2 < 83**2
        d.line(np.c_[124 + x[keep], y[keep]], 1.38 + u * 0.35)
    t("H O J I C H A", 124, 362, 157, 15, "sb", 0)
    t("ROASTED GREEN TEA", 124, 395, 151, 9, "sans", 0.123)
    t("UJI   /   KYOTO   /   JAPAN", 124, 416, 145, 7.1, "boldmono", 0.02)
    t("50 g    ·    1.76 OZ", 124, 444, 105, 9.3, "grotesk", 0.08)
    return d


designs = [None, riva, veil, relay, nival, oru]
