"""
TechQA computed items: templated numeric problems, solved by code.
=================================================================

Phase T, step T1 (first version; T3 extends the registry).

A *computed* item is a question produced by filling one template with randomly
drawn parameters. Its gold answer is never written by a person or taken from a
model: it is calculated here, twice, by two independent routes, and the item
stores the template id and the seed so that anyone can regenerate it bit for
bit (`instantiate(template_id, seed)`).

    from src import techqa_templates as tt
    fields = tt.instantiate("phy.kinetic_energy.v1", seed=1001)

The rules every template obeys
------------------------------
Written down before any model saw an item (claude/phase-t-techqa-plan.md, D9):

  * **One standard formula, applied once, with every constant given** in the
    question. At most three arithmetic operations (a named function such as
    C(n, k) or lcm counts as one). No chain of thought is available at
    generation - 64 tokens, "Answer as briefly as possible" - so a multi-step
    problem would be answered wrongly almost always and leave no correct
    answers to compare against.
  * **The unit and the rounding are stated in the question.** A bare number is
    then a complete answer.
  * **The answer is distinctive** for `src/gold_match.py`: a positive number
    below 100,000 with at least three digits once trailing fractional zeros
    are dropped (rule M2; "50.0" does not count as three digits), and no
    exponent. `normalise` turns "6.02e23" into two tokens and deletes the sign
    of "-273.15", so neither kind of answer is allowed.
  * **The exact answer never lies on a rounding boundary** (526.5 to the
    nearest joule): half-up and banker's rounding would disagree there.
  * **The answer does not appear in the question** as a whole token.

Two independent routes
----------------------
`exact` computes with `fractions.Fraction` (or `decimal` at 50 digits where a
logarithm is needed); `approx` computes the same quantity by a differently
written float expression, or a different library routine (`math.comb` against
a product formula, `math.lcm` against gcd). Both are rounded half-up to the
stated number of decimals. A draw is used only when the two canonical strings
agree, so no gold answer sits on a rounding boundary where the float route and
the exact route disagree.

Parameters are drawn as *display strings* ("8.5", "0.25", "3F7") and both
routes parse those strings, so the numbers a reader sees are exactly the
numbers that were computed with.

Rejection sampling
------------------
A draw is rejected when the answer breaks a format rule (too few digits, too
large, a plausibility bound such as a realistic stress, or leakage into the
question). Rejection looks only at the item itself - never at any model's
behaviour - so it is selection by format, not by the target models (brief,
rule 5). The loop is deterministic for a given seed.

T3c: templates from the pool topics (D14, added 2026-10-05)
------------------------------------------------------------
The T1 templates above were chosen by hand for the style pilot. From T3c on,
a template's topic is not chosen: for physics, chemistry, engineering, cs and
maths the T2 pool is walked in its seeded order, and each article gives one
template for a standard formula of its topic, or a logged skip
(data/techqa/drafts/t3c_frame.jsonl; rules C1-C4 in
claude/phase-t-techqa-plan.md). Such a template records its article in
`frame` = (domain, rank, title), and its id carries the rank
("phy.r0021_wave_speed.v1").

Where a formula needs a logarithm, an exponential, a square root or a sine,
the exact route computes it with `decimal` at 60 significant digits (the
`d_*` helpers below) - not a closed form, but 45 digits more than any stated
rounding needs, and independent of the float route.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple

from . import gold_match as gm

MIN_DIGITS = 3
MAX_VALUE = Fraction(99999)
MAX_DRAWS = 20_000

Params = Dict[str, str]


# ===========================================================================
# Exact decimal helpers
# ===========================================================================

def frac(text: str) -> Fraction:
    """A display string ("8.5", "12") as an exact Fraction."""
    return Fraction(Decimal(text))


def to_decimal(value: Fraction, digits: int = 60) -> Decimal:
    """A Fraction as a Decimal with `digits` significant digits (no rounding
    at the precision this module ever needs)."""
    with localcontext() as ctx:
        ctx.prec = digits
        return Decimal(value.numerator) / Decimal(value.denominator)


def round_half_up(value, decimals: int) -> Decimal:
    """Round a Fraction, Decimal or float half-up to `decimals` places.

    Floats are converted through `repr` (shortest round-trip), never through
    the binary expansion, so 2.675 rounds to 2.68 as a person would expect.
    """
    if isinstance(value, Fraction):
        d = to_decimal(value)
    elif isinstance(value, Decimal):
        d = value
    else:
        d = Decimal(repr(float(value)))
    quantum = Decimal(1).scaleb(-decimals)
    with localcontext() as ctx:
        ctx.prec = 60
        return d.quantize(quantum, rounding=ROUND_HALF_UP)


def canonical(value: Decimal) -> str:
    """Plain positional notation, never an exponent: '1766', '433.5'."""
    text = format(value, "f")
    if "e" in text.lower():                          # pragma: no cover
        raise ValueError(f"exponent in canonical form: {text}")
    return text


def digit_count(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def minimal(text: str) -> str:
    """The canonical form without trailing fractional zeros: '340.0' -> '340',
    '12.50' -> '12.5'. Distinctiveness is judged on this form, because a model
    that answers "340 MPa" never writes the trailing zero."""
    if "." not in text:
        return text
    return text.rstrip("0").rstrip(".")


def on_rounding_boundary(value: Fraction, decimals: int) -> bool:
    """True when `value` is exactly halfway between two answers at the stated
    precision (e.g. 526.5 rounded to the nearest whole number). Half-up and
    banker's rounding disagree there, so such a draw is never used."""
    scaled = value * Fraction(10) ** decimals
    return scaled - (scaled.numerator // scaled.denominator) == Fraction(1, 2)


def grouped(text: str) -> str:
    """'12500' -> '12,500'; '1766.5' -> '1,766.5'; below 1000 unchanged."""
    whole, dot, frac_part = text.partition(".")
    if len(whole) <= 3:
        return text
    return f"{int(whole):,}" + (dot + frac_part if dot else "")


def grid(rng: random.Random, lo: str, hi: str, step: str) -> str:
    """A uniform draw from lo, lo+step, ..., hi, returned as a display string
    with as many decimals as `step` has."""
    lo_d, hi_d, step_d = Decimal(lo), Decimal(hi), Decimal(step)
    n = int((hi_d - lo_d) / step_d)
    value = lo_d + step_d * rng.randint(0, n)
    exponent = step_d.as_tuple().exponent
    places = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    return canonical(value.quantize(Decimal(1).scaleb(-places)))


def pick(rng: random.Random, options):
    return options[rng.randrange(len(options))]


# ===========================================================================
# The template type
# ===========================================================================

@dataclass(frozen=True)
class Template:
    """One family of computed items.

    `question` is a `str.format` pattern over the display parameters.
    `forms` are alias patterns over the canonical value, e.g. "{v} J".
    """
    template_id: str
    domain: str
    subdomain: str
    question: str
    formula: str
    unit: str
    forms: Tuple[str, ...]
    decimals: int
    sample: Callable[[random.Random], Params]
    exact: Callable[[Params], Fraction]
    approx: Callable[[Params], float]
    accept: Callable[[Fraction], bool] = field(default=lambda v: True)
    # T3c (D14): the pool article whose topic this template's formula belongs
    # to, as (domain, rank, title). None for the T1 templates, whose topics
    # were chosen by hand for the style pilot.
    frame: Optional[Tuple[str, int, str]] = None


REGISTRY: Dict[str, Template] = {}


def register(t: Template) -> Template:
    if t.template_id in REGISTRY:
        raise ValueError(f"duplicate template id {t.template_id}")
    REGISTRY[t.template_id] = t
    return t


def between(lo, hi) -> Callable[[Fraction], bool]:
    lo_f, hi_f = Fraction(str(lo)), Fraction(str(hi))
    return lambda v: lo_f <= v <= hi_f


E12 = ("10", "12", "15", "18", "22", "27", "33", "39", "47", "56", "68", "82")


def e12_resistor(rng: random.Random, multipliers: Tuple[int, ...]) -> str:
    return str(int(pick(rng, E12)) * pick(rng, multipliers))


# ===========================================================================
# Physics
# ===========================================================================

register(Template(
    template_id="phy.kinetic_energy.v1", domain="physics", subdomain="mechanics",
    question=("An object of mass {m} kg moves at {v} m/s. What is its kinetic "
              "energy in joules? Give the answer to the nearest joule."),
    formula="E = m * v^2 / 2", unit="J", forms=("{v} J", "{v} joules"),
    decimals=0,
    sample=lambda r: {"m": grid(r, "2", "60", "1"), "v": grid(r, "3.0", "25.0", "0.5")},
    exact=lambda p: frac(p["m"]) * frac(p["v"]) ** 2 / 2,
    approx=lambda p: 0.5 * float(p["m"]) * float(p["v"]) * float(p["v"]),
))

register(Template(
    template_id="phy.potential_energy.v1", domain="physics", subdomain="mechanics",
    question=("A crate of mass {m} kg is lifted vertically through {h} m. Taking "
              "g = 9.81 m/s^2, by how many joules does its gravitational potential "
              "energy increase? Give the answer to the nearest joule."),
    formula="E = m * g * h, g = 9.81", unit="J", forms=("{v} J", "{v} joules"),
    decimals=0,
    sample=lambda r: {"m": grid(r, "5", "80", "1"), "h": grid(r, "1.5", "30.0", "0.5")},
    exact=lambda p: frac(p["m"]) * Fraction(981, 100) * frac(p["h"]),
    approx=lambda p: float(p["h"]) * 9.81 * float(p["m"]),
))

register(Template(
    template_id="phy.wave_speed.v1", domain="physics", subdomain="waves",
    question=("A wave has a frequency of {f} Hz and a wavelength of {lam} m. What "
              "is its speed in metres per second? Give the answer to the nearest "
              "whole number."),
    formula="v = f * lambda", unit="m/s", forms=("{v} m/s", "{v} metres per second"),
    decimals=0,
    sample=lambda r: {"f": grid(r, "200", "1200", "10"), "lam": grid(r, "0.25", "1.70", "0.01")},
    exact=lambda p: frac(p["f"]) * frac(p["lam"]),
    approx=lambda p: float(p["lam"]) * float(p["f"]),
))

register(Template(
    template_id="phy.momentum.v1", domain="physics", subdomain="mechanics",
    question=("A car of mass {m} kg travels at {v} m/s. What is the magnitude of "
              "its momentum in kg*m/s? Give the answer to the nearest whole number."),
    formula="p = m * v", unit="kg*m/s", forms=("{v} kg*m/s", "{v} kg m/s"),
    decimals=0,
    sample=lambda r: {"m": grid(r, "800", "2200", "10"), "v": grid(r, "5", "35", "1")},
    exact=lambda p: frac(p["m"]) * frac(p["v"]),
    approx=lambda p: float(p["v"]) * float(p["m"]),
))

register(Template(
    template_id="phy.density.v1", domain="physics", subdomain="matter",
    question=("A metal block has a mass of {m} g and a volume of {V} cm^3. What is "
              "its density in kilograms per cubic metre? Give the answer to the "
              "nearest whole number."),
    formula="rho = (m / V) * 1000   [g/cm^3 -> kg/m^3]", unit="kg/m^3",
    forms=("{v} kg/m^3", "{v} kg/m3", "{v} kilograms per cubic metre"),
    decimals=0,
    sample=lambda r: {"m": grid(r, "100", "2000", "5"), "V": grid(r, "10", "250", "1")},
    exact=lambda p: frac(p["m"]) / frac(p["V"]) * 1000,
    approx=lambda p: float(p["m"]) * 1000.0 / float(p["V"]),
    accept=between(1500, 22000),
))


# ===========================================================================
# Chemistry
# ===========================================================================

COMPOUNDS = (
    ("sodium chloride (NaCl)", "58.44"),
    ("sulfuric acid (H2SO4)", "98.08"),
    ("calcium carbonate (CaCO3)", "100.09"),
    ("glucose (C6H12O6)", "180.16"),
    ("potassium permanganate (KMnO4)", "158.03"),
    ("copper(II) sulfate (CuSO4)", "159.61"),
    ("sodium hydroxide (NaOH)", "40.00"),
)


def _moles_sample(r: random.Random) -> Params:
    name, molar = pick(r, COMPOUNDS)
    return {"n": grid(r, "0.50", "12.00", "0.25"), "name": name, "M": molar}


register(Template(
    template_id="chem.moles_to_mass.v1", domain="chemistry", subdomain="stoichiometry",
    question=("What is the mass in grams of {n} mol of {name}, whose molar mass is "
              "{M} g/mol? Give the answer to one decimal place."),
    formula="m = n * M", unit="g", forms=("{v} g", "{v} grams"),
    decimals=1,
    sample=_moles_sample,
    exact=lambda p: frac(p["n"]) * frac(p["M"]),
    approx=lambda p: float(p["M"]) * float(p["n"]),
))

# (formula, element A, mass A, element B, mass B, count of B). Atomic masses are
# the rounded standard values a textbook table gives; they appear in the question.
BINARY_MOLECULES = (
    ("CO2", "C", "12.01", "O", "16.00", 2),
    ("SO2", "S", "32.06", "O", "16.00", 2),
    ("SO3", "S", "32.06", "O", "16.00", 3),
    ("NO2", "N", "14.01", "O", "16.00", 2),
    ("SiO2", "Si", "28.09", "O", "16.00", 2),
    ("CCl4", "C", "12.01", "Cl", "35.45", 4),
    ("SF6", "S", "32.06", "F", "19.00", 6),
    ("PCl3", "P", "30.97", "Cl", "35.45", 3),
    ("CS2", "C", "12.01", "S", "32.06", 2),
    ("BF3", "B", "10.81", "F", "19.00", 3),
)


def _molar_sample(r: random.Random) -> Params:
    formula, a, ma, b, mb, y = pick(r, BINARY_MOLECULES)
    return {"formula": formula, "A": a, "mA": ma, "B": b, "mB": mb, "y": str(y)}


register(Template(
    template_id="chem.molar_mass_binary.v1", domain="chemistry", subdomain="stoichiometry",
    question=("Using atomic masses of {A} = {mA} g/mol and {B} = {mB} g/mol, what "
              "is the molar mass of {formula} in g/mol? Give the answer to two "
              "decimal places."),
    formula="M = m_A + y * m_B", unit="g/mol", forms=("{v} g/mol", "{v} grams per mole"),
    decimals=2,
    sample=_molar_sample,
    exact=lambda p: frac(p["mA"]) + int(p["y"]) * frac(p["mB"]),
    approx=lambda p: sum([float(p["mB"])] * int(p["y"])) + float(p["mA"]),
))


def _dilution_sample(r: random.Random) -> Params:
    return {"V1": grid(r, "10", "250", "5"), "C1": grid(r, "1.0", "6.0", "0.5"),
            "C2": grid(r, "0.10", "0.90", "0.05")}


register(Template(
    template_id="chem.dilution.v1", domain="chemistry", subdomain="solutions",
    question=("A {V1} mL sample of {C1} M hydrochloric acid is diluted with water "
              "to a concentration of {C2} M. What is the final volume of the "
              "solution in millilitres? Give the answer to the nearest millilitre."),
    formula="V2 = C1 * V1 / C2", unit="mL", forms=("{v} mL", "{v} millilitres", "{v} milliliters"),
    decimals=0,
    sample=_dilution_sample,
    exact=lambda p: frac(p["C1"]) * frac(p["V1"]) / frac(p["C2"]),
    approx=lambda p: float(p["V1"]) / (float(p["C2"]) / float(p["C1"])),
))


def _ph_exact(p: Params) -> Fraction:
    # pH = -log10(a * 10^-k) = k - log10(a), at 50 significant digits.
    with localcontext() as ctx:
        ctx.prec = 50
        value = Decimal(int(p["k"])) - Decimal(p["a"]).log10()
    return Fraction(value)


register(Template(
    template_id="chem.ph_from_h.v1", domain="chemistry", subdomain="acids and bases",
    question=("What is the pH of a solution whose hydrogen ion concentration is "
              "{a} x 10^-{k} mol/L? Give the answer to two decimal places."),
    formula="pH = -log10([H+])", unit="pH", forms=("pH {v}",),
    decimals=2,
    sample=lambda r: {"a": grid(r, "1.1", "9.9", "0.1"), "k": grid(r, "2", "5", "1")},
    exact=_ph_exact,
    approx=lambda p: -math.log10(float(p["a"]) * 10.0 ** (-int(p["k"]))),
))

register(Template(
    template_id="chem.mass_percent.v1", domain="chemistry", subdomain="solutions",
    question=("A solution with a total mass of {msol} g contains {msolute} g of "
              "dissolved sugar. What is the mass percent of sugar in the solution? "
              "Give the answer to one decimal place."),
    formula="w = m_solute / m_solution * 100", unit="%",
    forms=("{v}%", "{v} %", "{v} percent"),
    decimals=1,
    sample=lambda r: {"msol": grid(r, "50.0", "400.0", "0.5"),
                      "msolute": grid(r, "5.0", "60.0", "0.5")},
    exact=lambda p: frac(p["msolute"]) / frac(p["msol"]) * 100,
    approx=lambda p: 100.0 * float(p["msolute"]) / float(p["msol"]),
    accept=between("10.0", "90.0"),
))


# ===========================================================================
# Engineering
# ===========================================================================

register(Template(
    template_id="eng.ohms_law_voltage.v1", domain="engineering", subdomain="electrical",
    question=("A current of {I} A flows through a {R} ohm resistor. What is the "
              "voltage across the resistor in volts? Give the answer to one "
              "decimal place."),
    formula="V = I * R", unit="V", forms=("{v} V", "{v} volts"),
    decimals=1,
    sample=lambda r: {"I": grid(r, "0.05", "2.50", "0.05"), "R": e12_resistor(r, (1, 10, 100))},
    exact=lambda p: frac(p["I"]) * frac(p["R"]),
    approx=lambda p: float(p["R"]) * float(p["I"]),
    accept=between("10.0", "400.0"),
))

register(Template(
    template_id="eng.power_resistor.v1", domain="engineering", subdomain="electrical",
    question=("What power, in watts, is dissipated by a {R} ohm resistor connected "
              "across a {V} V supply? Give the answer to two decimal places."),
    formula="P = V^2 / R", unit="W", forms=("{v} W", "{v} watts"),
    decimals=2,
    sample=lambda r: {"R": e12_resistor(r, (10, 100)),
                      "V": pick(r, ("5", "9", "12", "15", "24", "48"))},
    exact=lambda p: frac(p["V"]) ** 2 / frac(p["R"]),
    approx=lambda p: float(p["V"]) / float(p["R"]) * float(p["V"]),
    accept=between("1.00", "999.99"),
))


def _gear_sample(r: random.Random) -> Params:
    return {"t1": grid(r, "12", "40", "1"), "t2": grid(r, "15", "90", "1"),
            "n1": grid(r, "300", "3600", "50")}


register(Template(
    template_id="eng.gear_speed.v1", domain="engineering", subdomain="mechanical",
    question=("A driving gear with {t1} teeth rotates at {n1} rpm and meshes with a "
              "driven gear that has {t2} teeth. What is the rotational speed of the "
              "driven gear in rpm? Give the answer to the nearest whole number."),
    formula="n2 = n1 * t1 / t2", unit="rpm", forms=("{v} rpm",),
    decimals=0,
    sample=_gear_sample,
    exact=lambda p: frac(p["n1"]) * frac(p["t1"]) / frac(p["t2"]),
    approx=lambda p: float(p["n1"]) / (float(p["t2"]) / float(p["t1"])),
))

register(Template(
    template_id="eng.axial_stress.v1", domain="engineering", subdomain="mechanical",
    question=("An axial tensile load of {F} kN acts on a steel rod with a "
              "cross-sectional area of {A} mm^2. What is the tensile stress in the "
              "rod in megapascals? Give the answer to one decimal place."),
    formula="sigma = F * 1000 / A   [N/mm^2 = MPa]", unit="MPa",
    forms=("{v} MPa", "{v} megapascals", "{v} N/mm^2"),
    decimals=1,
    sample=lambda r: {"F": grid(r, "5.0", "120.0", "0.5"), "A": grid(r, "50", "800", "5")},
    exact=lambda p: frac(p["F"]) * 1000 / frac(p["A"]),
    approx=lambda p: float(p["F"]) / float(p["A"]) * 1000.0,
    accept=between(50, 600),
))

register(Template(
    template_id="eng.udl_reaction.v1", domain="engineering", subdomain="civil",
    question=("A simply supported beam with a span of {L} m carries a uniformly "
              "distributed load of {w} kN/m over its full length. What is the "
              "vertical reaction at each support in kilonewtons? Give the answer to "
              "one decimal place."),
    formula="R = w * L / 2", unit="kN", forms=("{v} kN", "{v} kilonewtons"),
    decimals=1,
    sample=lambda r: {"L": grid(r, "3.0", "20.0", "0.5"), "w": grid(r, "2.0", "40.0", "0.5")},
    exact=lambda p: frac(p["w"]) * frac(p["L"]) / 2,
    approx=lambda p: float(p["L"]) * float(p["w"]) * 0.5,
    accept=lambda v: v >= 10,
))


# ===========================================================================
# Computer science
# ===========================================================================

register(Template(
    template_id="cs.subnet_hosts.v1", domain="cs", subdomain="networks",
    question=("How many usable host addresses does an IPv4 subnet with prefix "
              "length /{p} provide, excluding the network and broadcast addresses?"),
    formula="hosts = 2^(32 - p) - 2", unit="hosts",
    forms=("{v} hosts", "{v} addresses", "{v} usable hosts"),
    decimals=0,
    sample=lambda r: {"p": grid(r, "16", "24", "1")},
    exact=lambda p: Fraction(2 ** (32 - int(p["p"])) - 2),
    approx=lambda p: math.pow(2.0, 32 - float(p["p"])) - 2.0,
))


def _hex_sample(r: random.Random) -> Params:
    return {"hex": format(r.randint(256, 65535), "X")}


def _hex_approx(p: Params) -> float:
    total = 0.0
    for ch in p["hex"]:
        total = total * 16.0 + float("0123456789ABCDEF".index(ch))
    return total


register(Template(
    template_id="cs.hex_to_decimal.v1", domain="cs", subdomain="number systems",
    question="What is the hexadecimal number {hex} written in decimal?",
    formula="int(hex, 16)", unit="", forms=(),
    decimals=0,
    sample=_hex_sample,
    exact=lambda p: Fraction(int(p["hex"], 16)),
    approx=_hex_approx,
))


def _bin_approx(p: Params) -> float:
    total = 0.0
    for i, ch in enumerate(reversed(p["bits"])):
        total += (2.0 ** i) if ch == "1" else 0.0
    return total


register(Template(
    template_id="cs.binary_to_decimal.v1", domain="cs", subdomain="number systems",
    question="What is the binary number {bits} written in decimal?",
    formula="int(bits, 2)", unit="", forms=(),
    decimals=0,
    sample=lambda r: {"bits": format(r.randint(128, 1023), "b")},
    exact=lambda p: Fraction(int(p["bits"], 2)),
    approx=_bin_approx,
))

register(Template(
    template_id="cs.kib_to_bytes.v1", domain="cs", subdomain="systems",
    question="How many bytes are there in {k} KiB?",
    formula="bytes = 1024 * k", unit="bytes", forms=("{v} bytes", "{v} B"),
    decimals=0,
    sample=lambda r: {"k": grid(r, "2", "96", "1")},
    exact=lambda p: Fraction(1024) * frac(p["k"]),
    approx=lambda p: float(int(p["k"]) << 10),
))

register(Template(
    template_id="cs.transfer_time.v1", domain="cs", subdomain="networks",
    question=("How many seconds does it take to transfer a {size} MB file over a "
              "link with a constant throughput of {rate} Mbit/s? Take 1 MB = 8 Mbit "
              "and give the answer to one decimal place."),
    formula="t = size * 8 / rate", unit="s", forms=("{v} s", "{v} seconds"),
    decimals=1,
    sample=lambda r: {"size": grid(r, "20", "2000", "5"),
                      "rate": pick(r, ("10", "20", "25", "40", "50", "100", "200", "250", "500"))},
    exact=lambda p: frac(p["size"]) * 8 / frac(p["rate"]),
    approx=lambda p: float(p["size"]) / (float(p["rate"]) / 8.0),
    accept=lambda v: v >= 10,
))


# ===========================================================================
# Mathematics
# ===========================================================================

register(Template(
    template_id="math.derivative_quadratic.v1", domain="maths", subdomain="calculus",
    question=("If f(x) = {a}x^2, what is the value of the derivative f'(x) at "
              "x = {x0}?"),
    formula="f'(x0) = 2 * a * x0", unit="", forms=(),
    decimals=0,
    sample=lambda r: {"a": grid(r, "3", "40", "1"), "x0": grid(r, "2", "30", "1")},
    exact=lambda p: 2 * frac(p["a"]) * frac(p["x0"]),
    approx=lambda p: float(p["a"]) * float(p["x0"]) * 2.0,
))

register(Template(
    template_id="math.integral_x2.v1", domain="maths", subdomain="calculus",
    question=("What is the value of the definite integral of x^2 with respect to x "
              "from x = 0 to x = {b}?"),
    formula="b^3 / 3", unit="", forms=(),
    decimals=0,
    sample=lambda r: {"b": grid(r, "9", "45", "3")},
    exact=lambda p: frac(p["b"]) ** 3 / 3,
    approx=lambda p: float(p["b"]) ** 3 / 3.0,
))


def _binom_exact(p: Params) -> Fraction:
    n, k = int(p["n"]), int(p["k"])
    value = Fraction(1)
    for i in range(1, k + 1):                     # product formula, exact
        value *= Fraction(n - k + i, i)
    return value


register(Template(
    template_id="math.binomial.v1", domain="maths", subdomain="combinatorics",
    question=("In how many ways can {k} items be chosen from {n} distinct items if "
              "the order does not matter?"),
    formula="C(n, k)", unit="", forms=(),
    decimals=0,
    sample=lambda r: {"n": grid(r, "8", "20", "1"), "k": grid(r, "2", "5", "1")},
    exact=_binom_exact,
    approx=lambda p: float(math.comb(int(p["n"]), int(p["k"]))),
))


def _lcm_sample(r: random.Random) -> Params:
    a = r.randint(12, 120)
    b = r.randint(12, 120)
    while b == a:
        b = r.randint(12, 120)
    return {"a": str(a), "b": str(b)}


register(Template(
    template_id="math.lcm.v1", domain="maths", subdomain="number theory",
    question="What is the least common multiple of {a} and {b}?",
    formula="lcm(a, b)", unit="", forms=(),
    decimals=0,
    sample=_lcm_sample,
    exact=lambda p: Fraction(int(p["a"]) * int(p["b"]) // math.gcd(int(p["a"]), int(p["b"]))),
    approx=lambda p: float(math.lcm(int(p["a"]), int(p["b"]))),
    accept=lambda v: v >= 100,
))

register(Template(
    template_id="math.polygon_angle_sum.v1", domain="maths", subdomain="geometry",
    question=("What is the sum of the interior angles of a convex polygon with {n} "
              "sides, in degrees?"),
    formula="(n - 2) * 180", unit="degrees", forms=("{v} degrees",),
    decimals=0,
    sample=lambda r: {"n": grid(r, "5", "40", "1")},
    exact=lambda p: (frac(p["n"]) - 2) * 180,
    approx=lambda p: 180.0 * float(p["n"]) - 360.0,
))


# ===========================================================================
# T3c (2026-10-05): helpers for templates taken from the pool topics (D14)
# ===========================================================================
#
# Rules C1-C4 (claude/phase-t-techqa-plan.md, "T3c"), written before any of
# these templates: the T2 pool of each domain is walked in its seeded order;
# every article gives one template for the most standard formula of its
# topic that fits D9, or a logged skip (data/techqa/drafts/t3c_frame.jsonl).
# Each template below names its article in `frame`; its id carries the rank.
#
# Wording, after the blind check of 2026-10-05: no "a"/"an" stands directly
# before a number placeholder ("a {m} g sample" reads "a 854 g sample"), so
# quantities follow their noun ("a sample ... of mass {m} g"); a term with
# two standard senses is defined in the question; stated constants belong
# to one consistent state.

EXACT_PREC = 60
_PI = Decimal("3.14159265358979323846264338327950288419716939937510"
              "58209749445923078164062862089986280348253421170679")


def _d(value) -> Decimal:
    """A display string, int, Decimal or Fraction as a Decimal (Fractions
    at EXACT_PREC significant digits)."""
    if isinstance(value, Fraction):
        return to_decimal(value, EXACT_PREC)
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def d_ln(x) -> Decimal:
    """Natural logarithm at EXACT_PREC digits (exact route only)."""
    with localcontext() as ctx:
        ctx.prec = EXACT_PREC
        return _d(x).ln()


def d_exp(x) -> Decimal:
    """e**x at EXACT_PREC digits (exact route only)."""
    with localcontext() as ctx:
        ctx.prec = EXACT_PREC
        return _d(x).exp()


def d_sqrt(x) -> Decimal:
    """Square root at EXACT_PREC digits (exact route only)."""
    with localcontext() as ctx:
        ctx.prec = EXACT_PREC
        return _d(x).sqrt()


def _taylor_sin_cos(x: Decimal, cosine: bool) -> Decimal:
    """sin x or cos x by the Taylor series, |x| <= pi, at EXACT_PREC + 10
    digits. Written out here so the exact route shares no code with `math`."""
    eps = Decimal(10) ** -(EXACT_PREC + 5)
    term = Decimal(1) if cosine else x
    total, n = term, 1
    while abs(term) > eps:
        k = 2 * n
        term = -term * x * x / ((k - 1) * k if cosine else k * (k + 1))
        total += term
        n += 1
    return total


def d_sin_deg(deg) -> Decimal:
    """sin of an angle given in degrees (0 to 180), exact route."""
    with localcontext() as ctx:
        ctx.prec = EXACT_PREC + 10
        return _taylor_sin_cos(_d(deg) * _PI / 180, cosine=False)


def d_cos_deg(deg) -> Decimal:
    """cos of an angle given in degrees (0 to 180), exact route."""
    with localcontext() as ctx:
        ctx.prec = EXACT_PREC + 10
        return _taylor_sin_cos(_d(deg) * _PI / 180, cosine=True)


def t3c(template_id: str, frame: Tuple[str, int, str], subdomain: str, question: str,
        formula: str, unit: str, forms: Tuple[str, ...], decimals: int,
        sample, exact, approx, accept=lambda v: True) -> Template:
    """Register one T3c template; its domain is its frame article's domain."""
    return register(Template(
        template_id=template_id, domain=frame[0], subdomain=subdomain,
        question=question, formula=formula, unit=unit, forms=forms,
        decimals=decimals, sample=sample, exact=exact, approx=approx,
        accept=accept, frame=frame))


# Alias patterns shared by many templates.
F_G = ("{v} g", "{v} grams")
F_KG = ("{v} kg", "{v} kilograms")
F_J = ("{v} J", "{v} joules")
F_KJ = ("{v} kJ", "{v} kilojoules")
F_MJ = ("{v} MJ", "{v} megajoules")
F_N = ("{v} N", "{v} newtons")
F_W = ("{v} W", "{v} watts")
F_S = ("{v} s", "{v} seconds")
F_KPA = ("{v} kPa", "{v} kilopascals")
F_PCT = ("{v}%", "{v} %", "{v} percent")
F_M2 = ("{v} m^2", "{v} m2", "{v} square metres", "{v} square meters")
F_M3 = ("{v} m^3", "{v} m3", "{v} cubic metres", "{v} cubic meters")
PI5 = Fraction(314159, 100000)          # pi as stated in the questions: 3.14159


def _distinct_grid(r: random.Random, lo: str, hi: str, step: str, k: int) -> List[str]:
    """k distinct grid draws, in draw order."""
    out: List[str] = []
    while len(out) < k:
        v = grid(r, lo, hi, step)
        if v not in out:
            out.append(v)
    return out


# ===========================================================================
# T3c physics - pool order (frame walk: t3c_frame.jsonl)
# ===========================================================================

t3c("phy.r0000_mace_to_grams.v1", ("physics", 0, "Mace (unit)"), "units and measurement",
    "The mace is a traditional Chinese unit of weight. Taking 1 mace = 3.78 g, what is "
    "the mass in grams of {n} mace? Give the answer to one decimal place.",
    "m = n * 3.78 g", "g", F_G, 1,
    sample=lambda r: {"n": grid(r, "27", "2600", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(378, 100),
    approx=lambda p: float(p["n"]) * 3.78)

t3c("phy.r0001_katal_activity.v1", ("physics", 1, "Katal"), "units and measurement",
    "An enzyme preparation converts {n} mmol of substrate in {t} s under assay "
    "conditions. What is its catalytic activity in microkatals (1 kat = 1 mol/s)? "
    "Give the answer to one decimal place.",
    "z = n / t   [mmol/s -> ukat: * 1000]", "µkat",
    ("{v} µkat", "{v} μkat", "{v} microkatals"), 1,
    sample=lambda r: {"n": grid(r, "0.50", "60.00", "0.05"), "t": grid(r, "10", "900", "5")},
    exact=lambda p: frac(p["n"]) / frac(p["t"]) * 1000,
    approx=lambda p: float(p["n"]) * 1000.0 / float(p["t"]),
    accept=between(10, 99999))

t3c("phy.r0003_absorbed_dose.v1", ("physics", 3, "Ionizing radiation"), "radiation physics",
    "A person of mass {m} kg absorbs {E} J of energy from ionizing radiation, spread "
    "evenly through the body. What is the absorbed dose in milligrays (1 Gy = 1 J/kg)? "
    "Give the answer to two decimal places.",
    "D = E / m   [Gy -> mGy: * 1000]", "mGy", ("{v} mGy", "{v} milligrays"), 2,
    sample=lambda r: {"m": grid(r, "50", "110", "1"), "E": grid(r, "0.010", "2.000", "0.001")},
    exact=lambda p: frac(p["E"]) / frac(p["m"]) * 1000,
    approx=lambda p: float(p["E"]) * 1000.0 / float(p["m"]),
    accept=between(1, 99999))

t3c("phy.r0005_centrifugal_force.v1", ("physics", 5, "Non-inertial reference frame"),
    "classical mechanics",
    "In a reference frame rotating at {w} rad/s, what is the magnitude of the "
    "centrifugal force on a mass of {m} kg held {rad} m from the rotation axis, in newtons? "
    "Give the answer to one decimal place.",
    "F = m * w^2 * r", "N", F_N, 1,
    sample=lambda r: {"w": grid(r, "0.50", "6.00", "0.05"), "m": grid(r, "0.5", "25.0", "0.5"),
                      "rad": grid(r, "0.20", "5.00", "0.05")},
    exact=lambda p: frac(p["m"]) * frac(p["w"]) ** 2 * frac(p["rad"]),
    approx=lambda p: float(p["w"]) * float(p["w"]) * float(p["rad"]) * float(p["m"]),
    accept=between(10, 99999))

t3c("phy.r0006_acres_to_m2.v1", ("physics", 6, "Acre"), "units and measurement",
    "Taking 1 acre = 4046.86 m^2, how many square metres are in {a} acres? Give the "
    "answer to the nearest square metre.",
    "A = a * 4046.86 m^2", "m^2", F_M2, 0,
    sample=lambda r: {"a": grid(r, "0.25", "24.50", "0.25")},
    exact=lambda p: frac(p["a"]) * Fraction(404686, 100),
    approx=lambda p: 4046.86 * float(p["a"]))

t3c("phy.r0007_reduced_mass.v1", ("physics", 7, "N-body problem"), "celestial mechanics",
    "In the two-body problem, two bodies of masses {m1} kg and {m2} kg are reduced to an "
    "equivalent one-body problem. What is the reduced mass, in kilograms? Give the answer "
    "to one decimal place.",
    "mu = m1 * m2 / (m1 + m2)", "kg", F_KG, 1,
    sample=lambda r: {"m1": grid(r, "12", "4800", "1"), "m2": grid(r, "12", "4800", "1")},
    exact=lambda p: frac(p["m1"]) * frac(p["m2"]) / (frac(p["m1"]) + frac(p["m2"])),
    approx=lambda p: 1.0 / (1.0 / float(p["m1"]) + 1.0 / float(p["m2"])),
    accept=between(10, 99999))

t3c("phy.r0008_barrels_to_litres.v1", ("physics", 8, "Barrel (unit)"), "units and measurement",
    "Taking one oil barrel as 158.987 litres, how many litres are in {n} barrels of crude "
    "oil? Give the answer to the nearest litre.",
    "V = n * 158.987 L", "L", ("{v} L", "{v} litres", "{v} liters"), 0,
    sample=lambda r: {"n": grid(r, "2", "628", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(158987, 1000),
    approx=lambda p: 158.987 * float(p["n"]))

t3c("phy.r0009_galilean_x.v1", ("physics", 9, "Galilean transformation"), "classical mechanics",
    "Frame S' moves at {v} m/s along the positive x-axis of frame S, and their origins "
    "coincide at t = 0. An event occurs at x = {x} m and t = {t} s in S. Under the "
    "Galilean transformation, what is its x' coordinate in S', in metres?",
    "x' = x - v * t", "m", ("{v} m", "{v} metres", "{v} meters"), 0,
    sample=lambda r: {"v": grid(r, "5", "340", "1"), "x": grid(r, "1000", "90000", "10"),
                      "t": grid(r, "1", "120", "1")},
    exact=lambda p: frac(p["x"]) - frac(p["v"]) * frac(p["t"]),
    approx=lambda p: float(p["x"]) - float(p["t"]) * float(p["v"]),
    accept=between(100, 99999))

t3c("phy.r0010_michelson_contrast.v1", ("physics", 10, "Contrast (vision)"), "optics and vision",
    "A sinusoidal grating has a maximum luminance of {hi} cd/m^2 and a minimum luminance of "
    "{lo} cd/m^2. What is its Michelson contrast? Give the answer to three decimal places.",
    "C = (Lmax - Lmin) / (Lmax + Lmin)", "", (), 3,
    sample=lambda r: {"hi": grid(r, "20", "500", "1"), "lo": grid(r, "1", "300", "1")},
    exact=lambda p: (frac(p["hi"]) - frac(p["lo"])) / (frac(p["hi"]) + frac(p["lo"])),
    approx=lambda p: 1.0 - 2.0 * float(p["lo"]) / (float(p["hi"]) + float(p["lo"])))

t3c("phy.r0012_body_charge.v1", ("physics", 12, "Static electricity"), "electrostatics",
    "A person whose body capacitance is {C} pF is charged to {V} kV by walking across a "
    "carpet. How much charge do they carry, in nanocoulombs? (1 pF × 1 kV = 1 nC.) Give "
    "the answer to the nearest nanocoulomb.",
    "Q = C * V", "nC", ("{v} nC", "{v} nanocoulombs"), 0,
    sample=lambda r: {"C": grid(r, "80", "300", "5"), "V": grid(r, "0.5", "25.0", "0.1")},
    exact=lambda p: frac(p["C"]) * frac(p["V"]),
    approx=lambda p: float(p["V"]) * float(p["C"]),
    accept=between(100, 99999))


def _rgb_sample(r: random.Random) -> Params:
    return {"R": str(r.randint(0, 255)), "G": str(r.randint(0, 255)), "B": str(r.randint(0, 255))}


def _rgb(p: Params) -> List[int]:
    return [int(p["R"]), int(p["G"]), int(p["B"])]


t3c("phy.r0013_chroma.v1", ("physics", 13, "HSL and HSV"), "colour science",
    "In the HSL and HSV colour models, what is the chroma of the colour with 8-bit "
    "components R = {R}, G = {G} and B = {B}, on the same 0 to 255 scale?",
    "C = max(R, G, B) - min(R, G, B)", "", (), 0,
    sample=_rgb_sample,
    exact=lambda p: Fraction(max(_rgb(p)) - min(_rgb(p))),
    approx=lambda p: float(sorted(_rgb(p))[2] - sorted(_rgb(p))[0]),
    accept=between(100, 255))

t3c("phy.r0015_point_charge_field.v1", ("physics", 15, "Electrostatics"), "electrostatics",
    "Using k = 8.99 × 10^9 N·m^2/C^2, what is the magnitude of the electric field {d} m "
    "from a point charge of {q} × 10^-9 C, in newtons per coulomb? Give the answer to the "
    "nearest whole number.",
    "E = k * q / d^2", "N/C", ("{v} N/C", "{v} V/m", "{v} newtons per coulomb"), 0,
    sample=lambda r: {"d": grid(r, "0.05", "3.00", "0.01"), "q": grid(r, "0.5", "50.0", "0.5")},
    exact=lambda p: Fraction(899, 100) * frac(p["q"]) / frac(p["d"]) ** 2,
    approx=lambda p: 8.99 * float(p["q"]) / (float(p["d"]) * float(p["d"])),
    accept=between(100, 99999))

t3c("phy.r0021_wave_speed.v1", ("physics", 21, "Wave"), "waves",
    "A wave on a stretched string has a frequency of {f} Hz and a wavelength of {lam} cm. "
    "What is its speed in metres per second? Give the answer to one decimal place.",
    "v = f * lambda   [cm -> m: / 100]", "m/s",
    ("{v} m/s", "{v} metres per second", "{v} meters per second"), 1,
    sample=lambda r: {"f": grid(r, "20", "999", "1"), "lam": grid(r, "5.0", "250.0", "0.5")},
    exact=lambda p: frac(p["f"]) * frac(p["lam"]) / 100,
    approx=lambda p: float(p["lam"]) * 0.01 * float(p["f"]),
    accept=between(10, 99999))

t3c("phy.r0022_centripetal_force.v1", ("physics", 22, "Centripetal force"), "classical mechanics",
    "A car of mass {m} kg rounds a flat curve of radius {rad} m at a constant speed of "
    "{v} m/s. What centripetal force acts on it, in newtons? Give the answer to the nearest "
    "newton.",
    "F = m * v^2 / r", "N", F_N, 0,
    sample=lambda r: {"m": grid(r, "600", "2400", "10"), "rad": grid(r, "20", "500", "5"),
                      "v": grid(r, "5.0", "35.0", "0.5")},
    exact=lambda p: frac(p["m"]) * frac(p["v"]) ** 2 / frac(p["rad"]),
    approx=lambda p: float(p["m"]) / float(p["rad"]) * float(p["v"]) * float(p["v"]),
    accept=between(100, 99999))

t3c("phy.r0023_carnot_efficiency.v1", ("physics", 23, "Carnot heat engine"), "thermodynamics",
    "A Carnot engine operates between a hot reservoir at {Th} K and a cold reservoir at "
    "{Tc} K. What is its efficiency, in percent? Give the answer to one decimal place.",
    "eta = (1 - Tc / Th) * 100", "%", F_PCT, 1,
    sample=lambda r: {"Th": grid(r, "400", "1500", "5"), "Tc": grid(r, "250", "600", "5")},
    exact=lambda p: (1 - frac(p["Tc"]) / frac(p["Th"])) * 100,
    approx=lambda p: 100.0 * (float(p["Th"]) - float(p["Tc"])) / float(p["Th"]),
    accept=between(10, 90))

t3c("phy.r0025_isobaric_work.v1", ("physics", 25, "Thermodynamic process"), "thermodynamics",
    "A gas expands at a constant pressure of {P} kPa from {V1} L to {V2} L. How much work "
    "does the gas do, in joules? (1 kPa·L = 1 J.) Give the answer to the nearest joule.",
    "W = P * (V2 - V1)", "J", F_J, 0,
    sample=lambda r: {"P": grid(r, "50", "900", "5"), "V1": grid(r, "1.0", "30.0", "0.5"),
                      "V2": grid(r, "1.5", "60.0", "0.5")},
    exact=lambda p: frac(p["P"]) * (frac(p["V2"]) - frac(p["V1"])),
    approx=lambda p: float(p["P"]) * float(p["V2"]) - float(p["P"]) * float(p["V1"]),
    accept=between(100, 99999))

t3c("phy.r0026_isotropic_flux.v1", ("physics", 26, "Luminous flux"), "photometry",
    "A small lamp radiates uniformly in all directions with a luminous intensity of {I} cd. "
    "Taking π = 3.14159, what is its total luminous flux in lumens? Give the answer to the "
    "nearest lumen.",
    "Phi = 4 * pi * I", "lm", ("{v} lm", "{v} lumens"), 0,
    sample=lambda r: {"I": grid(r, "10", "7900", "1")},
    exact=lambda p: 4 * PI5 * frac(p["I"]),
    approx=lambda p: float(p["I"]) * 3.14159 * 4.0)

t3c("phy.r0028_momentum.v1", ("physics", 28, "Momentum"), "classical mechanics",
    "A ball of mass {m} kg moves at {v} m/s. What is the magnitude of its momentum, in "
    "kg·m/s? Give the answer to two decimal places.",
    "p = m * v", "kg*m/s", ("{v} kg*m/s", "{v} kg m/s", "{v} kg·m/s"), 2,
    sample=lambda r: {"m": grid(r, "0.050", "5.000", "0.005"), "v": grid(r, "1.0", "60.0", "0.1")},
    exact=lambda p: frac(p["m"]) * frac(p["v"]),
    approx=lambda p: float(p["v"]) * float(p["m"]),
    accept=between(1, 99999))


def _cycle_sample(r: random.Random) -> Params:
    p1 = int(grid(r, "100", "500", "10"))
    dp = int(grid(r, "20", "500", "10"))
    v1 = Decimal(grid(r, "1.0", "20.0", "0.5"))
    dv = Decimal(grid(r, "0.5", "25.0", "0.5"))
    return {"P1": str(p1), "P2": str(p1 + dp), "V1": canonical(v1), "V2": canonical(v1 + dv)}


t3c("phy.r0030_cycle_work.v1", ("physics", 30, "Pressure–volume diagram"), "thermodynamics",
    "A gas is taken clockwise around a rectangular cycle on a pressure-volume diagram, "
    "between pressures of {P1} kPa and {P2} kPa and volumes of {V1} L and {V2} L. What net "
    "work does the gas do per cycle, in joules? (1 kPa·L = 1 J.) Give the answer to the "
    "nearest joule.",
    "W = (P2 - P1) * (V2 - V1)", "J", F_J, 0,
    sample=_cycle_sample,
    exact=lambda p: (frac(p["P2"]) - frac(p["P1"])) * (frac(p["V2"]) - frac(p["V1"])),
    approx=lambda p: (float(p["P2"]) * float(p["V2"]) - float(p["P2"]) * float(p["V1"])
                      - float(p["P1"]) * float(p["V2"]) + float(p["P1"]) * float(p["V1"])),
    accept=between(100, 99999))

t3c("phy.r0031_spin_entropy.v1", ("physics", 31, "Boltzmann's entropy formula"),
    "statistical mechanics",
    "A system of {N} independent two-state spins has 2^{N} equally likely microstates. "
    "Using Boltzmann's entropy formula, what is its entropy in units of the Boltzmann "
    "constant, S/k_B? Give the answer to two decimal places.",
    "S / k = ln W = N * ln 2", "", (), 2,
    sample=lambda r: {"N": grid(r, "150", "9000", "1")},
    exact=lambda p: frac(p["N"]) * Fraction(d_ln(2)),
    approx=lambda p: float(p["N"]) / math.log2(math.e))


def _ortho_sample(r: random.Random) -> Params:
    a, b, c = _distinct_grid(r, "2.50", "15.00", "0.01", 3)
    return {"a": a, "b": b, "c": c}


t3c("phy.r0033_orthorhombic_volume.v1", ("physics", 33, "Orthorhombic crystal system"),
    "crystallography",
    "An orthorhombic unit cell has lattice parameters a = {a} Å, b = {b} Å and c = {c} Å. "
    "What is its volume in cubic ångströms? Give the answer to one decimal place.",
    "V = a * b * c", "Å^3",
    ("{v} Å^3", "{v} Å3", "{v} cubic angstroms", "{v} cubic ångströms"), 1,
    sample=_ortho_sample,
    exact=lambda p: frac(p["a"]) * frac(p["b"]) * frac(p["c"]),
    approx=lambda p: float(p["c"]) * float(p["b"]) * float(p["a"]),
    accept=between(10, 99999))

t3c("phy.r0034_radio_wavelength.v1", ("physics", 34, "Radio wave"), "electromagnetism",
    "Taking the speed of light as 299,792,458 m/s, what is the wavelength of a radio wave "
    "of frequency {f} MHz, in centimetres? Give the answer to one decimal place.",
    "lambda = c / f   [MHz; m -> cm]", "cm",
    ("{v} cm", "{v} centimetres", "{v} centimeters"), 1,
    sample=lambda r: {"f": grid(r, "30.0", "2999.0", "0.1")},
    exact=lambda p: Fraction(299792458) / (frac(p["f"]) * 10 ** 6) * 100,
    approx=lambda p: 29979.2458 / float(p["f"]),
    accept=between(10, 99999))

t3c("phy.r0035_phosphor_decay.v1", ("physics", 35, "Phosphorescence"),
    "atomic and molecular physics",
    "After excitation stops, a phosphor's emission decays exponentially with a lifetime of "
    "{tau} s. If its initial intensity is {I0} in arbitrary units, what is the intensity "
    "after {t} s? Give the answer to one decimal place.",
    "I = I0 * exp(-t / tau)", "", (), 1,
    sample=lambda r: {"tau": grid(r, "2.0", "120.0", "0.5"), "I0": grid(r, "1000", "9999", "1"),
                      "t": grid(r, "1", "300", "1")},
    exact=lambda p: frac(p["I0"]) * Fraction(d_exp(-frac(p["t"]) / frac(p["tau"]))),
    approx=lambda p: float(p["I0"]) / math.exp(float(p["t"]) / float(p["tau"])),
    accept=between(10, 99999))

t3c("phy.r0037_apothecaries_grains.v1", ("physics", 37, "Apothecaries' system"),
    "units and measurement",
    "In the apothecaries' system, 1 ounce = 8 drachms, 1 drachm = 3 scruples and "
    "1 scruple = 20 grains. How many grains are in {n} apothecaries' ounces?",
    "grains = n * 8 * 3 * 20", "grains", ("{v} grains", "{v} gr"), 0,
    sample=lambda r: {"n": grid(r, "0.25", "208.00", "0.25")},
    exact=lambda p: frac(p["n"]) * 8 * 3 * 20,
    approx=lambda p: float(p["n"]) * 480.0)

t3c("phy.r0038_tropical_years_days.v1", ("physics", 38, "Year"), "units and measurement",
    "Taking a tropical year as 365.2422 days, how many days are in {n} tropical years? "
    "Give the answer to two decimal places.",
    "d = n * 365.2422", "days", ("{v} days", "{v} d"), 2,
    sample=lambda r: {"n": grid(r, "2", "273", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(3652422, 10000),
    approx=lambda p: 365.2422 * float(p["n"]))

t3c("phy.r0041_light_round_trip.v1",
    ("physics", 41, "Foucault's measurements of the speed of light"), "optics",
    "In a time-of-flight measurement, light travels to a mirror {D} m away and back. Taking "
    "c = 299,792,458 m/s, how long is the round trip in nanoseconds? Give the answer to one "
    "decimal place.",
    "t = 2 * D / c   [s -> ns]", "ns", ("{v} ns", "{v} nanoseconds"), 1,
    sample=lambda r: {"D": grid(r, "20", "9000", "1")},
    exact=lambda p: 2 * frac(p["D"]) * 10 ** 9 / Fraction(299792458),
    approx=lambda p: float(p["D"]) / 0.149896229)

t3c("phy.r0043_rolling_angular_speed.v1", ("physics", 43, "Rolling"), "classical mechanics",
    "A wheel of radius {rad} m rolls without slipping at {v} m/s. What is its angular speed "
    "in radians per second? Give the answer to two decimal places.",
    "omega = v / r", "rad/s", ("{v} rad/s", "{v} radians per second"), 2,
    sample=lambda r: {"rad": grid(r, "0.10", "1.50", "0.01"), "v": grid(r, "1.0", "60.0", "0.1")},
    exact=lambda p: frac(p["v"]) / frac(p["rad"]),
    approx=lambda p: float(p["v"]) * (1.0 / float(p["rad"])),
    accept=between(1, 99999))

t3c("phy.r0045_half_life_mass.v1", ("physics", 45, "Half-life"), "nuclear physics",
    "A sample of a radioactive nuclide has a mass of {m0} g and a half-life of {T} days. "
    "What mass of the nuclide remains after {t} days? Give the answer in grams to two "
    "decimal places.",
    "m = m0 * 2^(-t / T)", "g", F_G, 2,
    sample=lambda r: {"m0": grid(r, "10", "999", "1"), "T": grid(r, "1.0", "60.0", "0.5"),
                      "t": grid(r, "2", "200", "1")},
    exact=lambda p: frac(p["m0"]) * Fraction(
        d_exp(-Fraction(d_ln(2)) * frac(p["t"]) / frac(p["T"]))),
    approx=lambda p: float(p["m0"]) * 2.0 ** (-(float(p["t"]) / float(p["T"]))),
    accept=between(1, 99999))


# ===========================================================================
# T3c chemistry - pool order
# ===========================================================================

t3c("chem.r0002_sulfite_mass.v1", ("chemistry", 2, "Sulfite"), "stoichiometry",
    "What is the mass in grams of {n} mol of sodium sulfite, Na2SO3, whose molar mass is "
    "126.04 g/mol? Give the answer to one decimal place.",
    "m = n * M", "g", F_G, 1,
    sample=lambda r: {"n": grid(r, "0.10", "10.00", "0.01")},
    exact=lambda p: frac(p["n"]) * Fraction(12604, 100),
    approx=lambda p: 126.04 * float(p["n"]),
    accept=between(10, 99999))

t3c("chem.r0003_mercury_mass.v1", ("chemistry", 3, "Group 12 element"), "physical properties",
    "Mercury, a group 12 element, has a density of 13.534 g/mL at 25 °C. What is the mass "
    "in grams of {V} mL of mercury? Give the answer to one decimal place.",
    "m = rho * V", "g", F_G, 1,
    sample=lambda r: {"V": grid(r, "8.0", "700.0", "0.5")},
    exact=lambda p: Fraction(13534, 1000) * frac(p["V"]),
    approx=lambda p: float(p["V"]) * 13.534)

t3c("chem.r0004_carbon_from_co2.v1", ("chemistry", 4, "Combustion analysis"),
    "analytical chemistry",
    "Complete combustion of an organic sample yields {m} mg of CO2. Using molar masses of "
    "12.011 g/mol for C and 44.009 g/mol for CO2, how many milligrams of carbon did the "
    "sample contain? Give the answer to one decimal place.",
    "m_C = m_CO2 * 12.011 / 44.009", "mg", ("{v} mg", "{v} milligrams"), 1,
    sample=lambda r: {"m": grid(r, "400", "9999", "1")},
    exact=lambda p: frac(p["m"]) * Fraction(12011, 1000) / Fraction(44009, 1000),
    approx=lambda p: float(p["m"]) / (44.009 / 12.011))

t3c("chem.r0005_fat_energy.v1", ("chemistry", 5, "Food chemistry"), "food chemistry",
    "Using the Atwater factor of 37 kJ per gram of fat, how much energy, in kilojoules, does "
    "{m} g of dietary fat supply? Give the answer to the nearest kilojoule.",
    "E = 37 * m", "kJ", F_KJ, 0,
    sample=lambda r: {"m": grid(r, "3.0", "200.0", "0.1")},
    exact=lambda p: 37 * frac(p["m"]),
    approx=lambda p: float(p["m"]) * 37.0)

t3c("chem.r0007_superheavy_decay.v1", ("chemistry", 7, "Superheavy element"), "nuclear chemistry",
    "An isotope of a superheavy element has a half-life of {T} ms. If {N0} atoms are present "
    "at the start, how many are expected to remain after {t} ms? Give the answer to one "
    "decimal place.",
    "N = N0 * 2^(-t / T)", "atoms", ("{v} atoms",), 1,
    sample=lambda r: {"T": grid(r, "0.5", "30.0", "0.1"), "N0": grid(r, "1000", "9999", "1"),
                      "t": grid(r, "0.1", "60.0", "0.1")},
    exact=lambda p: frac(p["N0"]) * Fraction(
        d_exp(-Fraction(d_ln(2)) * frac(p["t"]) / frac(p["T"]))),
    approx=lambda p: float(p["N0"]) * 0.5 ** (float(p["t"]) / float(p["T"])),
    accept=between(10, 99999))

t3c("chem.r0008_enthalpy_from_barriers.v1", ("chemistry", 8, "Reaction coordinate"),
    "physical chemistry",
    "On a reaction coordinate diagram, the activation energy of the forward reaction is "
    "{Ef} kJ/mol and that of the reverse reaction is {Er} kJ/mol. What is the enthalpy "
    "change of the forward reaction, in kJ/mol? Give the answer to one decimal place.",
    "dH = Ea(forward) - Ea(reverse)", "kJ/mol", ("{v} kJ/mol", "{v} kilojoules per mole"), 1,
    sample=lambda r: {"Ef": grid(r, "120.0", "450.0", "0.1"), "Er": grid(r, "5.0", "340.0", "0.1")},
    exact=lambda p: frac(p["Ef"]) - frac(p["Er"]),
    approx=lambda p: -(float(p["Er"]) - float(p["Ef"])),
    accept=between(10, 450))

t3c("chem.r0009_radon_units.v1", ("chemistry", 9, "Radon"), "radiochemistry",
    "Indoor radon is measured at {c} pCi/L. Taking 1 pCi/L = 37 Bq/m^3, what is this "
    "concentration in becquerels per cubic metre? Give the answer to the nearest whole "
    "number.",
    "C(Bq/m^3) = 37 * C(pCi/L)", "Bq/m^3",
    ("{v} Bq/m^3", "{v} Bq/m3", "{v} becquerels per cubic metre"), 0,
    sample=lambda r: {"c": grid(r, "2.8", "60.0", "0.1")},
    exact=lambda p: frac(p["c"]) * 37,
    approx=lambda p: float(p["c"]) * 37.0)

t3c("chem.r0011_moles_from_count.v1", ("chemistry", 11, "Avogadro constant"), "stoichiometry",
    "Taking the Avogadro constant as 6.02214076 × 10^23 per mole, how many moles are in a "
    "sample of {N} × 10^23 molecules? Give the answer to three decimal places.",
    "n = N / N_A", "mol", ("{v} mol", "{v} moles"), 3,
    sample=lambda r: {"N": grid(r, "1.00", "99.99", "0.01")},
    exact=lambda p: frac(p["N"]) / Fraction(602214076, 10 ** 8),
    approx=lambda p: float(p["N"]) * (1.0 / 6.02214076))

t3c("chem.r0013_water_heating.v1", ("chemistry", 13, "Water"), "thermochemistry",
    "How much heat, in joules, is needed to warm {m} g of liquid water by {dT} °C? Take the "
    "specific heat capacity of water as 4.184 J/(g·°C). Give the answer to the nearest joule.",
    "q = m * c * dT", "J", F_J, 0,
    sample=lambda r: {"m": grid(r, "5.0", "500.0", "0.5"), "dT": grid(r, "1.0", "80.0", "0.5")},
    exact=lambda p: frac(p["m"]) * Fraction(4184, 1000) * frac(p["dT"]),
    approx=lambda p: float(p["dT"]) * float(p["m"]) * 4.184,
    accept=between(100, 99999))

t3c("chem.r0019_photon_energy.v1", ("chemistry", 19, "Quantum chemistry"), "quantum chemistry",
    "Taking hc = 1239.84 eV·nm, what is the energy, in electronvolts, of a photon of "
    "wavelength {lam} nm? Give the answer to three decimal places.",
    "E = hc / lambda", "eV", ("{v} eV", "{v} electronvolts", "{v} electron volts"), 3,
    sample=lambda r: {"lam": grid(r, "100.0", "1200.0", "0.1")},
    exact=lambda p: Fraction(123984, 100) / frac(p["lam"]),
    approx=lambda p: 1239.84 * (1.0 / float(p["lam"])))

t3c("chem.r0025_calorimeter_heat.v1", ("chemistry", 25, "Calorimetry"), "thermochemistry",
    "A bomb calorimeter has a heat capacity of {C} kJ/°C. During a combustion its temperature "
    "rises by {dT} °C. How much heat, in kilojoules, did the calorimeter absorb? Give the "
    "answer to two decimal places.",
    "q = C_cal * dT", "kJ", F_KJ, 2,
    sample=lambda r: {"C": grid(r, "5.00", "15.00", "0.01"), "dT": grid(r, "0.50", "9.99", "0.01")},
    exact=lambda p: frac(p["C"]) * frac(p["dT"]),
    approx=lambda p: float(p["dT"]) * float(p["C"]))

t3c("chem.r0026_pewter_tin.v1", ("chemistry", 26, "Pewter"), "metallurgy",
    "A pewter alloy is {w}% tin by mass. What mass of tin, in grams, is in a pewter object "
    "of mass {m} g? Give the answer to one decimal place.",
    "m_Sn = m * w / 100", "g", F_G, 1,
    sample=lambda r: {"w": grid(r, "85.0", "99.0", "0.5"), "m": grid(r, "120", "2500", "1")},
    exact=lambda p: frac(p["m"]) * frac(p["w"]) / 100,
    approx=lambda p: float(p["w"]) * 0.01 * float(p["m"]))

t3c("chem.r0027_acetylene_combustion.v1", ("chemistry", 27, "Acetylene"), "thermochemistry",
    "The standard enthalpy of combustion of acetylene is -1301.1 kJ/mol. How much heat, in "
    "kilojoules, is released by completely burning {m} g of acetylene (molar mass "
    "26.04 g/mol)? Give the answer to the nearest kilojoule.",
    "q = (m / M) * 1301.1", "kJ", F_KJ, 0,
    sample=lambda r: {"m": grid(r, "2.5", "2000.0", "0.5")},
    exact=lambda p: frac(p["m"]) / Fraction(2604, 100) * Fraction(13011, 10),
    approx=lambda p: float(p["m"]) * 1301.1 / 26.04,
    accept=between(100, 99999))

t3c("chem.r0032_vant_hoff_factor.v1", ("chemistry", 32, "Dissociation (chemistry)"), "solutions",
    "A solute dissociates into {nu} ions per formula unit, with a degree of dissociation of "
    "{alpha}. What is its van 't Hoff factor? Give the answer to three decimal places.",
    "i = 1 + alpha * (nu - 1)", "", (), 3,
    sample=lambda r: {"nu": grid(r, "2", "5", "1"), "alpha": grid(r, "0.050", "0.995", "0.005")},
    exact=lambda p: 1 + frac(p["alpha"]) * (frac(p["nu"]) - 1),
    approx=lambda p: (1.0 - float(p["alpha"])) + float(p["alpha"]) * float(p["nu"]))

t3c("chem.r0035_retention_factor.v1", ("chemistry", 35, "Column chromatography"),
    "analytical chemistry",
    "In column chromatography, a compound elutes at {tR} min and an unretained marker at "
    "{t0} min. What is the compound's retention factor? Give the answer to two decimal "
    "places.",
    "k = (tR - t0) / t0", "", (), 2,
    sample=lambda r: {"tR": grid(r, "1.00", "60.00", "0.01"), "t0": grid(r, "0.50", "5.00", "0.01")},
    exact=lambda p: (frac(p["tR"]) - frac(p["t0"])) / frac(p["t0"]),
    approx=lambda p: float(p["tR"]) / float(p["t0"]) - 1.0,
    accept=between(1, 99999))

t3c("chem.r0036_overall_yield.v1", ("chemistry", 36, "Total synthesis"), "organic synthesis",
    "A three-step synthesis has step yields of {y1}%, {y2}% and {y3}%. What is the overall "
    "yield, in percent? Give the answer to one decimal place.",
    "Y = y1 * y2 * y3 / 100^2", "%", F_PCT, 1,
    sample=lambda r: {"y1": grid(r, "40.0", "99.0", "0.5"), "y2": grid(r, "40.0", "99.0", "0.5"),
                      "y3": grid(r, "40.0", "99.0", "0.5")},
    exact=lambda p: frac(p["y1"]) * frac(p["y2"]) * frac(p["y3"]) / 10000,
    approx=lambda p: (float(p["y1"]) / 100.0) * (float(p["y2"]) / 100.0) * float(p["y3"]),
    accept=between(10, 100))

t3c("chem.r0042_acid_millimoles.v1", ("chemistry", 42, "Sulfuric acid"), "solutions",
    "How many millimoles of sulfuric acid are in {V} mL of {c} M H2SO4 solution? Give the "
    "answer to one decimal place.",
    "n(mmol) = c(M) * V(mL)", "mmol", ("{v} mmol", "{v} millimoles"), 1,
    sample=lambda r: {"V": grid(r, "5.0", "500.0", "0.5"), "c": grid(r, "0.050", "18.000", "0.005")},
    exact=lambda p: frac(p["c"]) * frac(p["V"]),
    approx=lambda p: float(p["V"]) * float(p["c"]),
    accept=between(10, 99999))

t3c("chem.r0043_ideal_gas_pressure.v1", ("chemistry", 43, "Dimethyl ether"), "gas laws",
    "Treating dimethyl ether vapour as an ideal gas, what pressure, in kilopascals, does "
    "{n} mol of it exert in a vessel of volume {V} L at {T} K? Take R = 8.314 J/(mol·K). "
    "Give the answer to one decimal place.",
    "P = n * R * T / V", "kPa", F_KPA, 1,
    sample=lambda r: {"n": grid(r, "0.010", "5.000", "0.005"), "V": grid(r, "0.50", "50.00", "0.05"),
                      "T": grid(r, "250", "500", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(8314, 1000) * frac(p["T"]) / frac(p["V"]),
    approx=lambda p: float(p["n"]) * 8.314 / float(p["V"]) * float(p["T"]),
    accept=between(10, 99999))


# ===========================================================================
# T3c engineering - pool order
# ===========================================================================

# Both densities are for the same state (15 °C, 101.325 kPa): 1.225 kg/m^3 is the ISA
# sea-level air density and 0.169 kg/m^3 is helium's ideal-gas density there (the often
# quoted 0.179 kg/m^3 is for 0 °C and must not be paired with 1.225).
t3c("eng.r0000_balloon_lift.v1", ("engineering", 0, "Gas balloon"), "aerostatics",
    "A gas balloon holds {V} m^3 of helium. Taking the densities of air and helium at 15 °C "
    "and sea-level pressure as 1.225 kg/m^3 and 0.169 kg/m^3, what is its gross lift (the "
    "mass of the air displaced minus the mass of the helium), in kilograms? Give the answer "
    "to one decimal place.",
    "L = V * (rho_air - rho_He)", "kg", F_KG, 1,
    sample=lambda r: {"V": grid(r, "100", "9500", "5")},
    exact=lambda p: frac(p["V"]) * (Fraction(1225, 1000) - Fraction(169, 1000)),
    approx=lambda p: float(p["V"]) * 1.225 - float(p["V"]) * 0.169)

t3c("eng.r0001_delta_wing_area.v1", ("engineering", 1, "Delta wing"), "aerodynamics",
    "A delta wing has a triangular planform with a span of {b} m and a root chord of {c} m. "
    "What is its wing area in square metres? Give the answer to two decimal places.",
    "S = b * c / 2", "m^2", F_M2, 2,
    sample=lambda r: {"b": grid(r, "5.00", "60.00", "0.05"), "c": grid(r, "3.00", "40.00", "0.05")},
    exact=lambda p: frac(p["b"]) * frac(p["c"]) / 2,
    approx=lambda p: 0.5 * float(p["c"]) * float(p["b"]))

t3c("eng.r0003_dispensing_time.v1", ("engineering", 3, "Filling station"), "fuel systems",
    "A filling-station dispenser delivers fuel at {Q} litres per minute. How many seconds "
    "does it take to dispense {V} litres? Give the answer to one decimal place.",
    "t = V / Q * 60", "s", F_S, 1,
    sample=lambda r: {"Q": grid(r, "20.0", "60.0", "0.5"), "V": grid(r, "5.0", "150.0", "0.5")},
    exact=lambda p: frac(p["V"]) / frac(p["Q"]) * 60,
    approx=lambda p: float(p["V"]) * 60.0 / float(p["Q"]),
    accept=between(10, 99999))

t3c("eng.r0004_hydraulic_power.v1", ("engineering", 4, "Hydraulic manifold"), "fluid power",
    "A hydraulic circuit delivers {Q} L/min at a pressure of {p} bar. What hydraulic power "
    "does it transmit, in kilowatts? (1 bar·L/min = 1/600 kW.) Give the answer to two "
    "decimal places.",
    "P = p * Q / 600", "kW", ("{v} kW", "{v} kilowatts"), 2,
    sample=lambda r: {"Q": grid(r, "5.0", "300.0", "0.5"), "p": grid(r, "20", "350", "5")},
    exact=lambda p: frac(p["p"]) * frac(p["Q"]) / 600,
    approx=lambda p: float(p["Q"]) / 600.0 * float(p["p"]),
    accept=between(1, 99999))

t3c("eng.r0005_call_data.v1", ("engineering", 5, "Videotelephony"), "telecommunications",
    "A video call streams at a constant {R} kbit/s for {t} minutes. How many megabytes of "
    "data does it transfer, taking 1 MB = 8000 kbit? Give the answer to one decimal place.",
    "D = R * t * 60 / 8000", "MB", ("{v} MB", "{v} megabytes"), 1,
    sample=lambda r: {"R": grid(r, "128", "4000", "16"), "t": grid(r, "2", "120", "1")},
    exact=lambda p: frac(p["R"]) * frac(p["t"]) * 60 / 8000,
    approx=lambda p: float(p["R"]) * 0.0075 * float(p["t"]),
    accept=between(10, 99999))

t3c("eng.r0007_displaced_volume.v1", ("engineering", 7, "Catamaran"), "naval architecture",
    "A catamaran with a total mass of {m} kg floats in seawater of density 1025 kg/m^3. "
    "What volume of water does it displace, in cubic metres? Give the answer to three "
    "decimal places.",
    "V = m / rho", "m^3", F_M3, 3,
    sample=lambda r: {"m": grid(r, "500", "60000", "10")},
    exact=lambda p: frac(p["m"]) / 1025,
    approx=lambda p: float(p["m"]) * (1.0 / 1025.0))

t3c("eng.r0008_quartz_expansion.v1", ("engineering", 8, "Fused quartz"), "materials engineering",
    "Fused quartz has a linear thermal expansion coefficient of 0.55 × 10^-6 per kelvin. By "
    "how many micrometres does a quartz rod {L} m long lengthen when heated by {dT} K? Give "
    "the answer to one decimal place.",
    "dL = alpha * L * dT   [m -> um]", "µm",
    ("{v} µm", "{v} μm", "{v} micrometres", "{v} micrometers", "{v} microns"), 1,
    sample=lambda r: {"L": grid(r, "0.10", "5.00", "0.01"), "dT": grid(r, "10", "1000", "5")},
    exact=lambda p: Fraction(55, 100) * frac(p["L"]) * frac(p["dT"]),
    approx=lambda p: float(p["L"]) * float(p["dT"]) * 0.55,
    accept=between(10, 99999))

t3c("eng.r0009_jet_fuel_energy.v1", ("engineering", 9, "Jet fuel"), "aviation fuels",
    "Jet A fuel has a density of 0.804 kg/L and a specific energy of 43.15 MJ/kg. How much "
    "energy, in megajoules, is stored in {V} L of Jet A? Give the answer to the nearest "
    "megajoule.",
    "E = V * rho * e", "MJ", F_MJ, 0,
    sample=lambda r: {"V": grid(r, "3", "2800", "1")},
    exact=lambda p: frac(p["V"]) * Fraction(804, 1000) * Fraction(4315, 100),
    approx=lambda p: float(p["V"]) * 34.6926)

t3c("eng.r0010_trail_grade.v1", ("engineering", 10, "Trail"), "transport infrastructure",
    "A trail climbs {h} m over a horizontal distance of {d} m. What is its average grade, in "
    "percent? Give the answer to two decimal places.",
    "G = h / d * 100", "%", F_PCT, 2,
    sample=lambda r: {"h": grid(r, "5", "900", "1"), "d": grid(r, "100", "20000", "10")},
    exact=lambda p: frac(p["h"]) / frac(p["d"]) * 100,
    approx=lambda p: float(p["h"]) * 100.0 / float(p["d"]),
    accept=between(1, 100))

t3c("eng.r0011_dynamic_pressure.v1", ("engineering", 11, "Aeronautics"), "aerodynamics",
    "An aircraft flies at {v} m/s through air of density {rho} kg/m^3. What is the dynamic "
    "pressure, in pascals? Give the answer to the nearest pascal.",
    "q = rho * v^2 / 2", "Pa", ("{v} Pa", "{v} pascals"), 0,
    sample=lambda r: {"v": grid(r, "20.0", "250.0", "0.5"), "rho": grid(r, "0.300", "1.225", "0.005")},
    exact=lambda p: frac(p["rho"]) * frac(p["v"]) ** 2 / 2,
    approx=lambda p: 0.5 * float(p["v"]) * float(p["v"]) * float(p["rho"]),
    accept=between(100, 99999))

t3c("eng.r0013_capacity_factor.v1", ("engineering", 13, "Electricity generation"),
    "power engineering",
    "A power plant rated at {P} MW generated {E} MWh over one year of 8760 hours. What was "
    "its capacity factor, in percent? Give the answer to one decimal place.",
    "CF = E / (P * 8760) * 100", "%", F_PCT, 1,
    sample=lambda r: {"P": grid(r, "10", "2000", "5"), "E": grid(r, "5000", "16000000", "500")},
    exact=lambda p: frac(p["E"]) / (frac(p["P"]) * 8760) * 100,
    approx=lambda p: float(p["E"]) * 100.0 / 8760.0 / float(p["P"]),
    accept=between(10, 99))

t3c("eng.r0015_insulation_heat_flow.v1", ("engineering", 15, "Glass wool"), "thermal insulation",
    "A glass wool layer {d} m thick, with a thermal conductivity of 0.040 W/(m·K), covers an "
    "area of {A} m^2. What heat flow passes through it, in watts, when the temperature "
    "difference across it is {dT} K? Give the answer to one decimal place.",
    "Q = k * A * dT / d", "W", F_W, 1,
    sample=lambda r: {"d": grid(r, "0.050", "0.300", "0.005"), "A": grid(r, "1.0", "200.0", "0.5"),
                      "dT": grid(r, "5", "60", "1")},
    exact=lambda p: Fraction(40, 1000) * frac(p["A"]) * frac(p["dT"]) / frac(p["d"]),
    approx=lambda p: 0.04 * float(p["A"]) / float(p["d"]) * float(p["dT"]),
    accept=between(10, 99999))

t3c("eng.r0016_aggregate_mass.v1", ("engineering", 16, "Construction aggregate"),
    "construction materials",
    "Crushed stone aggregate has a bulk density of 1.60 tonnes per cubic metre. What mass, "
    "in tonnes, fills {V} m^3? Give the answer to one decimal place.",
    "m = rho_bulk * V", "t", ("{v} t", "{v} tonnes", "{v} tons"), 1,
    sample=lambda r: {"V": grid(r, "7.0", "3000.0", "0.5")},
    exact=lambda p: Fraction(16, 10) * frac(p["V"]),
    approx=lambda p: float(p["V"]) * 1.6,
    accept=between(10, 99999))

t3c("eng.r0018_pv_power.v1", ("engineering", 18, "Solar energy"), "renewable energy",
    "A solar array of {A} m^2 with a module efficiency of {eta}% receives an irradiance of "
    "1000 W/m^2. What electrical power does it produce, in watts? Give the answer to the "
    "nearest watt.",
    "P = G * A * eta / 100", "W", F_W, 0,
    sample=lambda r: {"A": grid(r, "1.0", "400.0", "0.5"), "eta": grid(r, "12.0", "23.0", "0.1")},
    exact=lambda p: 1000 * frac(p["A"]) * frac(p["eta"]) / 100,
    approx=lambda p: float(p["A"]) * float(p["eta"]) * 10.0)

t3c("eng.r0020_pier_stress.v1", ("engineering", 20, "Masonry"), "structural masonry",
    "A brick masonry pier with a cross-sectional area of {A} m^2 carries an axial load of "
    "{F} kN. What is the average compressive stress, in kilopascals? Give the answer to one "
    "decimal place.",
    "sigma = F / A", "kPa", F_KPA, 1,
    sample=lambda r: {"A": grid(r, "0.05", "2.00", "0.01"), "F": grid(r, "10", "3000", "5")},
    exact=lambda p: frac(p["F"]) / frac(p["A"]),
    approx=lambda p: float(p["F"]) * (1.0 / float(p["A"])),
    accept=between(10, 99999))

t3c("eng.r0021_nyquist_rate.v1", ("engineering", 21, "Sampling (signal processing)"),
    "signal processing",
    "A signal is band-limited to {f} Hz. What is its Nyquist rate, the minimum sampling rate "
    "in hertz that avoids aliasing?",
    "f_s = 2 * f_max", "Hz", ("{v} Hz", "{v} hertz", "{v} samples per second"), 0,
    sample=lambda r: {"f": grid(r, "50", "49999", "1")},
    exact=lambda p: 2 * frac(p["f"]),
    approx=lambda p: float(p["f"]) + float(p["f"]))

t3c("eng.r0022_natural_period.v1", ("engineering", 22, "Earthquake engineering"),
    "structural dynamics",
    "A structure is modelled as a single-degree-of-freedom system with a mass of {m} tonnes "
    "and a lateral stiffness of {k} kN/m. Taking π = 3.14159, what is its natural period, in "
    "seconds? Give the answer to three decimal places.",
    "T = 2 * pi * sqrt(m / k)", "s", F_S, 3,
    sample=lambda r: {"m": grid(r, "10", "5000", "5"), "k": grid(r, "1000", "500000", "500")},
    exact=lambda p: 2 * PI5 * Fraction(d_sqrt(frac(p["m"]) / frac(p["k"]))),
    approx=lambda p: 6.28318 * math.sqrt(float(p["m"]) / float(p["k"])),
    accept=between("0.1", 99999))

t3c("eng.r0023_bending_stress.v1", ("engineering", 23, "Structural engineering"),
    "structural engineering",
    "A steel beam section has an elastic section modulus of {S} cm^3 and carries a bending "
    "moment of {M} kN·m. What is the maximum bending stress, in megapascals? Give the answer "
    "to one decimal place.",
    "sigma = M / S   [kN*m / cm^3 -> MPa: * 1000]", "MPa",
    ("{v} MPa", "{v} megapascals", "{v} N/mm^2"), 1,
    sample=lambda r: {"S": grid(r, "50", "5000", "5"), "M": grid(r, "5", "1500", "1")},
    exact=lambda p: frac(p["M"]) / frac(p["S"]) * 1000,
    approx=lambda p: float(p["M"]) * 1000.0 / float(p["S"]),
    accept=between(20, 450))

t3c("eng.r0025_pendulum_period.v1", ("engineering", 25, "Escapement"), "horology",
    "A clock pendulum regulated by an escapement is {L} m long. Taking g = 9.81 m/s^2 and "
    "π = 3.14159, what is its period of small oscillations, in seconds? Give the answer to "
    "three decimal places.",
    "T = 2 * pi * sqrt(L / g)", "s", F_S, 3,
    sample=lambda r: {"L": grid(r, "0.100", "3.000", "0.001")},
    exact=lambda p: 2 * PI5 * Fraction(d_sqrt(frac(p["L"]) / Fraction(981, 100))),
    approx=lambda p: 6.28318 * math.sqrt(float(p["L"]) / 9.81))

t3c("eng.r0027_heat_rate.v1", ("engineering", 27, "Gas-fired power plant"), "power engineering",
    "A gas-fired power plant converts fuel energy to electricity with a thermal efficiency of "
    "{eta}%. What is its heat rate, in kilojoules of fuel energy per kilowatt-hour of "
    "electricity? (1 kWh = 3600 kJ.) Give the answer to the nearest whole number.",
    "HR = 3600 / (eta / 100)", "kJ/kWh", ("{v} kJ/kWh",), 0,
    sample=lambda r: {"eta": grid(r, "25.0", "64.0", "0.1")},
    exact=lambda p: Fraction(3600) / (frac(p["eta"]) / 100),
    approx=lambda p: 360000.0 / float(p["eta"]))

t3c("eng.r0028_acas_tau.v1", ("engineering", 28, "Airborne collision avoidance system"),
    "avionics",
    "An intruder aircraft is {R} nautical miles away and closing at {V} knots. What is the "
    "collision-avoidance tau, the range divided by the closure rate, in seconds? Give the "
    "answer to one decimal place.",
    "tau = R / V * 3600", "s", F_S, 1,
    sample=lambda r: {"R": grid(r, "0.5", "10.0", "0.1"), "V": grid(r, "100", "1200", "10")},
    exact=lambda p: frac(p["R"]) / frac(p["V"]) * 3600,
    approx=lambda p: float(p["R"]) * 3600.0 / float(p["V"]),
    accept=between(10, 99999))

t3c("eng.r0029_screw_jack_ma.v1", ("engineering", 29, "Screw"), "machine elements",
    "A screw jack has a handle of effective radius {L} mm and a thread lead of {p} mm. Taking "
    "π = 3.14159, what is its ideal mechanical advantage? Give the answer to one decimal "
    "place.",
    "MA = 2 * pi * L / lead", "", (), 1,
    sample=lambda r: {"L": grid(r, "100", "600", "5"), "p": grid(r, "2.0", "12.0", "0.5")},
    exact=lambda p: 2 * PI5 * frac(p["L"]) / frac(p["p"]),
    approx=lambda p: 6.28318 * float(p["L"]) / float(p["p"]))

t3c("eng.r0033_plaster_water.v1", ("engineering", 33, "Plaster"), "construction materials",
    "Plaster of Paris (calcium sulfate hemihydrate, 145.15 g/mol) sets by taking up 1.5 mol "
    "of water (18.015 g/mol) per mole. How many grams of water are chemically taken up when "
    "{m} g of plaster sets completely? Give the answer to one decimal place.",
    "m_w = m * 1.5 * 18.015 / 145.15", "g", F_G, 1,
    sample=lambda r: {"m": grid(r, "100", "9999", "1")},
    exact=lambda p: frac(p["m"]) * Fraction(15, 10) * Fraction(18015, 1000) / Fraction(14515, 100),
    approx=lambda p: float(p["m"]) * 27.0225 / 145.15,
    accept=between(10, 99999))

t3c("eng.r0034_true_bearing.v1", ("engineering", 34, "Compass"), "navigation",
    "A magnetic compass reads a bearing of {b}°. Where the magnetic declination is {d}° east, "
    "what is the true bearing, in degrees? Give the answer to one decimal place.",
    "true = magnetic + declination (east)", "degrees", ("{v}°", "{v} degrees"), 1,
    sample=lambda r: {"b": grid(r, "100.0", "340.0", "0.5"), "d": grid(r, "0.5", "19.5", "0.5")},
    exact=lambda p: frac(p["b"]) + frac(p["d"]),
    approx=lambda p: float(p["d"]) + float(p["b"]),
    accept=between(100, "359.9"))

t3c("eng.r0035_wood_moisture.v1", ("engineering", 35, "Wood"), "timber engineering",
    "A timber sample weighs {mw} g when wet and {md} g after oven-drying. What is its "
    "moisture content on a dry-weight basis, in percent? Give the answer to one decimal "
    "place.",
    "MC = (m_wet - m_dry) / m_dry * 100", "%", F_PCT, 1,
    sample=lambda r: {"mw": grid(r, "105.0", "1800.0", "0.5"), "md": grid(r, "100.0", "900.0", "0.5")},
    exact=lambda p: (frac(p["mw"]) - frac(p["md"])) / frac(p["md"]) * 100,
    approx=lambda p: (float(p["mw"]) / float(p["md"]) - 1.0) * 100.0,
    accept=between(10, 200))

t3c("eng.r0038_pyramid_volume.v1", ("engineering", 38, "Pyramid"), "civil engineering",
    "A solid pyramid has a square base of side {a} m and a height of {h} m. What is its "
    "volume in cubic metres? Give the answer to one decimal place.",
    "V = a^2 * h / 3", "m^3", F_M3, 1,
    sample=lambda r: {"a": grid(r, "2.0", "60.0", "0.5"), "h": grid(r, "2.0", "80.0", "0.5")},
    exact=lambda p: frac(p["a"]) ** 2 * frac(p["h"]) / 3,
    approx=lambda p: float(p["a"]) * float(p["a"]) * float(p["h"]) / 3.0,
    accept=between(10, 99999))

t3c("eng.r0040_stored_heat.v1", ("engineering", 40, "Thermal energy storage"), "energy storage",
    "A thermal storage tank holds {m} kg of water, heated by {dT} K. Taking the specific heat "
    "of water as 4.186 kJ/(kg·K), how much heat does it store, in megajoules? Give the answer "
    "to two decimal places.",
    "Q = m * c * dT / 1000", "MJ", F_MJ, 2,
    sample=lambda r: {"m": grid(r, "100", "20000", "10"), "dT": grid(r, "5", "80", "1")},
    exact=lambda p: frac(p["m"]) * Fraction(4186, 1000) * frac(p["dT"]) / 1000,
    approx=lambda p: float(p["m"]) * float(p["dT"]) * 0.004186)

t3c("eng.r0041_bypass_ratio.v1", ("engineering", 41, "Turbofan"), "propulsion",
    "A turbofan engine passes {mb} kg/s of air through its bypass duct and {mc} kg/s through "
    "its core. What is its bypass ratio? Give the answer to two decimal places.",
    "BPR = m_bypass / m_core", "", (), 2,
    sample=lambda r: {"mb": grid(r, "100", "1500", "1"), "mc": grid(r, "10", "200", "1")},
    exact=lambda p: frac(p["mb"]) / frac(p["mc"]),
    approx=lambda p: float(p["mb"]) * (1.0 / float(p["mc"])),
    accept=between(1, 15))

t3c("eng.r0042_carson_bandwidth.v1", ("engineering", 42, "Frequency modulation"),
    "telecommunications",
    "An FM signal has a peak frequency deviation of {df} kHz and a highest modulating "
    "frequency of {fm} kHz. By Carson's rule, what is its approximate bandwidth, in "
    "kilohertz? Give the answer to one decimal place.",
    "B = 2 * (df + fm)", "kHz", ("{v} kHz", "{v} kilohertz"), 1,
    sample=lambda r: {"df": grid(r, "2.5", "100.0", "0.5"), "fm": grid(r, "0.1", "20.0", "0.1")},
    exact=lambda p: 2 * (frac(p["df"]) + frac(p["fm"])),
    approx=lambda p: 2.0 * float(p["df"]) + 2.0 * float(p["fm"]),
    accept=between(10, 99999))

t3c("eng.r0043_power_to_weight.v1", ("engineering", 43, "Sport bike"), "vehicle engineering",
    "A sport bike produces {P} kW and has a wet mass of {m} kg. What is its power-to-weight "
    "ratio, in watts per kilogram? Give the answer to one decimal place.",
    "PW = P * 1000 / m", "W/kg", ("{v} W/kg", "{v} watts per kilogram"), 1,
    sample=lambda r: {"P": grid(r, "30.0", "170.0", "0.5"), "m": grid(r, "140", "260", "1")},
    exact=lambda p: frac(p["P"]) * 1000 / frac(p["m"]),
    approx=lambda p: float(p["P"]) / float(p["m"]) * 1000.0)

t3c("eng.r0044_fuel_consumption.v1", ("engineering", 44, "Car"), "automotive engineering",
    "A car uses {f} litres of fuel to travel {d} km. What is its fuel consumption, in litres "
    "per 100 km? Give the answer to two decimal places.",
    "FC = f / d * 100", "L/100 km", ("{v} L/100 km", "{v} litres per 100 km", "{v} liters per 100 km"), 2,
    sample=lambda r: {"f": grid(r, "5.0", "90.0", "0.1"), "d": grid(r, "50", "1500", "1")},
    exact=lambda p: frac(p["f"]) / frac(p["d"]) * 100,
    approx=lambda p: float(p["f"]) * 100.0 / float(p["d"]),
    accept=between(3, 25))


# ===========================================================================
# T3c computer science - pool order
# ===========================================================================

t3c("cs.r0005_memory_bandwidth.v1", ("cs", 5, "Volatile memory"), "computer memory",
    "A DRAM memory channel is {w} bits wide and performs {rate} million transfers per second. "
    "What is its peak bandwidth, in megabytes per second (1 MB = 10^6 bytes; 1 byte = "
    "8 bits)?",
    "BW = width * rate / 8", "MB/s", ("{v} MB/s", "{v} megabytes per second"), 0,
    sample=lambda r: {"w": pick(r, ("16", "32", "64", "128")), "rate": grid(r, "400", "6400", "100")},
    exact=lambda p: frac(p["w"]) * frac(p["rate"]) / 8,
    approx=lambda p: float(p["rate"]) * (float(p["w"]) / 8.0),
    accept=between(100, 99999))

t3c("cs.r0006_binary_tree_nodes.v1", ("cs", 6, "Tree (abstract data type)"), "data structures",
    "What is the maximum number of nodes in a binary tree of height {h}, where a tree "
    "consisting only of a root has height 0?",
    "N = 2^(h + 1) - 1", "nodes", ("{v} nodes",), 0,
    sample=lambda r: {"h": grid(r, "6", "15", "1")},
    exact=lambda p: Fraction(2 ** (int(p["h"]) + 1) - 1),
    approx=lambda p: math.fsum(2.0 ** i for i in range(int(p["h"]) + 1)))

t3c("cs.r0007_bytes_to_kib.v1", ("cs", 7, "Binary file"), "data representation",
    "A binary file is {n} bytes long. What is its size in kibibytes (1 KiB = 1024 bytes)? "
    "Give the answer to two decimal places.",
    "KiB = bytes / 1024", "KiB", ("{v} KiB", "{v} kibibytes"), 2,
    sample=lambda r: {"n": str(r.randint(10240, 60000000))},
    exact=lambda p: frac(p["n"]) / 1024,
    approx=lambda p: float(p["n"]) * 0.0009765625)


def _precision_sample(r: random.Random) -> Params:
    k = r.randint(20, 999)
    return {"k": str(k), "tp": str(r.randint(2, k - 1))}


t3c("cs.r0010_precision.v1", ("cs", 10, "Information retrieval"), "information retrieval",
    "A search system returns {k} documents for a query, of which {tp} are relevant. What is "
    "its precision for this query? Give the answer to three decimal places.",
    "P = TP / (TP + FP)", "", (), 3,
    sample=_precision_sample,
    exact=lambda p: Fraction(int(p["tp"]), int(p["k"])),
    approx=lambda p: 1.0 - (float(p["k"]) - float(p["tp"])) / float(p["k"]))

t3c("cs.r0011_ext4_size.v1", ("cs", 11, "Ext4"), "file systems",
    "An ext4 file system has {n} million blocks of 4 KiB each. What is its size in gibibytes "
    "(1 GiB = 1048576 KiB)? Give the answer to two decimal places.",
    "size = n * 10^6 * 4 / 1048576", "GiB", ("{v} GiB", "{v} gibibytes"), 2,
    sample=lambda r: {"n": grid(r, "1.0", "5000.0", "0.5")},
    exact=lambda p: frac(p["n"]) * 10 ** 6 * 4 / 1048576,
    approx=lambda p: float(p["n"]) * 1e6 / 262144.0)

t3c("cs.r0014_polynomial_steps.v1", ("cs", 14, "P (complexity)"), "computational complexity",
    "An algorithm runs in exactly n^{k} basic steps on inputs of size n. How many steps does "
    "it take when n = {n}?",
    "steps = n^k", "steps", ("{v} steps",), 0,
    sample=lambda r: {"k": pick(r, ("2", "3", "4")), "n": grid(r, "5", "316", "1")},
    exact=lambda p: Fraction(int(p["n"]) ** int(p["k"])),
    approx=lambda p: math.exp(int(p["k"]) * math.log(float(p["n"]))),
    accept=between(100, 99999))

t3c("cs.r0016_pcm_bit_rate.v1", ("cs", 16, "Audio coding format"), "multimedia coding",
    "Uncompressed PCM audio is sampled at {fs} Hz with {b}-bit samples on {c} channels. What "
    "is its bit rate, in kilobits per second (1 kbit = 1000 bits)? Give the answer to one "
    "decimal place.",
    "R = fs * bits * channels / 1000", "kbit/s",
    ("{v} kbit/s", "{v} kbps", "{v} kilobits per second"), 1,
    sample=lambda r: {"fs": pick(r, ("8000", "11025", "16000", "22050", "32000", "44100",
                                     "48000", "88200", "96000")),
                      "b": pick(r, ("8", "16", "20", "24")), "c": pick(r, ("2", "6", "8"))},
    exact=lambda p: frac(p["fs"]) * frac(p["b"]) * frac(p["c"]) / 1000,
    approx=lambda p: float(p["fs"]) * float(p["c"]) * float(p["b"]) / 1000.0)


def _waiting_sample(r: random.Random) -> Params:
    """Arrival a, CPU burst b and completion c = a + b + w, so the waiting time w is
    drawn directly and is never negative."""
    a, b, w = r.randint(0, 500), r.randint(5, 400), r.randint(100, 5000)
    return {"a": str(a), "b": str(b), "c": str(a + b + w)}


# "Waiting time" has two senses, and the source article uses both: its Goals section
# defines wait time as the time "until the first point it begins execution" (what
# operating-systems textbooks call response time), while its shortest-job-first
# section uses "turnaround time is based on waiting time plus processing time". The
# question therefore states the textbook sense (the total time spent in the ready
# queue) and rules out I/O and context-switch time, so that one answer follows.
t3c("cs.r0023_waiting_time.v1", ("cs", 23, "Scheduling (computing)"), "operating systems",
    "In a CPU schedule, a process arrives at {a} ms, needs {b} ms of CPU time in total and "
    "completes at {c} ms. It does no I/O, and context switches take no time. What is its "
    "waiting time, the total time it spends in the ready queue, in milliseconds?",
    "waiting = completion - arrival - burst", "ms", ("{v} ms", "{v} milliseconds"), 0,
    sample=_waiting_sample,
    exact=lambda p: frac(p["c"]) - frac(p["a"]) - frac(p["b"]),
    approx=lambda p: float(p["c"]) - (float(p["a"]) + float(p["b"])),
    accept=between(100, 99999))

t3c("cs.r0025_transmission_delay.v1", ("cs", 25, "Packet switching"), "computer networks",
    "A packet of {L} bytes is transmitted onto a link of {R} Mbit/s. How long does the "
    "transmission take, in microseconds? Give the answer to two decimal places.",
    "d = L * 8 / R", "µs", ("{v} µs", "{v} μs", "{v} microseconds"), 2,
    sample=lambda r: {"L": grid(r, "40", "9000", "1"), "R": grid(r, "1", "1000", "1")},
    exact=lambda p: frac(p["L"]) * 8 / frac(p["R"]),
    approx=lambda p: float(p["L"]) / (float(p["R"]) / 8.0),
    accept=between(1, 99999))

t3c("cs.r0028_torrent_pieces.v1", ("cs", 28, "BitTorrent"), "peer-to-peer networks",
    "A file of {S} MiB is shared over BitTorrent in pieces of {P} KiB. How many pieces does "
    "it have, if the last piece may be shorter than the others? (1 MiB = 1024 KiB.)",
    "N = ceil(S * 1024 / P)", "pieces", ("{v} pieces",), 0,
    sample=lambda r: {"S": grid(r, "50", "9000", "1"),
                      "P": pick(r, ("16", "32", "64", "128", "256", "512", "1024", "2048", "4096"))},
    exact=lambda p: Fraction(-((-frac(p["S"]) * 1024) // frac(p["P"]))),
    approx=lambda p: float(math.ceil(float(p["S"]) * 1024.0 / float(p["P"]))),
    accept=between(100, 99999))

t3c("cs.r0029_cd_read_time.v1", ("cs", 29, "Optical disc"), "data storage",
    "A CD-ROM drive reads at {x}× speed, where 1× is 150 KiB/s. How many seconds does it take "
    "to read {S} MiB of data (1 MiB = 1024 KiB)? Give the answer to one decimal place.",
    "t = S * 1024 / (150 * x)", "s", F_S, 1,
    sample=lambda r: {"x": pick(r, ("1", "2", "4", "8", "12", "16", "24", "32", "40", "48", "52")),
                      "S": grid(r, "1", "700", "1")},
    exact=lambda p: frac(p["S"]) * 1024 / (150 * frac(p["x"])),
    approx=lambda p: float(p["S"]) / float(p["x"]) * (1024.0 / 150.0),
    accept=between(10, 99999))

t3c("cs.r0030_zip_savings.v1", ("cs", 30, "ZIP (file format)"), "data compression",
    "A ZIP archive compresses {u} KB of data to {c} KB. What space saving does this give, in "
    "percent? Give the answer to one decimal place.",
    "saving = (1 - c / u) * 100", "%", F_PCT, 1,
    sample=lambda r: {"u": grid(r, "100", "9999", "1"), "c": grid(r, "10", "9000", "1")},
    exact=lambda p: (1 - frac(p["c"]) / frac(p["u"])) * 100,
    approx=lambda p: (float(p["u"]) - float(p["c"])) * 100.0 / float(p["u"]),
    accept=between(10, "99.9"))

# "Packed with no padding" is stated because a C compiler on a 64-bit machine pads a node
# of a 4-byte value and an 8-byte pointer to 16 bytes; "one {d}-byte" avoids "a 8-byte".
t3c("cs.r0033_list_memory.v1", ("cs", 33, "Linked list"), "data structures",
    "A singly linked list holds {n} nodes; each node stores one {d}-byte value and one "
    "8-byte next pointer, packed with no padding. Ignoring allocator overhead, how many "
    "bytes do the nodes occupy in total?",
    "M = n * (d + 8)", "bytes", ("{v} bytes", "{v} B"), 0,
    sample=lambda r: {"n": grid(r, "5", "5000", "1"), "d": pick(r, ("1", "2", "4", "8", "16", "32"))},
    exact=lambda p: frac(p["n"]) * (frac(p["d"]) + 8),
    approx=lambda p: float(p["n"]) * float(p["d"]) + 8.0 * float(p["n"]),
    accept=between(100, 99999))

t3c("cs.r0034_ntm_paths.v1", ("cs", 34, "Nondeterministic Turing machine"),
    "theory of computation",
    "A nondeterministic Turing machine has at most {b} possible moves at every step. What is "
    "the maximum number of distinct computation paths of exactly {t} steps?",
    "paths = b^t", "paths", ("{v} paths",), 0,
    sample=lambda r: {"b": grid(r, "2", "9", "1"), "t": grid(r, "3", "20", "1")},
    exact=lambda p: Fraction(int(p["b"]) ** int(p["t"])),
    approx=lambda p: float(p["b"]) ** int(p["t"]),
    accept=between(100, 99999))

t3c("cs.r0036_frame_time.v1", ("cs", 36, "Rendering (computer graphics)"), "computer graphics",
    "A renderer produces {f} frames per second. What is the time per frame, in milliseconds? "
    "Give the answer to three decimal places.",
    "t = 1000 / fps", "ms", ("{v} ms", "{v} milliseconds"), 3,
    sample=lambda r: {"f": grid(r, "11", "999", "1")},
    exact=lambda p: Fraction(1000) / frac(p["f"]),
    approx=lambda p: 1.0 / float(p["f"]) * 1000.0)

t3c("cs.r0037_surface_capacity.v1", ("cs", 37, "Magnetic storage"), "data storage",
    "A disk surface has {t} tracks, each holding {s} sectors of 512 bytes. What is the "
    "surface's capacity in mebibytes (1 MiB = 1048576 bytes)? Give the answer to two "
    "decimal places.",
    "C = tracks * sectors * 512 / 2^20", "MiB", ("{v} MiB", "{v} mebibytes"), 2,
    sample=lambda r: {"t": grid(r, "1000", "90000", "100"), "s": grid(r, "32", "2000", "1")},
    exact=lambda p: frac(p["t"]) * frac(p["s"]) * 512 / 1048576,
    approx=lambda p: float(p["t"]) * float(p["s"]) / 2048.0,
    accept=between(10, 99999))


# ===========================================================================
# T3c mathematics - pool order
# ===========================================================================

t3c("math.r0000_price_index.v1", ("maths", 0, "Index (statistics)"), "statistics",
    "A basket of goods cost {p0} currency units in the base year and {p1} in the current "
    "year. What is the current price index, with the base year set to 100? Give the answer "
    "to one decimal place.",
    "I = p1 / p0 * 100", "", (), 1,
    sample=lambda r: {"p0": grid(r, "50.00", "999.99", "0.01"), "p1": grid(r, "50.00", "1999.99", "0.01")},
    exact=lambda p: frac(p["p1"]) / frac(p["p0"]) * 100,
    approx=lambda p: float(p["p1"]) * 100.0 / float(p["p0"]),
    accept=between(50, 400))

t3c("math.r0001_euler_step.v1", ("maths", 1, "Euler method"), "numerical analysis",
    "Apply one step of Euler's method with step size {h} to dy/dx = {k}y, starting from "
    "y(0) = {y0}. What approximation does it give for y({h})? Give the answer to two "
    "decimal places.",
    "y1 = y0 + h * k * y0", "", (), 2,
    sample=lambda r: {"h": grid(r, "0.01", "0.50", "0.01"), "k": grid(r, "0.10", "3.00", "0.05"),
                      "y0": grid(r, "10.0", "999.0", "0.5")},
    exact=lambda p: frac(p["y0"]) * (1 + frac(p["h"]) * frac(p["k"])),
    approx=lambda p: float(p["y0"]) + float(p["h"]) * float(p["k"]) * float(p["y0"]))


def _bos_sample(r: random.Random) -> Params:
    a = r.randint(2, 20)
    return {"a": str(a), "b": str(r.randint(1, a - 1))}


t3c("math.r0002_bos_mixed.v1", ("maths", 2, "Battle of the sexes (game theory)"), "game theory",
    "In a Battle of the Sexes game, each player gets {a} if both attend that player's "
    "preferred event, {b} if both attend the other player's preferred event, and 0 if they "
    "go to different events. In the mixed-strategy Nash equilibrium, with what probability "
    "does each player choose their own preferred event? Give the answer to three decimal "
    "places.",
    "p = a / (a + b)", "", (), 3,
    sample=_bos_sample,
    exact=lambda p: Fraction(int(p["a"]), int(p["a"]) + int(p["b"])),
    approx=lambda p: 1.0 / (1.0 + float(p["b"]) / float(p["a"])))


def _gcd_sample(r: random.Random) -> Params:
    g = r.randint(100, 999)
    while True:
        m1, m2 = r.randint(2, 99), r.randint(2, 99)
        if m1 != m2 and math.gcd(m1, m2) == 1:
            return {"a": str(g * m1), "b": str(g * m2)}


def _euclid(a: int, b: int) -> int:
    """Euclid's algorithm written out (the float route's independent gcd)."""
    while b:
        a, b = b, a - (a // b) * b
    return a


t3c("math.r0003_gcd.v1", ("maths", 3, "Fundamental theorem of arithmetic"), "number theory",
    "What is the greatest common divisor of {a} and {b}?",
    "gcd(a, b)", "", (), 0,
    sample=_gcd_sample,
    exact=lambda p: Fraction(math.gcd(int(p["a"]), int(p["b"]))),
    approx=lambda p: float(_euclid(int(p["a"]), int(p["b"]))))

t3c("math.r0005_unit_circle_y.v1", ("maths", 5, "Unit circle"), "trigonometry",
    "A point lies on the unit circle at an angle of {deg}° measured anticlockwise from the "
    "positive x-axis. What is its y-coordinate? Give the answer to four decimal places.",
    "y = sin(theta)", "", (), 4,
    sample=lambda r: {"deg": grid(r, "1", "179", "1")},
    exact=lambda p: Fraction(d_sin_deg(p["deg"])),
    approx=lambda p: math.sin(math.radians(float(p["deg"]))))

t3c("math.r0006_laplacian.v1", ("maths", 6, "Laplace operator"), "vector calculus",
    "What is the value of the Laplacian of f(x, y) = {a}x^2y at the point ({x0}, {y0})?",
    "Laplacian f = 2 * a * y", "", (), 0,
    sample=lambda r: {"a": grid(r, "3", "99", "1"), "x0": grid(r, "1", "20", "1"),
                      "y0": grid(r, "2", "60", "1")},
    exact=lambda p: 2 * frac(p["a"]) * frac(p["y0"]),
    approx=lambda p: float(p["a"]) * float(p["y0"]) * 2.0,
    accept=between(100, 99999))

t3c("math.r0008_power_derivative.v1", ("maths", 8, "Differentiable function"), "calculus",
    "If f(x) = {a}x^{n}, what is the value of the derivative f'(x) at x = {x0}?",
    "f'(x0) = n * a * x0^(n - 1)", "", (), 0,
    sample=lambda r: {"a": grid(r, "2", "30", "1"), "n": grid(r, "3", "5", "1"),
                      "x0": grid(r, "2", "9", "1")},
    exact=lambda p: frac(p["n"]) * frac(p["a"]) * frac(p["x0"]) ** (int(p["n"]) - 1),
    approx=lambda p: float(p["a"]) * float(p["n"]) * math.pow(float(p["x0"]), float(p["n"]) - 1.0),
    accept=between(100, 99999))

PRIMES_101_997 = tuple(n for n in range(101, 998)
                       if all(n % d for d in range(2, int(n ** 0.5) + 1)))


def _modinv_sample(r: random.Random) -> Params:
    m = pick(r, PRIMES_101_997)
    return {"m": str(m), "a": str(r.randint(2, m - 2)), "m1": str(m - 1)}


t3c("math.r0010_modular_inverse.v1", ("maths", 10, "Inverse element"), "abstract algebra",
    "In the integers modulo {m}, what is the multiplicative inverse of {a}, given as an "
    "integer from 1 to {m1}?",
    "a^(-1) mod m", "", (), 0,
    sample=_modinv_sample,
    exact=lambda p: Fraction(pow(int(p["a"]), -1, int(p["m"]))),
    approx=lambda p: float(next(x for x in range(1, int(p["m"]))
                                if int(p["a"]) * x % int(p["m"]) == 1)),
    accept=between(100, 99999))

t3c("math.r0014_sphere_area.v1", ("maths", 14, "Surface integral"), "multivariable calculus",
    "Taking π = 3.14159, what is the surface area of a sphere of radius {rad} m, in square "
    "metres? Give the answer to two decimal places.",
    "A = 4 * pi * r^2", "m^2", F_M2, 2,
    sample=lambda r: {"rad": grid(r, "1.00", "89.00", "0.01")},
    exact=lambda p: 4 * PI5 * frac(p["rad"]) ** 2,
    approx=lambda p: 12.56636 * float(p["rad"]) * float(p["rad"]))


def _quotient_sample(r: random.Random) -> Params:
    m, k = r.randint(2, 60), r.randint(100, 9999)
    return {"n": str(m * k), "m": str(m)}


t3c("math.r0016_quotient_order.v1", ("maths", 16, "Normal subgroup"), "group theory",
    "A finite group G of order {n} has a normal subgroup N of order {m}. What is the order of "
    "the quotient group G/N?",
    "|G/N| = |G| / |N|", "", (), 0,
    sample=_quotient_sample,
    exact=lambda p: Fraction(int(p["n"]), int(p["m"])),
    approx=lambda p: float(p["n"]) / float(p["m"]),
    accept=between(100, 99999))

t3c("math.r0019_pairwise_contests.v1", ("maths", 19, "Social choice theory"),
    "social choice theory",
    "In a round-robin Condorcet method, every pair of candidates is compared head to head "
    "exactly once. How many pairwise comparisons are needed for {n} candidates?",
    "C(n, 2) = n * (n - 1) / 2", "comparisons", ("{v} comparisons",), 0,
    sample=lambda r: {"n": grid(r, "15", "447", "1")},
    exact=lambda p: Fraction(int(p["n"]) * (int(p["n"]) - 1), 2),
    approx=lambda p: float(math.comb(int(p["n"]), 2)))

t3c("math.r0020_polar_to_x.v1", ("maths", 20, "Coordinate system"), "analytic geometry",
    "A point has polar coordinates r = {rad} and θ = {deg}°. What is its Cartesian "
    "x-coordinate? Give the answer to three decimal places.",
    "x = r * cos(theta)", "", (), 3,
    sample=lambda r: {"rad": grid(r, "1.0", "999.0", "0.5"), "deg": grid(r, "1", "89", "1")},
    exact=lambda p: frac(p["rad"]) * Fraction(d_cos_deg(p["deg"])),
    approx=lambda p: float(p["rad"]) * math.cos(math.radians(float(p["deg"]))),
    accept=between(1, 99999))

t3c("math.r0023_ols_slope.v1", ("maths", 23, "Ordinary least squares"), "regression analysis",
    "In a simple linear regression, the sum of products of the deviations of x and y from "
    "their means is {sxy}, and the sum of squared deviations of x is {sxx}. What is the "
    "ordinary least squares estimate of the slope? Give the answer to three decimal places.",
    "b = Sxy / Sxx", "", (), 3,
    sample=lambda r: {"sxy": grid(r, "10.0", "9999.0", "0.5"), "sxx": grid(r, "1.0", "999.0", "0.5")},
    exact=lambda p: frac(p["sxy"]) / frac(p["sxx"]),
    approx=lambda p: float(p["sxy"]) * (1.0 / float(p["sxx"])),
    accept=between("0.1", 99999))

t3c("math.r0025_monomial_count.v1", ("maths", 25, "Polynomial ring"), "commutative algebra",
    "In a polynomial ring in {n} variables, how many distinct monomials have total degree "
    "exactly {d}?",
    "C(n + d - 1, d)", "monomials", ("{v} monomials",), 0,
    sample=lambda r: {"n": grid(r, "3", "8", "1"), "d": grid(r, "3", "30", "1")},
    exact=lambda p: _binom_exact({"n": str(int(p["n"]) + int(p["d"]) - 1), "k": p["d"]}),
    approx=lambda p: float(math.comb(int(p["n"]) + int(p["d"]) - 1, int(p["d"]))),
    accept=between(100, 99999))

t3c("math.r0026_geometric_sum.v1", ("maths", 26, "Convergence tests"), "real analysis",
    "What is the sum of the convergent infinite geometric series with first term {a} and "
    "common ratio {q}? Give the answer to two decimal places.",
    "S = a / (1 - q)", "", (), 2,
    sample=lambda r: {"a": grid(r, "1.0", "999.0", "0.5"), "q": grid(r, "0.05", "0.95", "0.01")},
    exact=lambda p: frac(p["a"]) / (1 - frac(p["q"])),
    approx=lambda p: float(p["a"]) * (1.0 / (1.0 - float(p["q"]))),
    accept=between(10, 99999))

t3c("math.r0028_mean_of_three.v1", ("maths", 28, "Arithmetic mean"), "statistics",
    "What is the arithmetic mean of {a}, {b} and {c}? Give the answer to two decimal places.",
    "(a + b + c) / 3", "", (), 2,
    sample=lambda r: {"a": grid(r, "100.0", "999.9", "0.1"), "b": grid(r, "100.0", "999.9", "0.1"),
                      "c": grid(r, "100.0", "999.9", "0.1")},
    exact=lambda p: (frac(p["a"]) + frac(p["b"]) + frac(p["c"])) / 3,
    approx=lambda p: float(p["a"]) / 3.0 + float(p["b"]) / 3.0 + float(p["c"]) / 3.0)

t3c("math.r0032_prime_count_estimate.v1", ("maths", 32, "Prime-counting function"),
    "number theory",
    "Using the approximation π(x) ≈ x / ln x, what is the estimated number of primes less "
    "than or equal to {x}? Give the answer to the nearest whole number.",
    "pi(x) ~ x / ln(x)", "", (), 0,
    sample=lambda r: {"x": grid(r, "1000", "999999", "1")},
    exact=lambda p: frac(p["x"]) / Fraction(d_ln(p["x"])),
    approx=lambda p: float(p["x"]) / math.log(float(p["x"])))

t3c("math.r0035_partial_derivative.v1", ("maths", 35, "Partial derivative"),
    "multivariable calculus",
    "For f(x, y) = {a}xy^2, what is the value of the partial derivative ∂f/∂y at the point "
    "({x0}, {y0})?",
    "df/dy = 2 * a * x * y", "", (), 0,
    sample=lambda r: {"a": grid(r, "2", "40", "1"), "x0": grid(r, "1", "20", "1"),
                      "y0": grid(r, "1", "20", "1")},
    exact=lambda p: 2 * frac(p["a"]) * frac(p["x0"]) * frac(p["y0"]),
    approx=lambda p: float(p["a"]) * float(p["x0"]) * float(p["y0"]) * 2.0,
    accept=between(100, 99999))


def _intervals_sample(r: random.Random) -> Params:
    a, b, c, d = sorted(_distinct_grid(r, "0.00", "999.99", "0.01", 4), key=Decimal)
    return {"a": a, "b": b, "c": c, "d": d}


t3c("math.r0036_interval_measure.v1", ("maths", 36, "Measure (mathematics)"), "measure theory",
    "What is the Lebesgue measure of the union of the disjoint intervals [{a}, {b}] and "
    "[{c}, {d}] on the real line? Give the answer to two decimal places.",
    "(b - a) + (d - c)", "", (), 2,
    sample=_intervals_sample,
    exact=lambda p: (frac(p["b"]) - frac(p["a"])) + (frac(p["d"]) - frac(p["c"])),
    approx=lambda p: (float(p["b"]) + float(p["d"])) - (float(p["a"]) + float(p["c"])),
    accept=between(1, 99999))

t3c("math.r0041_cone_volume.v1", ("maths", 41, "Cone"), "geometry",
    "Taking π = 3.14159, what is the volume of a right circular cone with base radius {rad} cm "
    "and height {h} cm, in cubic centimetres? Give the answer to one decimal place.",
    "V = pi * r^2 * h / 3", "cm^3",
    ("{v} cm^3", "{v} cm3", "{v} cubic centimetres", "{v} cubic centimeters"), 1,
    sample=lambda r: {"rad": grid(r, "1.0", "30.0", "0.5"), "h": grid(r, "1.0", "100.0", "0.5")},
    exact=lambda p: PI5 * frac(p["rad"]) ** 2 * frac(p["h"]) / 3,
    approx=lambda p: (3.14159 / 3.0) * float(p["rad"]) * float(p["rad"]) * float(p["h"]),
    accept=between(10, 99999))

t3c("math.r0043_exponential_growth.v1", ("maths", 43, "Separation of variables"),
    "differential equations",
    "Solving dy/dt = {k}y by separation of variables, with y(0) = {y0}, what is y({t})? Give "
    "the answer to two decimal places.",
    "y = y0 * exp(k * t)", "", (), 2,
    sample=lambda r: {"k": grid(r, "0.01", "0.90", "0.01"), "y0": grid(r, "1.0", "500.0", "0.5"),
                      "t": grid(r, "0.5", "10.0", "0.5")},
    exact=lambda p: frac(p["y0"]) * Fraction(d_exp(frac(p["k"]) * frac(p["t"]))),
    approx=lambda p: float(p["y0"]) * math.exp(float(p["k"]) * float(p["t"])),
    accept=between(10, 99999))

# ===========================================================================
# T7 physics - pool order (frame walk: t7_frame.jsonl), ranks 46 onward
# Rules C1-C3 of claude/phase-t-techqa-plan.md (T3c), D9, D14.
# ===========================================================================


def _expectation_sample(r: random.Random) -> Params:
    p1 = grid(r, "0.05", "0.95", "0.05")
    p2 = canonical(to_decimal(1 - frac(p1), 2))
    a, b = _distinct_grid(r, "10", "400", "5", 2)
    return {"p1": p1, "p2": p2, "a": a, "b": b}


def _effective_stress_sample(r: random.Random) -> Params:
    sigma = grid(r, "150", "600", "5")
    u = grid(r, "5", str(int(sigma) - 30), "5")
    return {"sigma": sigma, "u": u}


def _front_sample(r: random.Random) -> Params:
    p1 = grid(r, "1000.0", "1030.0", "0.5")
    dp = grid(r, "5.0", "30.0", "0.5")
    p2 = canonical(to_decimal(frac(p1) - frac(dp), 1))
    return {"p1": p1, "p2": p2, "d": grid(r, "5", "60", "1")}


t3c("phy.r0046_lc_retardation.v1", ("physics", 46, "Liquid crystal"), "optics",
    "A liquid-crystal cell {d} micrometres thick is filled with a material of birefringence "
    "{dn}. What optical retardation does the cell introduce, in nanometres? Give the answer "
    "to the nearest nanometre.",
    "G = dn * d   [um -> nm]", "nm", ("{v} nm", "{v} nanometres"), 0,
    sample=lambda r: {"d": grid(r, "2.0", "12.0", "0.5"), "dn": grid(r, "0.050", "0.250", "0.005")},
    exact=lambda p: frac(p["dn"]) * frac(p["d"]) * 1000,
    approx=lambda p: float(p["dn"]) * float(p["d"]) * 1000.0,
    accept=between(100, 9999))

t3c("phy.r0047_lorentz_force.v1", ("physics", 47, "Lorentz force"), "electromagnetism",
    "A particle carrying {q} microcoulombs moves at {v} m/s at right angles to a magnetic "
    "field of {B} T. What is the magnitude of the Lorentz force on it, in micronewtons? "
    "Give the answer to one decimal place.",
    "F = q * v * B   [uC -> uN]", "uN", ("{v} uN", "{v} µN", "{v} micronewtons"), 1,
    sample=lambda r: {"q": grid(r, "1.0", "50.0", "0.5"), "v": grid(r, "50", "900", "10"),
                      "B": grid(r, "0.05", "1.50", "0.05")},
    exact=lambda p: frac(p["q"]) * frac(p["v"]) * frac(p["B"]),
    approx=lambda p: float(p["q"]) * float(p["v"]) * float(p["B"]),
    accept=between(100, 99999))

t3c("phy.r0052_degrees_to_milliradians.v1", ("physics", 52, "Radian"),
    "units and measurement",
    "An angle measures {deg} degrees. Taking pi = 3.14159, what is that angle in "
    "milliradians? Give the answer to one decimal place.",
    "theta = deg * pi / 180   [rad -> mrad]", "mrad", ("{v} mrad", "{v} milliradians"), 1,
    sample=lambda r: {"deg": grid(r, "5.0", "90.0", "0.5")},
    exact=lambda p: frac(p["deg"]) * PI5 / 180 * 1000,
    approx=lambda p: float(p["deg"]) * 3.14159 / 180.0 * 1000.0)

t3c("phy.r0055_expectation_value.v1", ("physics", 55, "Expectation value (quantum mechanics)"),
    "quantum mechanics",
    "A measurement gives the value {a} with probability {p1} and the value {b} with "
    "probability {p2}. What is the expectation value of the measurement? Give the answer to "
    "two decimal places.",
    "E = p1 * a + p2 * b", "", (), 2,
    sample=_expectation_sample,
    exact=lambda p: frac(p["p1"]) * frac(p["a"]) + frac(p["p2"]) * frac(p["b"]),
    approx=lambda p: float(p["p1"]) * float(p["a"]) + float(p["p2"]) * float(p["b"]),
    accept=between(10, 999))

t3c("phy.r0056_detector_pairs.v1", ("physics", 56, "Semiconductor detector"),
    "radiation physics",
    "A semiconductor detector absorbs a photon of {E} keV, and {eps} eV of energy is needed "
    "to make one electron-hole pair in it. How many pairs does the photon create? Give the "
    "answer to the nearest whole pair.",
    "n = E / eps   [keV -> eV]", "pairs", ("{v} pairs",), 0,
    sample=lambda r: {"E": grid(r, "10", "500", "5"), "eps": grid(r, "3.0", "5.0", "0.1")},
    exact=lambda p: frac(p["E"]) * 1000 / frac(p["eps"]),
    approx=lambda p: float(p["E"]) * 1000.0 / float(p["eps"]),
    accept=between(1000, 99999))

t3c("phy.r0057_footpound_to_joules.v1", ("physics", 57, "Foot-pound"),
    "units and measurement",
    "A machine does {n} foot-pounds of work. Taking 1 ft*lbf = 1.35582 J, how many joules "
    "is that? Give the answer to two decimal places.",
    "E = n * 1.35582 J", "J", F_J, 2,
    sample=lambda r: {"n": grid(r, "100", "9000", "10")},
    exact=lambda p: frac(p["n"]) * Fraction(135582, 100000),
    approx=lambda p: float(p["n"]) * 1.35582)

t3c("phy.r0058_hydrostatic_pressure.v1", ("physics", 58, "Fluid"), "fluid statics",
    "A column of fluid of density {rho} kg/m^3 stands {h} m deep. Taking g = 9.81 m/s^2, "
    "what is the gauge pressure at its base, in kilopascals? Give the answer to one decimal "
    "place.",
    "p = rho * g * h, g = 9.81   [Pa -> kPa]", "kPa", F_KPA, 1,
    sample=lambda r: {"rho": grid(r, "700", "1400", "10"), "h": grid(r, "0.5", "60.0", "0.5")},
    exact=lambda p: frac(p["rho"]) * Fraction(981, 100) * frac(p["h"]) / 1000,
    approx=lambda p: float(p["rho"]) * 9.81 * float(p["h"]) / 1000.0,
    accept=between(10, 9999))

t3c("phy.r0059_illuminance.v1", ("physics", 59, "Illuminance"), "photometry",
    "A luminous flux of {phi} lm falls evenly on a surface of area {A} m^2. What is the "
    "illuminance on that surface, in lux? Give the answer to one decimal place.",
    "E = phi / A", "lx", ("{v} lx", "{v} lux"), 1,
    sample=lambda r: {"phi": grid(r, "200", "20000", "50"), "A": grid(r, "0.5", "60.0", "0.5")},
    exact=lambda p: frac(p["phi"]) / frac(p["A"]),
    approx=lambda p: float(p["phi"]) / float(p["A"]),
    accept=between(10, 9999))

t3c("phy.r0060_effective_stress.v1", ("physics", 60, "Soil mechanics"), "soil physics",
    "At a point in a soil mass the total vertical stress is {sigma} kPa and the pore water "
    "pressure is {u} kPa. By Terzaghi's principle, what is the effective vertical stress, in "
    "kilopascals? Give the answer to the nearest kilopascal.",
    "sigma' = sigma - u", "kPa", F_KPA, 0,
    sample=_effective_stress_sample,
    exact=lambda p: frac(p["sigma"]) - frac(p["u"]),
    approx=lambda p: float(p["sigma"]) - float(p["u"]),
    accept=between(100, 999))

t3c("phy.r0061_weight.v1", ("physics", 61, "Weight"), "classical mechanics",
    "An object has a mass of {m} kg. Taking g = 9.81 m/s^2, what is its weight, in newtons? "
    "Give the answer to one decimal place.",
    "W = m * g, g = 9.81", "N", F_N, 1,
    sample=lambda r: {"m": grid(r, "5", "900", "1")},
    exact=lambda p: frac(p["m"]) * Fraction(981, 100),
    approx=lambda p: float(p["m"]) * 9.81,
    accept=between(100, 9999))

t3c("phy.r0062_gyroscopic_precession.v1", ("physics", 62, "Precession"), "classical mechanics",
    "A gyroscope has an angular momentum of {L} kg*m^2/s about its spin axis, and a torque "
    "of {tau} N*m acts at right angles to that axis. What is its precession rate, in "
    "milliradians per second? Give the answer to one decimal place.",
    "Omega = tau / L   [rad/s -> mrad/s]", "mrad/s", ("{v} mrad/s",), 1,
    sample=lambda r: {"L": grid(r, "0.20", "9.00", "0.05"), "tau": grid(r, "0.5", "40.0", "0.5")},
    exact=lambda p: frac(p["tau"]) / frac(p["L"]) * 1000,
    approx=lambda p: float(p["tau"]) / float(p["L"]) * 1000.0,
    accept=between(100, 99999))

t3c("phy.r0064_amplitude_probability.v1", ("physics", 64, "Quantum superposition"),
    "quantum mechanics",
    "A qubit is prepared in a superposition whose amplitude for the outcome 0 is {a}. What "
    "is the probability of measuring 0, as a percentage? Give the answer to two decimal "
    "places.",
    "P = a^2 * 100", "%", F_PCT, 2,
    sample=lambda r: {"a": grid(r, "0.10", "0.95", "0.01")},
    exact=lambda p: frac(p["a"]) ** 2 * 100,
    approx=lambda p: float(p["a"]) * float(p["a"]) * 100.0,
    accept=between(1, 95))

t3c("phy.r0065_beer_lambert_absorbance.v1", ("physics", 65, "Beer–Lambert law"),
    "spectroscopy",
    "A solution whose molar absorptivity is {eps} per molar per centimetre and whose "
    "concentration is {c} micromolar is measured in a cell {l} cm long. By the "
    "Beer-Lambert law, what is its absorbance? Give the answer to three decimal places.",
    "A = eps * c * l   [uM -> M]", "", (), 3,
    sample=lambda r: {"eps": grid(r, "500", "20000", "100"), "c": grid(r, "1.0", "90.0", "0.5"),
                      "l": grid(r, "0.5", "5.0", "0.5")},
    exact=lambda p: frac(p["eps"]) * frac(p["c"]) / 1000000 * frac(p["l"]),
    approx=lambda p: float(p["eps"]) * float(p["c"]) * 1e-6 * float(p["l"]),
    accept=between(0.1, 3))

t3c("phy.r0066_electric_potential.v1", ("physics", 66, "Scalar potential"), "electrostatics",
    "A point charge of {q} nC sits alone in vacuum. Taking Coulomb's constant as "
    "8.99 x 10^9 N*m^2/C^2, what is the electric potential {d} m from it, in volts? Give "
    "the answer to one decimal place.",
    "V = k * q / d, k = 8.99e9   [nC]", "V", ("{v} V", "{v} volts"), 1,
    sample=lambda r: {"q": grid(r, "5", "900", "5"), "d": grid(r, "0.05", "2.00", "0.05")},
    exact=lambda p: Fraction(899, 100) * frac(p["q"]) / frac(p["d"]),
    approx=lambda p: 8.99 * float(p["q"]) / float(p["d"]),
    accept=between(100, 99999))

t3c("phy.r0067_pressure_gradient.v1", ("physics", 67, "Pressure gradient"), "fluid statics",
    "Across a weather front the pressure falls from {p1} hPa to {p2} hPa over {d} km. What "
    "is the pressure gradient, in pascals per kilometre? Give the answer to one decimal "
    "place.",
    "G = (p1 - p2) / d   [hPa -> Pa]", "Pa/km", ("{v} Pa/km",), 1,
    sample=_front_sample,
    exact=lambda p: (frac(p["p1"]) - frac(p["p2"])) * 100 / frac(p["d"]),
    approx=lambda p: (float(p["p1"]) - float(p["p2"])) * 100.0 / float(p["d"]),
    accept=between(10, 9999))

t3c("phy.r0069_tablespoons_to_millilitres.v1", ("physics", 69, "Approximate measures"),
    "units and measurement",
    "A recipe calls for {n} tablespoons of a liquid. Taking one tablespoon as 14.79 mL, "
    "what volume is that, in millilitres? Give the answer to one decimal place.",
    "V = n * 14.79 mL", "mL", ("{v} mL", "{v} millilitres"), 1,
    sample=lambda r: {"n": grid(r, "8", "900", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(1479, 100),
    approx=lambda p: float(p["n"]) * 14.79)

t3c("phy.r0070_impedance_magnitude.v1", ("physics", 70, "Electrical impedance"),
    "electrical circuits",
    "A circuit has a resistance of {R} ohms and a reactance of {X} ohms. What is the "
    "magnitude of its impedance, in ohms? Give the answer to two decimal places.",
    "|Z| = sqrt(R^2 + X^2)", "ohm", ("{v} ohms", "{v} Ω"), 2,
    sample=lambda r: {"R": grid(r, "10", "900", "5"), "X": grid(r, "10", "900", "5")},
    exact=lambda p: Fraction(d_sqrt(frac(p["R"]) ** 2 + frac(p["X"]) ** 2)),
    approx=lambda p: math.sqrt(float(p["R"]) ** 2 + float(p["X"]) ** 2),
    accept=between(100, 9999))

t3c("phy.r0072_angular_frequency.v1", ("physics", 72, "Angular frequency"),
    "classical mechanics",
    "A rotor turns at {f} Hz. Taking pi = 3.14159, what is its angular frequency, in "
    "radians per second? Give the answer to two decimal places.",
    "omega = 2 * pi * f", "rad/s", ("{v} rad/s",), 2,
    sample=lambda r: {"f": grid(r, "1.0", "900.0", "0.5")},
    exact=lambda p: 2 * PI5 * frac(p["f"]),
    approx=lambda p: 6.28318 * float(p["f"]),
    accept=between(10, 9999))

t3c("phy.r0074_conductance.v1", ("physics", 74, "Siemens (unit)"), "electrical circuits",
    "A resistor has a resistance of {R} ohms. What is its conductance, in millisiemens? "
    "Give the answer to two decimal places.",
    "G = 1 / R   [S -> mS]", "mS", ("{v} mS", "{v} millisiemens"), 2,
    sample=lambda r: {"R": grid(r, "10", "900", "1")},
    exact=lambda p: Fraction(1000) / frac(p["R"]),
    approx=lambda p: 1000.0 / float(p["R"]),
    accept=between(1, 99))

t3c("phy.r0077_reynolds_number.v1", ("physics", 77, "Fluid mechanics"), "fluid dynamics",
    "A liquid of density {rho} kg/m^3 and dynamic viscosity {mu} Pa*s flows at {v} m/s "
    "through a pipe {D} m across. What is the Reynolds number of the flow? Give the answer "
    "to the nearest whole number.",
    "Re = rho * v * D / mu", "", (), 0,
    sample=lambda r: {"rho": grid(r, "800", "1200", "10"), "v": grid(r, "0.1", "5.0", "0.1"),
                      "D": grid(r, "0.01", "0.50", "0.01"),
                      "mu": grid(r, "0.001", "0.010", "0.001")},
    exact=lambda p: frac(p["rho"]) * frac(p["v"]) * frac(p["D"]) / frac(p["mu"]),
    approx=lambda p: float(p["rho"]) * float(p["v"]) * float(p["D"]) / float(p["mu"]),
    accept=between(100, 99999))

t3c("phy.r0080_graham_effusion.v1", ("physics", 80, "Effusion"), "kinetic theory",
    "Two gases have molar masses of {M1} g/mol and {M2} g/mol. By Graham's law, how many "
    "times faster does the first effuse than the second? Give the answer to two decimal "
    "places.",
    "ratio = sqrt(M2 / M1)", "", (), 2,
    sample=lambda r: {"M1": grid(r, "2.0", "150.0", "0.5"), "M2": grid(r, "2.0", "150.0", "0.5")},
    exact=lambda p: Fraction(d_sqrt(frac(p["M2"]) / frac(p["M1"]))),
    approx=lambda p: math.sqrt(float(p["M2"]) / float(p["M1"])),
    accept=between(1.05, 9))

t3c("phy.r0081_caesium_cycles.v1", ("physics", 81, "Caesium standard"), "metrology",
    "The caesium standard defines the second as 9 192 631 770 cycles of the caesium "
    "transition. How many whole cycles pass in {t} nanoseconds? Give the answer to the "
    "nearest cycle.",
    "n = 9192631770 * t   [ns -> s]", "cycles", ("{v} cycles",), 0,
    sample=lambda r: {"t": grid(r, "20", "9000", "10")},
    exact=lambda p: Fraction(9192631770) * frac(p["t"]) / 1000000000,
    approx=lambda p: 9.19263177 * float(p["t"]),
    accept=between(100, 99999))

t3c("phy.r0082_power_from_energy.v1", ("physics", 82, "Power (physics)"), "classical mechanics",
    "A heater transfers {E} kJ of energy in {t} seconds. What is its average power output, "
    "in watts? Give the answer to the nearest watt.",
    "P = E / t   [kJ -> J]", "W", F_W, 0,
    sample=lambda r: {"E": grid(r, "100", "9000", "50"), "t": grid(r, "5", "900", "5")},
    exact=lambda p: frac(p["E"]) * 1000 / frac(p["t"]),
    approx=lambda p: float(p["E"]) * 1000.0 / float(p["t"]),
    accept=between(100, 99999))

t3c("phy.r0085_mass_defect_energy.v1", ("physics", 85, "Binding energy"), "nuclear physics",
    "A nucleus has a mass defect of {dm} atomic mass units. Taking 1 u as "
    "931.494 MeV/c^2, what is its binding energy, in megaelectronvolts? Give the answer to "
    "two decimal places.",
    "E = dm * 931.494 MeV", "MeV", ("{v} MeV", "{v} megaelectronvolts"), 2,
    sample=lambda r: {"dm": grid(r, "0.100", "9.000", "0.001")},
    exact=lambda p: frac(p["dm"]) * Fraction(931494, 1000),
    approx=lambda p: float(p["dm"]) * 931.494,
    accept=between(100, 9999))

t3c("phy.r0089_bubble_excess_pressure.v1", ("physics", 89, "Surface tension"), "fluid statics",
    "A soap bubble of radius {r} mm is blown from a liquid of surface tension {gamma} N/m. "
    "Taking the excess pressure inside the bubble as four times the surface tension divided "
    "by the radius, what is that excess pressure, in pascals? Give the answer to one decimal "
    "place.",
    "dp = 4 * gamma / r   [mm -> m]", "Pa", ("{v} Pa", "{v} pascals"), 1,
    sample=lambda r: {"r": grid(r, "0.5", "20.0", "0.5"),
                      "gamma": grid(r, "0.020", "0.080", "0.001")},
    exact=lambda p: 4 * frac(p["gamma"]) / frac(p["r"]) * 1000,
    approx=lambda p: 4000.0 * float(p["gamma"]) / float(p["r"]),
    accept=between(10, 9999))

t3c("phy.r0090_faraday_emf.v1", ("physics", 90, "Faraday's law of induction"),
    "electromagnetism",
    "A coil of {N} turns links a magnetic flux that changes by {dPhi} Wb in {dt} s. What is "
    "the magnitude of the emf induced in the coil, in volts? Give the answer to one decimal "
    "place.",
    "emf = N * dPhi / dt", "V", ("{v} V", "{v} volts"), 1,
    sample=lambda r: {"N": grid(r, "50", "900", "10"), "dPhi": grid(r, "0.010", "0.200", "0.005"),
                      "dt": grid(r, "0.05", "1.00", "0.05")},
    exact=lambda p: frac(p["N"]) * frac(p["dPhi"]) / frac(p["dt"]),
    approx=lambda p: float(p["N"]) * float(p["dPhi"]) / float(p["dt"]),
    accept=between(10, 9999))

t3c("phy.r0094_parallel_resistance.v1", ("physics", 94, "Kirchhoff's circuit laws"),
    "electrical circuits",
    "Two resistors of {R1} ohms and {R2} ohms are joined in parallel. By Kirchhoff's "
    "circuit laws, what is their combined resistance, in ohms? Give the answer to two "
    "decimal places.",
    "Rp = R1 * R2 / (R1 + R2)", "ohm", ("{v} ohms", "{v} Ω"), 2,
    sample=lambda r: {"R1": e12_resistor(r, (1, 10, 100)), "R2": e12_resistor(r, (1, 10, 100))},
    exact=lambda p: frac(p["R1"]) * frac(p["R2"]) / (frac(p["R1"]) + frac(p["R2"])),
    approx=lambda p: float(p["R1"]) * float(p["R2"]) / (float(p["R1"]) + float(p["R2"])),
    accept=between(1, 9999))

# ===========================================================================
# T7 maths - pool order (frame walk: t7_frame.jsonl), ranks 45 onward
# Rules C1-C3 of claude/phase-t-techqa-plan.md (T3c), D9, D14.
# ===========================================================================

SMALL_PRIMES = ("11", "13", "17", "19", "23", "29", "31", "37", "41", "43", "47", "53")


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _gamma_sample(r: random.Random) -> Params:
    n = grid(r, "6", "12", "1")
    k = grid(r, "2", str(int(n) - 2), "1")
    return {"n": n, "k": k}


def _two_primes(r: random.Random) -> Params:
    p = pick(r, SMALL_PRIMES)
    q = pick(r, SMALL_PRIMES)
    while q == p:
        q = pick(r, SMALL_PRIMES)
    return {"p": p, "q": q}


def _forest_sample(r: random.Random) -> Params:
    n = grid(r, "150", "900", "1")
    e = grid(r, "20", str(int(n) - 100), "1")
    return {"n": n, "e": e}


def _euler_sample(r: random.Random) -> Params:
    V = grid(r, "50", "400", "1")
    E = str(int(V) + int(grid(r, "100", "600", "1")))
    return {"V": V, "E": E}


def _slope_sample(r: random.Random) -> Params:
    x1 = grid(r, "1", "40", "1")
    x2 = str(int(x1) + int(grid(r, "2", "60", "1")))
    y1 = grid(r, "1", "40", "1")
    y2 = str(int(y1) + int(grid(r, "3", "400", "1")))
    return {"x1": x1, "x2": x2, "y1": y1, "y2": y2}


def _series_sample(r: random.Random) -> Params:
    return {"n": grid(r, "10", "90", "1"), "a1": grid(r, "1", "50", "1"),
            "an": grid(r, "60", "400", "1")}


t3c("math.r0045_diagonal_determinant.v1", ("maths", 45, "Diagonal matrix"), "linear algebra",
    "A 3 x 3 diagonal matrix has {a}, {b} and {c} on its main diagonal and zeros elsewhere. "
    "What is its determinant? Give the answer as a whole number.",
    "det = a * b * c", "", (), 0,
    sample=lambda r: {"a": grid(r, "4", "18", "1"), "b": grid(r, "4", "18", "1"),
                      "c": grid(r, "4", "18", "1")},
    exact=lambda p: frac(p["a"]) * frac(p["b"]) * frac(p["c"]),
    approx=lambda p: float(p["a"]) * float(p["b"]) * float(p["c"]),
    accept=between(100, 9999))

t3c("math.r0046_linear_inequality_bound.v1", ("maths", 46, "Inequality (mathematics)"),
    "algebra",
    "What is the smallest value of x for which {a}x + {b} is at least {c}? Give the answer "
    "to two decimal places.",
    "x = (c - b) / a", "", (), 2,
    sample=lambda r: {"a": grid(r, "2", "15", "1"), "b": grid(r, "5", "90", "1"),
                      "c": grid(r, "100", "900", "1")},
    exact=lambda p: (frac(p["c"]) - frac(p["b"])) / frac(p["a"]),
    approx=lambda p: (float(p["c"]) - float(p["b"])) / float(p["a"]),
    accept=between(1, 9999))

t3c("math.r0048_totient_of_pq.v1", ("maths", 48, "Coprime integers"), "number theory",
    "The numbers {p} and {q} are both prime. How many of the integers from 1 to their "
    "product are coprime to that product? Give the answer as a whole number.",
    "phi(pq) = (p - 1) * (q - 1)", "", (), 0,
    sample=_two_primes,
    exact=lambda p: (frac(p["p"]) - 1) * (frac(p["q"]) - 1),
    approx=lambda p: (float(p["p"]) - 1.0) * (float(p["q"]) - 1.0),
    accept=between(100, 9999))

t3c("math.r0056_gamma_ratio.v1", ("maths", 56, "Gamma function"), "analysis",
    "The gamma function satisfies Gamma(n) = (n - 1)! at every positive integer n. What is "
    "Gamma({n}) divided by Gamma({k})? Give the answer as a whole number.",
    "Gamma(n) / Gamma(k) = (n - 1)! / (k - 1)!", "", (), 0,
    sample=_gamma_sample,
    exact=lambda p: Fraction(math.factorial(int(p["n"]) - 1), math.factorial(int(p["k"]) - 1)),
    approx=lambda p: math.factorial(int(p["n"]) - 1) / math.factorial(int(p["k"]) - 1),
    accept=between(100, 99999))

t3c("math.r0064_domain_of_sqrt.v1", ("maths", 64, "Domain of a function"), "analysis",
    "What is the smallest value of x in the domain of the real function "
    "sqrt({a}x - {c})? Give the answer to two decimal places.",
    "x = c / a", "", (), 2,
    sample=lambda r: {"a": grid(r, "2", "15", "1"), "c": grid(r, "100", "900", "1")},
    exact=lambda p: frac(p["c"]) / frac(p["a"]),
    approx=lambda p: float(p["c"]) / float(p["a"]),
    accept=between(1, 9999))

t3c("math.r0065_arithmetic_series_sum.v1", ("maths", 65, "Summation"), "algebra",
    "An arithmetic progression of {n} terms begins at {a1} and ends at {an}. What is the "
    "sum of its terms? Give the answer as a whole number.",
    "S = n * (a1 + an) / 2", "", (), 0,
    sample=_series_sample,
    exact=lambda p: frac(p["n"]) * (frac(p["a1"]) + frac(p["an"])) / 2,
    approx=lambda p: float(p["n"]) * (float(p["a1"]) + float(p["an"])) / 2.0,
    accept=between(100, 99999))

t3c("math.r0066_forest_components.v1", ("maths", 66, "Component (graph theory)"),
    "graph theory",
    "A forest, that is a graph with no cycles, has {n} vertices and {e} edges. How many "
    "connected components does it have? Give the answer as a whole number.",
    "c = n - e", "", (), 0,
    sample=_forest_sample,
    exact=lambda p: frac(p["n"]) - frac(p["e"]),
    approx=lambda p: float(p["n"]) - float(p["e"]),
    accept=between(100, 999))

t3c("math.r0067_held_karp_work.v1", ("maths", 67, "Held–Karp algorithm"), "combinatorics",
    "The Held-Karp algorithm solves the travelling salesman problem in time proportional to "
    "n^2 times 2^n. For {n} cities, what is the value of that expression? Give the answer as "
    "a whole number.",
    "W = n^2 * 2^n", "", (), 0,
    sample=lambda r: {"n": pick(r, ("5", "6", "7", "8", "9"))},
    exact=lambda p: frac(p["n"]) ** 2 * 2 ** int(p["n"]),
    approx=lambda p: float(p["n"]) ** 2 * float(2 ** int(p["n"])),
    accept=between(100, 99999))

t3c("math.r0068_lyapunov_exponent.v1", ("maths", 68, "Lyapunov exponent"),
    "dynamical systems",
    "Two trajectories of a dynamical system start {d0} apart and are {d} apart after {t} "
    "time units. Taking the Lyapunov exponent as the natural logarithm of the ratio of "
    "those separations divided by the elapsed time, what is it? Give the answer to three "
    "decimal places.",
    "lambda = ln(d / d0) / t", "", (), 3,
    sample=lambda r: {"d0": grid(r, "0.001", "0.100", "0.001"), "d": grid(r, "1.0", "90.0", "0.5"),
                      "t": grid(r, "2", "40", "1")},
    exact=lambda p: Fraction(d_ln(frac(p["d"]) / frac(p["d0"]))) / frac(p["t"]),
    approx=lambda p: math.log(float(p["d"]) / float(p["d0"])) / float(p["t"]),
    accept=between(0.1, 9))

t3c("math.r0070_affine_image.v1", ("maths", 70, "Affine transformation"), "geometry",
    "An affine transformation of the real line sends x to {s}x + {t}. What is the image of "
    "{x} under it? Give the answer as a whole number.",
    "x' = s * x + t", "", (), 0,
    sample=lambda r: {"s": grid(r, "2", "15", "1"), "t": grid(r, "5", "90", "1"),
                      "x": grid(r, "2", "40", "1")},
    exact=lambda p: frac(p["s"]) * frac(p["x"]) + frac(p["t"]),
    approx=lambda p: float(p["s"]) * float(p["x"]) + float(p["t"]),
    accept=between(100, 9999))

t3c("math.r0072_truth_table_rows.v1", ("maths", 72, "Tautology (logic)"), "logic",
    "A truth table for a formula with {n} distinct propositional variables has how many "
    "rows? Give the answer as a whole number.",
    "rows = 2^n", "", (), 0,
    sample=lambda r: {"n": grid(r, "7", "16", "1")},
    exact=lambda p: Fraction(2 ** int(p["n"])),
    approx=lambda p: float(2 ** int(p["n"])),
    accept=between(100, 99999))

t3c("math.r0074_euler_faces.v1", ("maths", 74, "Planar graph"), "graph theory",
    "A connected planar graph has {V} vertices and {E} edges. By Euler's formula "
    "V - E + F = 2, how many faces does its planar embedding have? Give the answer as a "
    "whole number.",
    "F = E - V + 2", "", (), 0,
    sample=_euler_sample,
    exact=lambda p: frac(p["E"]) - frac(p["V"]) + 2,
    approx=lambda p: float(p["E"]) - float(p["V"]) + 2.0,
    accept=between(100, 999))

t3c("math.r0075_nth_root.v1", ("maths", 75, "Nth root"), "algebra",
    "What is the {n}th root of {x}? Give the answer to three decimal places.",
    "r = x^(1 / n)", "", (), 3,
    sample=lambda r: {"n": pick(r, ("3", "4", "5")), "x": grid(r, "200", "9000", "1")},
    exact=lambda p: Fraction(d_exp(Fraction(d_ln(p["x"])) / frac(p["n"]))),
    approx=lambda p: float(p["x"]) ** (1.0 / float(p["n"])),
    accept=between(1, 99))

t3c("math.r0076_derivative_of_tan.v1", ("maths", 76, "Differentiation of trigonometric functions"),
    "calculus",
    "The derivative of tan x is 1 / cos^2 x. What is the derivative of tan x at x = {deg} "
    "degrees? Give the answer to three decimal places.",
    "d/dx tan = 1 / cos^2", "", (), 3,
    sample=lambda r: {"deg": grid(r, "5.0", "80.0", "0.5")},
    exact=lambda p: 1 / Fraction(d_cos_deg(p["deg"])) ** 2,
    approx=lambda p: 1.0 / math.cos(math.radians(float(p["deg"]))) ** 2,
    accept=between(1.05, 99))

t3c("math.r0081_boolean_lattice_edges.v1", ("maths", 81, "Hasse diagram"), "order theory",
    "The Hasse diagram of the subsets of an {n}-element set, ordered by inclusion, has how "
    "many covering pairs, that is n times 2^(n-1)? Give the answer as a whole number.",
    "E = n * 2^(n - 1)", "", (), 0,
    sample=lambda r: {"n": grid(r, "6", "12", "1")},
    exact=lambda p: frac(p["n"]) * 2 ** (int(p["n"]) - 1),
    approx=lambda p: float(p["n"]) * float(2 ** (int(p["n"]) - 1)),
    accept=between(100, 99999))

t3c("math.r0082_random_walk_sd.v1", ("maths", 82, "Stochastic process"), "probability",
    "A random walk takes {n} independent steps, each with standard deviation {s}. What is "
    "the standard deviation of its position after those steps? Give the answer to one "
    "decimal place.",
    "sd = s * sqrt(n)", "", (), 1,
    sample=lambda r: {"n": grid(r, "16", "900", "1"), "s": grid(r, "5.0", "40.0", "0.5")},
    exact=lambda p: frac(p["s"]) * Fraction(d_sqrt(frac(p["n"]))),
    approx=lambda p: float(p["s"]) * math.sqrt(float(p["n"])),
    accept=between(10, 9999))

t3c("math.r0084_logistic_map_step.v1", ("maths", 84, "Dynamical system"), "dynamical systems",
    "The logistic map sends x to {r}x(1 - x). Starting from x = {x}, what is the value "
    "after one step? Give the answer to four decimal places.",
    "x' = r * x * (1 - x)", "", (), 4,
    sample=lambda r: {"r": grid(r, "2.50", "3.90", "0.05"), "x": grid(r, "0.05", "0.95", "0.01")},
    exact=lambda p: frac(p["r"]) * frac(p["x"]) * (1 - frac(p["x"])),
    approx=lambda p: float(p["r"]) * float(p["x"]) * (1.0 - float(p["x"])),
    accept=between(0.05, 0.99))

t3c("math.r0087_e_limit_term.v1", ("maths", 87, "E (mathematical constant)"), "analysis",
    "The number e is the limit of (1 + 1/n)^n as n grows. What is the value of that "
    "expression at n = {n}? Give the answer to four decimal places.",
    "t = (1 + 1 / n)^n", "", (), 4,
    sample=lambda r: {"n": grid(r, "10", "900", "1")},
    exact=lambda p: (1 + Fraction(1, int(p["n"]))) ** int(p["n"]),
    approx=lambda p: (1.0 + 1.0 / float(p["n"])) ** float(p["n"]),
    accept=between(2.5, 2.8))

t3c("math.r0090_cayley_graph_edges.v1", ("maths", 90, "Cayley graph"), "graph theory",
    "A Cayley graph of a group of order {n} is drawn with {s} generators, each generator "
    "and its inverse giving one undirected edge at every vertex. How many edges does the "
    "graph have? Give the answer as a whole number.",
    "E = n * s", "", (), 0,
    sample=lambda r: {"n": grid(r, "50", "900", "1"), "s": grid(r, "2", "9", "1")},
    exact=lambda p: frac(p["n"]) * frac(p["s"]),
    approx=lambda p: float(p["n"]) * float(p["s"]),
    accept=between(100, 99999))

t3c("math.r0091_residue_integral.v1", ("maths", 91, "Residue theorem"), "complex analysis",
    "A meromorphic function has a single simple pole inside a closed contour, and the "
    "residue there is {R}. By the residue theorem the contour integral is 2*pi*i times that "
    "residue; taking pi = 3.14159, what is the magnitude of the integral? Give the answer "
    "to three decimal places.",
    "|I| = 2 * pi * R", "", (), 3,
    sample=lambda r: {"R": grid(r, "1.0", "900.0", "0.5")},
    exact=lambda p: 2 * PI5 * frac(p["R"]),
    approx=lambda p: 6.28318 * float(p["R"]),
    accept=between(1, 9999))

t3c("math.r0092_line_slope.v1", ("maths", 92, "Line (geometry)"), "geometry",
    "A straight line passes through the points ({x1}, {y1}) and ({x2}, {y2}). What is its "
    "slope? Give the answer to three decimal places.",
    "m = (y2 - y1) / (x2 - x1)", "", (), 3,
    sample=_slope_sample,
    exact=lambda p: (frac(p["y2"]) - frac(p["y1"])) / (frac(p["x2"]) - frac(p["x1"])),
    approx=lambda p: (float(p["y2"]) - float(p["y1"])) / (float(p["x2"]) - float(p["x1"])),
    accept=between(0.1, 99))

t3c("math.r0097_cubic_inflection.v1", ("maths", 97, "Inflection point"), "calculus",
    "The cubic f(x) = {a}x^3 - {b}x^2 has an inflection point where its second derivative "
    "vanishes. At which value of x is that? Give the answer to three decimal places.",
    "x = b / (3 * a)", "", (), 3,
    sample=lambda r: {"a": grid(r, "1", "15", "1"), "b": grid(r, "5", "400", "1")},
    exact=lambda p: frac(p["b"]) / (3 * frac(p["a"])),
    approx=lambda p: float(p["b"]) / (3.0 * float(p["a"])),
    accept=between(0.1, 99))

t3c("math.r0098_sphere_volume.v1", ("maths", 98, "Volume"), "geometry",
    "A sphere has a radius of {r} units. Taking pi = 3.14159, what is its volume, in cubic "
    "units? Give the answer to one decimal place.",
    "V = 4 * pi * r^3 / 3", "", (), 1,
    sample=lambda r: {"r": grid(r, "1.0", "30.0", "0.5")},
    exact=lambda p: 4 * PI5 * frac(p["r"]) ** 3 / 3,
    approx=lambda p: 4.0 * 3.14159 * float(p["r"]) ** 3 / 3.0,
    accept=between(100, 99999))

t3c("math.r0104_standard_error.v1", ("maths", 104, "Sampling error"), "statistics",
    "A population has a standard deviation of {s}, and a sample of {n} observations is "
    "drawn from it. What is the standard error of the sample mean? Give the answer to three "
    "decimal places.",
    "se = s / sqrt(n)", "", (), 3,
    sample=lambda r: {"s": grid(r, "10", "900", "1"), "n": grid(r, "9", "900", "1")},
    exact=lambda p: frac(p["s"]) / Fraction(d_sqrt(frac(p["n"]))),
    approx=lambda p: float(p["s"]) / math.sqrt(float(p["n"])),
    accept=between(1, 999))

t3c("math.r0105_rectangle_perimeter.v1", ("maths", 105, "Perimeter"), "geometry",
    "A rectangle measures {a} units by {b} units. What is its perimeter, in units? Give the "
    "answer to one decimal place.",
    "P = 2 * (a + b)", "", (), 1,
    sample=lambda r: {"a": grid(r, "1.5", "90.0", "0.5"), "b": grid(r, "1.5", "90.0", "0.5")},
    exact=lambda p: 2 * (frac(p["a"]) + frac(p["b"])),
    approx=lambda p: 2.0 * (float(p["a"]) + float(p["b"])),
    accept=between(100, 999))

t3c("math.r0106_horizontal_asymptote.v1", ("maths", 106, "Asymptote"), "analysis",
    "What is the horizontal asymptote of the rational function ({a}x + {b}) / ({c}x + {d}), "
    "that is its limit as x grows without bound? Give the answer to three decimal places.",
    "y = a / c", "", (), 3,
    sample=lambda r: {"a": grid(r, "2", "90", "1"), "b": grid(r, "2", "90", "1"),
                      "c": grid(r, "2", "90", "1"), "d": grid(r, "2", "90", "1")},
    exact=lambda p: frac(p["a"]) / frac(p["c"]),
    approx=lambda p: float(p["a"]) / float(p["c"]),
    accept=between(0.1, 99))

t3c("math.r0109_arithmetic_term.v1", ("maths", 109, "Sequence"), "algebra",
    "An arithmetic sequence starts at {a} and goes up by {d} at each step. What is its "
    "{n}th term? Give the answer as a whole number.",
    "a_n = a + (n - 1) * d", "", (), 0,
    sample=lambda r: {"a": grid(r, "2", "90", "1"), "d": grid(r, "2", "40", "1"),
                      "n": grid(r, "5", "60", "1")},
    exact=lambda p: frac(p["a"]) + (frac(p["n"]) - 1) * frac(p["d"]),
    approx=lambda p: float(p["a"]) + (float(p["n"]) - 1.0) * float(p["d"]),
    accept=between(100, 9999))

t3c("math.r0110_reflection_image.v1", ("maths", 110, "Reflection (mathematics)"), "geometry",
    "A point at x = {x} on the real line is reflected in the point x = {a}. What is the "
    "image's coordinate? Give the answer as a whole number.",
    "x' = 2 * a - x", "", (), 0,
    sample=lambda r: {"a": grid(r, "50", "900", "1"), "x": grid(r, "1", "40", "1")},
    exact=lambda p: 2 * frac(p["a"]) - frac(p["x"]),
    approx=lambda p: 2.0 * float(p["a"]) - float(p["x"]),
    accept=between(100, 9999))

t3c("math.r0116_push_relabel_work.v1", ("maths", 116, "Push–relabel maximum flow algorithm"),
    "combinatorics",
    "The push-relabel algorithm runs in time proportional to V^2 times E on a graph with V "
    "vertices and E edges. For V = {V} and E = {E}, what is the value of that expression? "
    "Give the answer as a whole number.",
    "W = V^2 * E", "", (), 0,
    sample=lambda r: {"V": grid(r, "5", "40", "1"), "E": grid(r, "10", "200", "1")},
    exact=lambda p: frac(p["V"]) ** 2 * frac(p["E"]),
    approx=lambda p: float(p["V"]) ** 2 * float(p["E"]),
    accept=between(100, 99999))

t3c("math.r0122_fibonacci_term.v1", ("maths", 122, "Fibonacci sequence"), "number theory",
    "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5, each term being the sum of the two "
    "before it. Counting 0 as the zeroth term, what is its {n}th term? Give the answer as a "
    "whole number.",
    "F(n) = F(n - 1) + F(n - 2)", "", (), 0,
    sample=lambda r: {"n": grid(r, "12", "25", "1")},
    exact=lambda p: Fraction(_fib(int(p["n"]))),
    approx=lambda p: float(_fib(int(p["n"]))),
    accept=between(100, 99999))

t3c("math.r0124_coefficient_of_variation.v1", ("maths", 124, "Descriptive statistics"),
    "statistics",
    "A sample has a mean of {m} and a standard deviation of {s}. What is its coefficient of "
    "variation, as a percentage? Give the answer to two decimal places.",
    "CV = s / m * 100", "%", F_PCT, 2,
    sample=lambda r: {"m": grid(r, "20", "900", "1"), "s": grid(r, "5", "400", "1")},
    exact=lambda p: frac(p["s"]) / frac(p["m"]) * 100,
    approx=lambda p: float(p["s"]) / float(p["m"]) * 100.0,
    accept=between(1, 99))

t3c("math.r0126_dot_product.v1", ("maths", 126, "Inner product space"), "linear algebra",
    "Two vectors in the plane are ({a1}, {a2}) and ({b1}, {b2}). What is their standard "
    "inner product? Give the answer as a whole number.",
    "a . b = a1 * b1 + a2 * b2", "", (), 0,
    sample=lambda r: {"a1": grid(r, "2", "30", "1"), "a2": grid(r, "2", "30", "1"),
                      "b1": grid(r, "2", "30", "1"), "b2": grid(r, "2", "30", "1")},
    exact=lambda p: frac(p["a1"]) * frac(p["b1"]) + frac(p["a2"]) * frac(p["b2"]),
    approx=lambda p: float(p["a1"]) * float(p["b1"]) + float(p["a2"]) * float(p["b2"]),
    accept=between(100, 9999))

t3c("math.r0130_product_rule_value.v1", ("maths", 130, "Product rule"), "calculus",
    "Let f(x) = {a}x and g(x) = {b}x^2. By the product rule, what is the derivative of "
    "their product at x = {x}? Give the answer as a whole number.",
    "(fg)' = 3 * a * b * x^2", "", (), 0,
    sample=lambda r: {"a": grid(r, "2", "12", "1"), "b": grid(r, "2", "12", "1"),
                      "x": grid(r, "1", "6", "1")},
    exact=lambda p: 3 * frac(p["a"]) * frac(p["b"]) * frac(p["x"]) ** 2,
    approx=lambda p: 3.0 * float(p["a"]) * float(p["b"]) * float(p["x"]) ** 2,
    accept=between(100, 99999))

t3c("math.r0133_isosceles_apex.v1", ("maths", 133, "Isosceles triangle"), "geometry",
    "An isosceles triangle has base angles of {beta} degrees each. What is its apex angle, "
    "in degrees? Give the answer to one decimal place.",
    "apex = 180 - 2 * beta", "", (), 1,
    sample=lambda r: {"beta": grid(r, "10.0", "85.0", "0.5")},
    exact=lambda p: 180 - 2 * frac(p["beta"]),
    approx=lambda p: 180.0 - 2.0 * float(p["beta"]),
    accept=between(10, 160))

# ===========================================================================
# T7 chemistry - pool order (frame walk: t7_frame.jsonl), ranks 46 onward
# Rules C1-C3 of claude/phase-t-techqa-plan.md (T3c), D9, D14.
# ===========================================================================

LN10 = Fraction(d_ln(10))


def _isotope_sample(r: random.Random) -> Params:
    a1 = grid(r, "5.0", "95.0", "0.5")
    a2 = canonical(to_decimal(100 - frac(a1), 1))
    m1 = grid(r, "50.0", "120.0", "0.5")
    m2 = canonical(to_decimal(frac(m1) + frac(grid(r, "1.0", "6.0", "0.5")), 1))
    return {"a1": a1, "a2": a2, "m1": m1, "m2": m2}


def _relative_error_sample(r: random.Random) -> Params:
    t = grid(r, "20.0", "900.0", "0.5")
    m = canonical(to_decimal(frac(t) * (1 + frac(grid(r, "0.02", "0.60", "0.01"))), 1))
    return {"t": t, "m": m}


def _yield_sample(r: random.Random) -> Params:
    th = grid(r, "10.0", "900.0", "0.5")
    ac = canonical(to_decimal(frac(th) * frac(grid(r, "0.15", "0.95", "0.01")), 1))
    return {"th": th, "ac": ac}


def _adsorption_sample(r: random.Random) -> Params:
    C0 = grid(r, "50", "900", "5")
    Ce = grid(r, "5", str(int(C0) - 20), "5")
    return {"C0": C0, "Ce": Ce, "V": grid(r, "0.5", "20.0", "0.5"),
            "m": grid(r, "0.5", "10.0", "0.5")}


def _enthalpy_sample(r: random.Random) -> Params:
    Hp1 = grid(r, "100", "400", "5")
    Hp2 = grid(r, "100", "400", "5")
    Hr = str(int(Hp1) + int(Hp2) + int(grid(r, "100", "900", "5")))
    return {"Hr": Hr, "Hp1": Hp1, "Hp2": Hp2}


def _tanimoto_sample(r: random.Random) -> Params:
    a = grid(r, "40", "300", "1")
    b = grid(r, "40", "300", "1")
    c = grid(r, "10", str(min(int(a), int(b)) - 5), "1")
    return {"a": a, "b": b, "c": c}


t3c("chem.r0046_sulfide_mass_percent.v1", ("chemistry", 46, "Calcium sulfide"),
    "stoichiometry",
    "A metal sulfide has the formula MS, where the metal M has a molar mass of {MA} g/mol "
    "and sulfur has a molar mass of 32.06 g/mol. What percentage of the compound's mass is "
    "sulfur? Give the answer to two decimal places.",
    "w = 32.06 / (MA + 32.06) * 100", "%", F_PCT, 2,
    sample=lambda r: {"MA": grid(r, "24.0", "200.0", "0.1")},
    exact=lambda p: Fraction(3206, 100) / (frac(p["MA"]) + Fraction(3206, 100)) * 100,
    approx=lambda p: 32.06 / (float(p["MA"]) + 32.06) * 100.0,
    accept=between(10, 70))

t3c("chem.r0047_isoelectric_point.v1", ("chemistry", 47, "Zwitterion"), "physical chemistry",
    "An amino acid is a zwitterion between its two pKa values, {pKa1} and {pKa2}. Taking "
    "the isoelectric point as the mean of those two values, what is it? Give the answer to "
    "two decimal places.",
    "pI = (pKa1 + pKa2) / 2", "", (), 2,
    sample=lambda r: {"pKa1": grid(r, "1.80", "2.60", "0.01"),
                      "pKa2": grid(r, "8.80", "10.60", "0.01")},
    exact=lambda p: (frac(p["pKa1"]) + frac(p["pKa2"])) / 2,
    approx=lambda p: (float(p["pKa1"]) + float(p["pKa2"])) / 2.0,
    accept=between(1, 14))

t3c("chem.r0050_decay_constant.v1", ("chemistry", 50, "Cobalt-60"), "nuclear chemistry",
    "A radionuclide has a half-life of {T} years. Taking the decay constant as the natural "
    "logarithm of 2 divided by the half-life, what is it, per year? Give the answer to four "
    "decimal places.",
    "lambda = ln(2) / T", "/yr", ("{v} /yr", "{v} per year"), 4,
    sample=lambda r: {"T": grid(r, "1.0", "90.0", "0.5")},
    exact=lambda p: Fraction(d_ln(2)) / frac(p["T"]),
    approx=lambda p: 0.6931471805599453 / float(p["T"]),
    accept=between(0.005, 0.9))

t3c("chem.r0051_latent_heat_of_fusion.v1", ("chemistry", 51, "Ice crystal"),
    "thermochemistry",
    "How much energy, in kilojoules, is needed to melt {m} kg of ice at 0 degrees Celsius, "
    "taking the latent heat of fusion of ice as 334 kJ/kg? Give the answer to one decimal "
    "place.",
    "Q = m * 334", "kJ", F_KJ, 1,
    sample=lambda r: {"m": grid(r, "0.50", "90.00", "0.01")},
    exact=lambda p: frac(p["m"]) * 334,
    approx=lambda p: float(p["m"]) * 334.0,
    accept=between(100, 99999))

t3c("chem.r0052_permanganate_titration.v1", ("chemistry", 52, "Permanganate"),
    "analytical chemistry",
    "In acid solution one mole of permanganate oxidises five moles of iron(II). How many "
    "millimoles of iron(II) does {n} mmol of permanganate oxidise? Give the answer as a "
    "whole number.",
    "n_Fe = 5 * n", "mmol", ("{v} mmol", "{v} millimoles"), 0,
    sample=lambda r: {"n": grid(r, "25", "900", "5")},
    exact=lambda p: 5 * frac(p["n"]),
    approx=lambda p: 5.0 * float(p["n"]),
    accept=between(100, 9999))

t3c("chem.r0054_average_atomic_mass.v1", ("chemistry", 54, "Iron"), "atomic structure",
    "An element has two isotopes: {a1}% of its atoms have a mass of {m1} u and the other "
    "{a2}% have a mass of {m2} u. What is its relative atomic mass? Give the answer to three "
    "decimal places.",
    "M = (a1 * m1 + a2 * m2) / 100", "u", ("{v} u",), 3,
    sample=_isotope_sample,
    exact=lambda p: (frac(p["a1"]) * frac(p["m1"]) + frac(p["a2"]) * frac(p["m2"])) / 100,
    approx=lambda p: (float(p["a1"]) * float(p["m1"])
                      + float(p["a2"]) * float(p["m2"])) / 100.0,
    accept=between(10, 200))

t3c("chem.r0058_molar_conductivity.v1", ("chemistry", 58, "Chloride"), "electrochemistry",
    "A chloride solution of concentration {c} mol/L has a conductivity of {kappa} mS/cm. "
    "Taking molar conductivity as the conductivity divided by the concentration, what is it, "
    "in mS*cm^2/mol? Give the answer as a whole number.",
    "Lambda = kappa / c   [mol/L -> mol/cm^3]", "mS*cm^2/mol", ("{v} mS*cm^2/mol",), 0,
    sample=lambda r: {"kappa": grid(r, "0.50", "25.00", "0.05"), "c": grid(r, "0.10", "2.00", "0.05")},
    exact=lambda p: frac(p["kappa"]) * 1000 / frac(p["c"]),
    approx=lambda p: float(p["kappa"]) * 1000.0 / float(p["c"]),
    accept=between(100, 99999))

t3c("chem.r0059_ka_from_pka.v1", ("chemistry", 59, "Hydrogen halide"), "acids and bases",
    "A hydrohalic acid has a pKa of {pKa}. What is its acid dissociation constant Ka, in "
    "units of 10^-4? Give the answer to two decimal places.",
    "Ka = 10^(-pKa)   [in 1e-4]", "", (), 2,
    sample=lambda r: {"pKa": grid(r, "3.00", "6.00", "0.01")},
    exact=lambda p: Fraction(d_exp(LN10 * (4 - frac(p["pKa"])))),
    approx=lambda p: 10.0 ** (4.0 - float(p["pKa"])),
    accept=between(0.1, 99))

t3c("chem.r0060_activity_from_decay.v1", ("chemistry", 60, "Potassium-40"),
    "nuclear chemistry",
    "A sample holds {N} x 10^18 atoms of a nuclide whose decay constant is {lam} per year. "
    "Taking the activity as the decay constant times the number of atoms, what is it, in "
    "units of 10^18 decays per year? Give the answer to two decimal places.",
    "A = lam * N", "", (), 2,
    sample=lambda r: {"N": grid(r, "1.0", "90.0", "0.5"), "lam": grid(r, "0.010", "0.900", "0.005")},
    exact=lambda p: frac(p["lam"]) * frac(p["N"]),
    approx=lambda p: float(p["lam"]) * float(p["N"]),
    accept=between(0.1, 99))

t3c("chem.r0062_mass_concentration.v1", ("chemistry", 62, "Glycerol"), "solutions",
    "A glycerol solution is {c} molar, and glycerol's molar mass is {M} g/mol. What is the "
    "mass concentration, in grams per litre? Give the answer to two decimal places.",
    "cm = c * M", "g/L", ("{v} g/L", "{v} grams per litre"), 2,
    sample=lambda r: {"c": grid(r, "0.010", "2.000", "0.005"), "M": grid(r, "50.0", "400.0", "0.1")},
    exact=lambda p: frac(p["c"]) * frac(p["M"]),
    approx=lambda p: float(p["c"]) * float(p["M"]),
    accept=between(1, 999))

t3c("chem.r0065_atom_economy.v1", ("chemistry", 65, "Addition reaction"), "green chemistry",
    "An addition reaction gives a desired product of molar mass {Mp} g/mol together with a "
    "by-product of molar mass {Mw} g/mol, and nothing else. What is the atom economy, as a "
    "percentage? Give the answer to two decimal places.",
    "AE = Mp / (Mp + Mw) * 100", "%", F_PCT, 2,
    sample=lambda r: {"Mp": grid(r, "60.0", "400.0", "0.5"), "Mw": grid(r, "18.0", "200.0", "0.5")},
    exact=lambda p: frac(p["Mp"]) / (frac(p["Mp"]) + frac(p["Mw"])) * 100,
    approx=lambda p: float(p["Mp"]) / (float(p["Mp"]) + float(p["Mw"])) * 100.0,
    accept=between(10, 99))

t3c("chem.r0072_log_partition.v1", ("chemistry", 72, "Hydrophile"), "physical chemistry",
    "At equilibrium a solute reaches {co} mg/L in octanol and {ca} mg/L in water. What is "
    "its log P, the base-10 logarithm of that ratio? Give the answer to three decimal "
    "places.",
    "logP = log10(co / ca)", "", (), 3,
    sample=lambda r: {"co": grid(r, "1.0", "900.0", "0.5"), "ca": grid(r, "0.01", "9.00", "0.01")},
    exact=lambda p: Fraction(d_ln(frac(p["co"]) / frac(p["ca"]))) / LN10,
    approx=lambda p: math.log10(float(p["co"]) / float(p["ca"])),
    accept=between(0.1, 9))

t3c("chem.r0078_weak_acid_ph.v1", ("chemistry", 78, "Lactic acid"), "acids and bases",
    "A weak acid of pKa {pKa} is dissolved to a concentration of {c} mol/L. Taking the pH "
    "as half of pKa minus the base-10 logarithm of the concentration, what is the pH? Give "
    "the answer to three decimal places.",
    "pH = (pKa - log10(c)) / 2", "", (), 3,
    sample=lambda r: {"pKa": grid(r, "3.00", "5.00", "0.01"),
                      "c": grid(r, "0.0010", "0.5000", "0.0005")},
    exact=lambda p: (frac(p["pKa"]) - Fraction(d_ln(frac(p["c"]))) / LN10) / 2,
    approx=lambda p: (float(p["pKa"]) - math.log10(float(p["c"]))) / 2.0,
    accept=between(1, 7))

t3c("chem.r0082_degree_of_polymerisation.v1",
    ("chemistry", 82, "Polyethylene terephthalate"), "polymer chemistry",
    "A sample of poly(ethylene terephthalate) has a number-average molar mass of {Mn} g/mol, "
    "and its repeating unit has a molar mass of {M0} g/mol. What is the degree of "
    "polymerisation? Give the answer to one decimal place.",
    "DP = Mn / M0", "", (), 1,
    sample=lambda r: {"Mn": grid(r, "5000", "90000", "500"), "M0": grid(r, "50.0", "300.0", "0.1")},
    exact=lambda p: frac(p["Mn"]) / frac(p["M0"]),
    approx=lambda p: float(p["Mn"]) / float(p["M0"]),
    accept=between(100, 9999))

t3c("chem.r0085_relative_error.v1", ("chemistry", 85, "Analytical chemistry"),
    "analytical chemistry",
    "An analysis reports {m} mg where the true value is {t} mg. What is the relative error, "
    "as a percentage? Give the answer to two decimal places.",
    "e = (m - t) / t * 100", "%", F_PCT, 2,
    sample=_relative_error_sample,
    exact=lambda p: (frac(p["m"]) - frac(p["t"])) / frac(p["t"]) * 100,
    approx=lambda p: (float(p["m"]) - float(p["t"])) / float(p["t"]) * 100.0,
    accept=between(0.1, 99))

t3c("chem.r0090_poh.v1", ("chemistry", 90, "Phenolphthalein"), "acids and bases",
    "At 25 degrees Celsius pH and pOH sum to 14. A solution has a pH of {pH}; what is its "
    "pOH? Give the answer to two decimal places.",
    "pOH = 14 - pH", "", (), 2,
    sample=lambda r: {"pH": grid(r, "1.00", "13.00", "0.01")},
    exact=lambda p: 14 - frac(p["pH"]),
    approx=lambda p: 14.0 - float(p["pH"]),
    accept=between(1, 13))

t3c("chem.r0091_solubility_product.v1", ("chemistry", 91, "Calcium sulfate"), "solutions",
    "Calcium sulfate dissolves to give equal concentrations of its two ions. If that "
    "solubility is {s} millimolar, what is the solubility product, in units of 10^-6? Give "
    "the answer to two decimal places.",
    "Ksp = s^2   [mM^2 -> 1e-6]", "", (), 2,
    sample=lambda r: {"s": grid(r, "1.0", "90.0", "0.5")},
    exact=lambda p: frac(p["s"]) ** 2,
    approx=lambda p: float(p["s"]) ** 2,
    accept=between(1, 9999))

t3c("chem.r0095_percent_yield.v1", ("chemistry", 95, "Product (chemistry)"), "stoichiometry",
    "A reaction that could give {th} g of product actually gives {ac} g. What is the "
    "percentage yield? Give the answer to two decimal places.",
    "Y = ac / th * 100", "%", F_PCT, 2,
    sample=_yield_sample,
    exact=lambda p: frac(p["ac"]) / frac(p["th"]) * 100,
    approx=lambda p: float(p["ac"]) / float(p["th"]) * 100.0,
    accept=between(10, 99))

t3c("chem.r0096_second_order_rate.v1", ("chemistry", 96, "Nucleophilic substitution"),
    "chemical kinetics",
    "A nucleophilic substitution follows rate = k[RX][Nu], with k = {k} L/mol/s, "
    "[RX] = {A} mol/L and [Nu] = {B} mol/L. What is the rate, in millimoles per litre per "
    "second? Give the answer to one decimal place.",
    "rate = k * A * B   [mol -> mmol]", "mmol/L/s", ("{v} mmol/L/s",), 1,
    sample=lambda r: {"k": grid(r, "1.0", "90.0", "0.5"), "A": grid(r, "0.010", "0.900", "0.005"),
                      "B": grid(r, "0.010", "0.900", "0.005")},
    exact=lambda p: frac(p["k"]) * frac(p["A"]) * frac(p["B"]) * 1000,
    approx=lambda p: float(p["k"]) * float(p["A"]) * float(p["B"]) * 1000.0,
    accept=between(100, 99999))

t3c("chem.r0098_adsorption_capacity.v1", ("chemistry", 98, "Activated carbon"),
    "surface chemistry",
    "{V} L of solution at {C0} mg/L is stirred with {m} g of activated carbon and settles "
    "at {Ce} mg/L. What is the adsorption capacity, in milligrams per gram of carbon? Give "
    "the answer to two decimal places.",
    "q = (C0 - Ce) * V / m", "mg/g", ("{v} mg/g",), 2,
    sample=_adsorption_sample,
    exact=lambda p: (frac(p["C0"]) - frac(p["Ce"])) * frac(p["V"]) / frac(p["m"]),
    approx=lambda p: (float(p["C0"]) - float(p["Ce"])) * float(p["V"]) / float(p["m"]),
    accept=between(1, 999))

t3c("chem.r0102_reaction_enthalpy.v1", ("chemistry", 102, "Ammonium bicarbonate"),
    "thermochemistry",
    "Breaking the reactants' bonds takes {Hr} kJ/mol, while forming the products' bonds "
    "releases {Hp1} kJ/mol and {Hp2} kJ/mol. What is the reaction enthalpy, in kilojoules "
    "per mole? Give the answer as a whole number.",
    "dH = Hr - Hp1 - Hp2", "kJ/mol", ("{v} kJ/mol",), 0,
    sample=_enthalpy_sample,
    exact=lambda p: frac(p["Hr"]) - frac(p["Hp1"]) - frac(p["Hp2"]),
    approx=lambda p: float(p["Hr"]) - float(p["Hp1"]) - float(p["Hp2"]),
    accept=between(100, 9999))

t3c("chem.r0104_tanimoto.v1", ("chemistry", 104, "Cheminformatics"), "cheminformatics",
    "Two molecular fingerprints have {a} and {b} bits set, {c} of them in common. What is "
    "their Tanimoto coefficient? Give the answer to three decimal places.",
    "T = c / (a + b - c)", "", (), 3,
    sample=_tanimoto_sample,
    exact=lambda p: frac(p["c"]) / (frac(p["a"]) + frac(p["b"]) - frac(p["c"])),
    approx=lambda p: float(p["c"]) / (float(p["a"]) + float(p["b"]) - float(p["c"])),
    accept=between(0.05, 0.99))

t3c("chem.r0105_flash_fraction.v1", ("chemistry", 105, "Flash evaporation"),
    "chemical engineering",
    "Saturated water {dT} degrees Celsius above the boiling point of the flash vessel is "
    "flashed. Taking its specific heat as 4.18 kJ/kg/K and the latent heat of vaporisation "
    "as 2257 kJ/kg, what percentage of the water flashes to steam? Give the answer to two "
    "decimal places.",
    "f = 4.18 * dT / 2257 * 100", "%", F_PCT, 2,
    sample=lambda r: {"dT": grid(r, "5.0", "90.0", "0.5")},
    exact=lambda p: Fraction(418, 100) * frac(p["dT"]) / 2257 * 100,
    approx=lambda p: 4.18 * float(p["dT"]) / 2257.0 * 100.0,
    accept=between(1, 99))

t3c("chem.r0112_molar_volume_stp.v1", ("chemistry", 112, "Sodium hydride"), "gases",
    "Sodium hydride and water give {n} mol of hydrogen gas. At STP, where one mole of an "
    "ideal gas fills 22.414 L, what volume does that gas occupy, in litres? Give the answer "
    "to two decimal places.",
    "V = n * 22.414 L", "L", ("{v} L", "{v} litres", "{v} liters"), 2,
    sample=lambda r: {"n": grid(r, "5.0", "900.0", "0.5")},
    exact=lambda p: frac(p["n"]) * Fraction(22414, 1000),
    approx=lambda p: float(p["n"]) * 22.414,
    accept=between(100, 99999))

t3c("chem.r0113_charge_passed.v1", ("chemistry", 113, "Electrochemistry"), "electrochemistry",
    "A current of {I} A passes through an electrolytic cell for {t} seconds. What charge, in "
    "coulombs, passes through it? Give the answer to one decimal place.",
    "Q = I * t", "C", ("{v} C", "{v} coulombs"), 1,
    sample=lambda r: {"I": grid(r, "0.10", "9.00", "0.05"), "t": grid(r, "60", "3600", "10")},
    exact=lambda p: frac(p["I"]) * frac(p["t"]),
    approx=lambda p: float(p["I"]) * float(p["t"]),
    accept=between(100, 99999))

t3c("chem.r0118_molality.v1", ("chemistry", 118, "Sodium hydroxide"), "solutions",
    "{n} mol of sodium hydroxide is dissolved in {w} kg of water. What is the molality of "
    "the solution, in millimoles per kilogram? Give the answer as a whole number.",
    "b = n / w   [mol -> mmol]", "mmol/kg", ("{v} mmol/kg",), 0,
    sample=lambda r: {"n": grid(r, "0.10", "9.00", "0.05"), "w": grid(r, "0.10", "5.00", "0.05")},
    exact=lambda p: frac(p["n"]) / frac(p["w"]) * 1000,
    approx=lambda p: float(p["n"]) / float(p["w"]) * 1000.0,
    accept=between(100, 99999))

t3c("chem.r0120_absorbance_from_transmittance.v1",
    ("chemistry", 120, "Absorption spectroscopy"), "spectroscopy",
    "A sample transmits {T}% of the incident light. What is its absorbance, the negative "
    "base-10 logarithm of the transmitted fraction? Give the answer to three decimal places.",
    "A = -log10(T / 100)", "", (), 3,
    sample=lambda r: {"T": grid(r, "1.0", "90.0", "0.5")},
    exact=lambda p: 2 - Fraction(d_ln(frac(p["T"]))) / LN10,
    approx=lambda p: 2.0 - math.log10(float(p["T"])),
    accept=between(0.05, 2))

t3c("chem.r0122_vibrational_modes.v1", ("chemistry", 122, "Bent molecular geometry"),
    "molecular structure",
    "A non-linear molecule has {N} atoms. How many vibrational modes does it have, that is "
    "3N - 6? Give the answer as a whole number.",
    "modes = 3 * N - 6", "", (), 0,
    sample=lambda r: {"N": grid(r, "40", "200", "1")},
    exact=lambda p: 3 * frac(p["N"]) - 6,
    approx=lambda p: 3.0 * float(p["N"]) - 6.0,
    accept=between(100, 999))

t3c("chem.r0123_celsius_to_kelvin.v1", ("chemistry", 123, "Helium"), "units and measurement",
    "Helium is handled at {C} degrees Celsius. What is that temperature in kelvin, taking "
    "0 degrees Celsius as 273.15 K? Give the answer to two decimal places.",
    "K = C + 273.15", "K", ("{v} K", "{v} kelvin"), 2,
    sample=lambda r: {"C": grid(r, "1.0", "900.0", "0.5")},
    exact=lambda p: frac(p["C"]) + Fraction(27315, 100),
    approx=lambda p: float(p["C"]) + 273.15,
    accept=between(100, 9999))

t3c("chem.r0125_binding_constant.v1", ("chemistry", 125, "Host–guest chemistry"),
    "supramolecular chemistry",
    "At equilibrium a host-guest complex is at {HG} mol/L while free host is at {H} mol/L "
    "and free guest at {G} mol/L. What is the binding constant, in reciprocal molar? Give "
    "the answer as a whole number.",
    "K = HG / (H * G)", "/M", ("{v} /M", "{v} per molar"), 0,
    sample=lambda r: {"HG": grid(r, "0.010", "0.900", "0.005"),
                      "H": grid(r, "0.001", "0.100", "0.001"),
                      "G": grid(r, "0.001", "0.100", "0.001")},
    exact=lambda p: frac(p["HG"]) / (frac(p["H"]) * frac(p["G"])),
    approx=lambda p: float(p["HG"]) / (float(p["H"]) * float(p["G"])),
    accept=between(100, 99999))

t3c("chem.r0129_raoult_vapour_pressure.v1", ("chemistry", 129, "Tetrahydrofuran"),
    "physical chemistry",
    "Tetrahydrofuran has a pure vapour pressure of {p0} mmHg, and its mole fraction in a "
    "solution is {x}. By Raoult's law, what is its partial vapour pressure above that "
    "solution, in mmHg? Give the answer to one decimal place.",
    "p = x * p0", "mmHg", ("{v} mmHg",), 1,
    sample=lambda r: {"p0": grid(r, "150.0", "900.0", "0.5"), "x": grid(r, "0.100", "0.950", "0.005")},
    exact=lambda p: frac(p["x"]) * frac(p["p0"]),
    approx=lambda p: float(p["x"]) * float(p["p0"]),
    accept=between(100, 999))

t3c("chem.r0131_henderson_hasselbalch.v1", ("chemistry", 131, "Amine"), "acids and bases",
    "An amine buffer has a pKa of {pKa}, with the free amine at {base} mol/L and its salt "
    "at {acid} mol/L. By the Henderson-Hasselbalch equation, what is the pH? Give the answer "
    "to three decimal places.",
    "pH = pKa + log10(base / acid)", "", (), 3,
    sample=lambda r: {"pKa": grid(r, "8.00", "11.00", "0.01"),
                      "base": grid(r, "0.010", "0.500", "0.005"),
                      "acid": grid(r, "0.010", "0.500", "0.005")},
    exact=lambda p: frac(p["pKa"]) + Fraction(d_ln(frac(p["base"]) / frac(p["acid"]))) / LN10,
    approx=lambda p: float(p["pKa"]) + math.log10(float(p["base"]) / float(p["acid"])),
    accept=between(1, 14))

t3c("chem.r0133_specific_rotation.v1", ("chemistry", 133, "Tartaric acid"),
    "physical chemistry",
    "A tartaric acid solution of {c} g/mL in a {l} dm tube rotates the plane of polarisation "
    "by {alpha} degrees. What is the specific rotation, in degrees per dm per g/mL? Give the "
    "answer to one decimal place.",
    "[alpha] = alpha / (l * c)", "", (), 1,
    sample=lambda r: {"alpha": grid(r, "0.50", "30.00", "0.05"), "l": grid(r, "0.5", "2.0", "0.5"),
                      "c": grid(r, "0.010", "0.500", "0.005")},
    exact=lambda p: frac(p["alpha"]) / (frac(p["l"]) * frac(p["c"])),
    approx=lambda p: float(p["alpha"]) / (float(p["l"]) * float(p["c"])),
    accept=between(100, 9999))

t3c("chem.r0137_wavenumber.v1", ("chemistry", 137, "Infrared spectroscopy"), "spectroscopy",
    "An infrared band lies at a wavelength of {lam} nm. What is its wavenumber, in "
    "reciprocal centimetres, taking 1 cm as 10^7 nm? Give the answer to one decimal place.",
    "nu = 1e7 / lam", "cm^-1", ("{v} cm^-1", "{v} reciprocal centimetres"), 1,
    sample=lambda r: {"lam": grid(r, "2500", "25000", "10")},
    exact=lambda p: Fraction(10000000) / frac(p["lam"]),
    approx=lambda p: 10000000.0 / float(p["lam"]),
    accept=between(100, 9999))

t3c("chem.r0139_mass_number.v1", ("chemistry", 139, "Deuterium"), "atomic structure",
    "A nuclide has {Z} protons and {N} neutrons in its nucleus. What is its mass number? "
    "Give the answer as a whole number.",
    "A = Z + N", "", (), 0,
    sample=lambda r: {"Z": grid(r, "20", "92", "1"), "N": grid(r, "20", "146", "1")},
    exact=lambda p: frac(p["Z"]) + frac(p["N"]),
    approx=lambda p: float(p["Z"]) + float(p["N"]),
    accept=between(100, 250))

t3c("chem.r0140_evaporation_load.v1", ("chemistry", 140, "Spray drying"),
    "chemical engineering",
    "A spray dryer is fed {F} kg/h of slurry holding {s}% solids by mass, and its product "
    "leaves bone dry. How much water must be evaporated, in kilograms per hour? Give the "
    "answer to one decimal place.",
    "W = F * (1 - s / 100)", "kg/h", ("{v} kg/h",), 1,
    sample=lambda r: {"F": grid(r, "100", "9000", "50"), "s": grid(r, "5.0", "45.0", "0.5")},
    exact=lambda p: frac(p["F"]) * (1 - frac(p["s"]) / 100),
    approx=lambda p: float(p["F"]) * (1.0 - float(p["s"]) / 100.0),
    accept=between(100, 99999))

t3c("chem.r0134_freezing_point_depression.v1", ("chemistry", 134, "Isopropyl alcohol"),
    "physical chemistry",
    "A solution holds {b} mol of isopropyl alcohol per kilogram of water, and water's "
    "freezing-point depression constant is 1.86 K*kg/mol. By how much does the freezing "
    "point fall, in millikelvin? Give the answer to one decimal place.",
    "dTf = 1.86 * b   [K -> mK]", "mK", ("{v} mK", "{v} millikelvin"), 1,
    sample=lambda r: {"b": grid(r, "0.10", "9.00", "0.01")},
    exact=lambda p: Fraction(186, 100) * frac(p["b"]) * 1000,
    approx=lambda p: 1.86 * float(p["b"]) * 1000.0,
    accept=between(100, 99999))

# ===========================================================================
# T7 cs - pool order (frame walk: t7_frame.jsonl), ranks 45 onward
# Rules C1-C3 of claude/phase-t-techqa-plan.md (T3c), D9, D14.
# ===========================================================================

LN2 = Fraction(d_ln(2))
LN10_CS = Fraction(d_ln(10))


def _slack_sample(r: random.Random) -> Params:
    bs = pick(r, ("512", "1024", "2048", "4096"))
    n = grid(r, "2", "200", "1")
    size = str(int(n) * int(bs) - int(grid(r, "101", str(int(bs) - 1), "1")))
    return {"bs": bs, "n": n, "size": size}


t3c("cs.r0047_brute_force_time.v1", ("cs", 47, "Block cipher"), "cryptography",
    "A block cipher has a {k}-bit key. A machine tries {R} x 10^12 keys per second. How "
    "many seconds does it take to try half the key space, that is 2 to the power {k} "
    "divided by 2 keys? Give the answer to one decimal place.",
    "t = 2^(k - 1) / (R * 1e12)", "s", ("{v} s", "{v} seconds"), 1,
    sample=lambda r: {"k": grid(r, "50", "56", "1"), "R": grid(r, "1.0", "9.0", "0.5")},
    exact=lambda p: Fraction(2 ** (int(p["k"]) - 1)) / (frac(p["R"]) * 10 ** 12),
    approx=lambda p: 2.0 ** (int(p["k"]) - 1) / (float(p["R"]) * 1e12),
    accept=between(1, 99999))

t3c("cs.r0048_concurrent_users.v1", ("cs", 48, "User (computing)"), "systems",
    "Users sign in at {lam} per minute and stay signed in for {W} minutes on average. By "
    "Little's law, how many users are signed in at any moment? Give the answer to one "
    "decimal place.",
    "L = lam * W", "", (), 1,
    sample=lambda r: {"lam": grid(r, "5", "900", "1"), "W": grid(r, "0.5", "90.0", "0.5")},
    exact=lambda p: frac(p["lam"]) * frac(p["W"]),
    approx=lambda p: float(p["lam"]) * float(p["W"]),
    accept=between(100, 99999))

t3c("cs.r0050_task_utilisation.v1", ("cs", 50, "Real-time computing"), "real-time systems",
    "A real-time system runs two periodic tasks: {C1} ms of work every {T1} ms and {C2} ms "
    "every {T2} ms. What is the total processor utilisation, as a percentage? Give the "
    "answer to two decimal places.",
    "U = (C1 / T1 + C2 / T2) * 100", "%", F_PCT, 2,
    sample=lambda r: {"C1": grid(r, "1", "30", "1"), "T1": grid(r, "100", "900", "5"),
                      "C2": grid(r, "1", "30", "1"), "T2": grid(r, "100", "900", "5")},
    exact=lambda p: (frac(p["C1"]) / frac(p["T1"]) + frac(p["C2"]) / frac(p["T2"])) * 100,
    approx=lambda p: (float(p["C1"]) / float(p["T1"])
                      + float(p["C2"]) / float(p["T2"])) * 100.0,
    accept=between(1, 99))

t3c("cs.r0053_clock_period.v1", ("cs", 53, "Clock rate"), "computer architecture",
    "A processor has a clock rate of {f} MHz, that is {f} million cycles a second. What is "
    "its clock period, in picoseconds, taking one second as 10^12 picoseconds? Give the "
    "answer to one decimal place.",
    "T = 1e6 / f", "ps", ("{v} ps", "{v} picoseconds"), 1,
    sample=lambda r: {"f": grid(r, "25", "900", "5")},
    exact=lambda p: Fraction(10 ** 6) / frac(p["f"]),
    approx=lambda p: 1e6 / float(p["f"]),
    accept=between(100, 99999))

t3c("cs.r0056_tape_capacity.v1", ("cs", 56, "Magnetic-tape data storage"), "storage",
    "A tape cartridge holds {L} m of tape written at {d} MB per metre. What is its "
    "capacity, in megabytes? Give the answer to one decimal place.",
    "C = L * d", "MB", ("{v} MB", "{v} megabytes"), 1,
    sample=lambda r: {"L": grid(r, "100", "900", "5"), "d": grid(r, "0.50", "90.00", "0.05")},
    exact=lambda p: frac(p["L"]) * frac(p["d"]),
    approx=lambda p: float(p["L"]) * float(p["d"]),
    accept=between(100, 99999))

t3c("cs.r0057_bandwidth_delay_product.v1",
    ("cs", 57, "Transmission Control Protocol"), "networking",
    "A TCP connection runs at {R} Mbit/s with a round-trip time of {RTT} ms. What is its "
    "bandwidth-delay product, in kilobytes, taking one byte as 8 bits and one Mbit as 1000 "
    "kbit? Give the answer to one decimal place.",
    "BDP = R * RTT / 8", "kB", ("{v} kB", "{v} kilobytes"), 1,
    sample=lambda r: {"R": grid(r, "1", "900", "1"), "RTT": grid(r, "1.0", "300.0", "0.5")},
    exact=lambda p: frac(p["R"]) * frac(p["RTT"]) / 8,
    approx=lambda p: float(p["R"]) * float(p["RTT"]) / 8.0,
    accept=between(100, 99999))

t3c("cs.r0058_parallel_speedup.v1", ("cs", 58, "Parallel computing"), "parallel computing",
    "A program takes {T1} s on a single core and {Tn} s on all of them. What is the "
    "parallel speedup? Give the answer to three decimal places.",
    "S = T1 / Tn", "", (), 3,
    sample=lambda r: {"T1": grid(r, "100", "9000", "5"), "Tn": grid(r, "5", "900", "1")},
    exact=lambda p: frac(p["T1"]) / frac(p["Tn"]),
    approx=lambda p: float(p["T1"]) / float(p["Tn"]),
    accept=between(1.5, 999))

t3c("cs.r0061_convolution_output.v1", ("cs", 61, "Computer vision"), "computer vision",
    "A {W} by {W} pixel image is filtered with a {K} by {K} kernel, with no padding and a "
    "stride of one. How many pixels wide is the output? Give the answer as a whole number.",
    "out = W - K + 1", "px", ("{v} px", "{v} pixels"), 0,
    sample=lambda r: {"W": grid(r, "120", "900", "1"), "K": pick(r, ("3", "5", "7", "9", "11", "15"))},
    exact=lambda p: frac(p["W"]) - frac(p["K"]) + 1,
    approx=lambda p: float(p["W"]) - float(p["K"]) + 1.0,
    accept=between(100, 999))

t3c("cs.r0062_catalogue_size.v1", ("cs", 62, "Napster"), "storage",
    "A music catalogue holds {n} tracks averaging {m} MB each. How many megabytes is the "
    "whole catalogue? Give the answer to one decimal place.",
    "size = n * m", "MB", ("{v} MB", "{v} megabytes"), 1,
    sample=lambda r: {"n": grid(r, "100", "9000", "1"), "m": grid(r, "1.00", "9.00", "0.01")},
    exact=lambda p: frac(p["n"]) * frac(p["m"]),
    approx=lambda p: float(p["n"]) * float(p["m"]),
    accept=between(100, 99999))

t3c("cs.r0063_bitmap_size.v1", ("cs", 63, "Image file format"), "graphics",
    "An uncompressed bitmap is {w} by {h} pixels at {bpp} bits per pixel. How many bytes of "
    "pixel data does it hold, taking one byte as 8 bits? Give the answer as a whole number.",
    "size = w * h * bpp / 8", "B", ("{v} B", "{v} bytes"), 0,
    sample=lambda r: {"w": grid(r, "32", "160", "1"), "h": grid(r, "32", "160", "1"),
                      "bpp": pick(r, ("8", "16", "24"))},
    exact=lambda p: frac(p["w"]) * frac(p["h"]) * frac(p["bpp"]) / 8,
    approx=lambda p: float(p["w"]) * float(p["h"]) * float(p["bpp"]) / 8.0,
    accept=between(100, 99999))

t3c("cs.r0066_round_robin_response.v1", ("cs", 66, "Time-sharing"), "operating systems",
    "A time-shared system serves {n} users in round-robin order with a {q} ms quantum and "
    "{s} ms of switching cost per turn. How long, in milliseconds, before a user's turn "
    "comes round again? Give the answer to one decimal place.",
    "R = n * (q + s)", "ms", ("{v} ms", "{v} milliseconds"), 1,
    sample=lambda r: {"n": grid(r, "2", "60", "1"), "q": grid(r, "1", "50", "1"),
                      "s": grid(r, "0.1", "5.0", "0.1")},
    exact=lambda p: frac(p["n"]) * (frac(p["q"]) + frac(p["s"])),
    approx=lambda p: float(p["n"]) * (float(p["q"]) + float(p["s"])),
    accept=between(100, 99999))

t3c("cs.r0068_inverting_gain.v1", ("cs", 68, "Analog computer"), "analog computing",
    "An analog computer's inverting amplifier has a feedback resistor of {Rf} kilohms and "
    "an input resistor of {Rin} kilohms. What is the magnitude of its voltage gain? Give "
    "the answer to three decimal places.",
    "|A| = Rf / Rin", "", (), 3,
    sample=lambda r: {"Rf": grid(r, "10.0", "900.0", "0.1"), "Rin": grid(r, "1.00", "9.00", "0.01")},
    exact=lambda p: frac(p["Rf"]) / frac(p["Rin"]),
    approx=lambda p: float(p["Rf"]) / float(p["Rin"]),
    accept=between(1.5, 9999))

t3c("cs.r0070_binary_search_remaining.v1", ("cs", 70, "Binary search"), "algorithms",
    "A binary search begins with {n} sorted records and has made {k} comparisons, halving "
    "the remaining range each time. How many records are still in the range? Give the "
    "answer to one decimal place.",
    "left = n / 2^k", "", (), 1,
    sample=lambda r: {"n": grid(r, "1000", "90000", "1"), "k": grid(r, "1", "6", "1")},
    exact=lambda p: frac(p["n"]) / Fraction(2 ** int(p["k"])),
    approx=lambda p: float(p["n"]) / float(2 ** int(p["k"])),
    accept=between(100, 99999))

t3c("cs.r0072_base64_size.v1", ("cs", 72, "Email"), "networking",
    "An email attachment of {m} kilobytes is base64 encoded, which expands it to four "
    "thirds of its size. How many kilobytes does the encoded form take? Give the answer to "
    "one decimal place.",
    "e = m * 4 / 3", "kB", ("{v} kB", "{v} kilobytes"), 1,
    sample=lambda r: {"m": grid(r, "100", "9000", "1")},
    exact=lambda p: frac(p["m"]) * 4 / 3,
    approx=lambda p: float(p["m"]) * 4.0 / 3.0,
    accept=between(100, 99999))

t3c("cs.r0074_print_size.v1", ("cs", 74, "Color management"), "graphics",
    "An image {px} pixels wide is printed at {dpi} dots per inch. How wide is the print, in "
    "millimetres, taking one inch as 25.4 mm? Give the answer to two decimal places.",
    "w = px / dpi * 25.4", "mm", ("{v} mm", "{v} millimetres"), 2,
    sample=lambda r: {"px": grid(r, "300", "9000", "1"),
                      "dpi": pick(r, ("72", "150", "200", "300", "600"))},
    exact=lambda p: frac(p["px"]) / frac(p["dpi"]) * Fraction(254, 10),
    approx=lambda p: float(p["px"]) / float(p["dpi"]) * 25.4,
    accept=between(10, 9999))

t3c("cs.r0076_training_flops.v1", ("cs", 76, "Artificial intelligence"), "machine learning",
    "A rule of thumb puts a transformer's training compute at six times its parameter count "
    "times its training token count. For {N} billion parameters and {D} billion tokens, what "
    "is that, in units of 10^18 floating-point operations? Give the answer to one decimal "
    "place.",
    "C = 6 * N * D", "", (), 1,
    sample=lambda r: {"N": grid(r, "1.0", "30.0", "0.1"), "D": grid(r, "10", "500", "1")},
    exact=lambda p: 6 * frac(p["N"]) * frac(p["D"]),
    approx=lambda p: 6.0 * float(p["N"]) * float(p["D"]),
    accept=between(100, 99999))

t3c("cs.r0077_erlang_traffic.v1", ("cs", 77, "Cellular network"), "networking",
    "A cell carries {n} calls an hour, each lasting {d} seconds on average. What is the "
    "offered traffic, in erlangs, taking an hour as 3600 seconds? Give the answer to two "
    "decimal places.",
    "A = n * d / 3600", "E", ("{v} E", "{v} erlangs"), 2,
    sample=lambda r: {"n": grid(r, "100", "9000", "1"), "d": grid(r, "30", "600", "1")},
    exact=lambda p: frac(p["n"]) * frac(p["d"]) / 3600,
    approx=lambda p: float(p["n"]) * float(p["d"]) / 3600.0,
    accept=between(1, 9999))

t3c("cs.r0078_oversubscription.v1", ("cs", 78, "Internet service provider"), "networking",
    "An ISP sells {n} subscribers {rate} Mbit/s each and carries them over a {bh} Mbit/s "
    "backhaul. What is the oversubscription ratio? Give the answer to two decimal places.",
    "o = n * rate / bh", "", (), 2,
    sample=lambda r: {"n": grid(r, "100", "9000", "1"), "rate": grid(r, "10", "200", "5"),
                      "bh": grid(r, "1000", "40000", "100")},
    exact=lambda p: frac(p["n"]) * frac(p["rate"]) / frac(p["bh"]),
    approx=lambda p: float(p["n"]) * float(p["rate"]) / float(p["bh"]),
    accept=between(1.5, 999))

t3c("cs.r0080_context_switch_overhead.v1", ("cs", 80, "Computer multitasking"),
    "operating systems",
    "A kernel makes {n} context switches a second, each costing {t} microseconds. What "
    "percentage of each second goes to switching, taking a second as 10^6 microseconds? "
    "Give the answer to three decimal places.",
    "ov = n * t / 1e6 * 100", "%", F_PCT, 3,
    sample=lambda r: {"n": grid(r, "100", "9000", "1"), "t": grid(r, "1.0", "90.0", "0.1")},
    exact=lambda p: frac(p["n"]) * frac(p["t"]) / 10000,
    approx=lambda p: float(p["n"]) * float(p["t"]) / 10000.0,
    accept=between(0.1, 99))

t3c("cs.r0083_words_per_minute.v1", ("cs", 83, "Input method"), "human-computer interaction",
    "A typist enters {c} characters in {m} minutes. Taking a word as five characters, what "
    "is the typing speed, in words per minute? Give the answer to two decimal places.",
    "wpm = c / 5 / m", "wpm", ("{v} wpm", "{v} words per minute"), 2,
    sample=lambda r: {"c": grid(r, "500", "9000", "1"), "m": grid(r, "1.0", "20.0", "0.5")},
    exact=lambda p: frac(p["c"]) / 5 / frac(p["m"]),
    approx=lambda p: float(p["c"]) / 5.0 / float(p["m"]),
    accept=between(10, 999))

t3c("cs.r0085_otp_entropy.v1", ("cs", 85, "Multi-factor authentication"), "security",
    "A one-time code is {d} decimal digits long. How many bits of entropy does it carry, "
    "that is {d} times the base-2 logarithm of 10? Give the answer to three decimal places.",
    "bits = d * log2(10)", "bit", ("{v} bit", "{v} bits"), 3,
    sample=lambda r: {"d": grid(r, "4", "30", "1")},
    exact=lambda p: frac(p["d"]) * LN10_CS / LN2,
    approx=lambda p: float(p["d"]) * 3.321928094887362,
    accept=between(10, 99))

t3c("cs.r0086_linear_search_average.v1", ("cs", 86, "Search algorithm"), "algorithms",
    "A linear search scans an unsorted list of {n} records, and the target is equally likely "
    "to sit at any position. On average, how many records does it examine? Give the answer "
    "to one decimal place.",
    "avg = (n + 1) / 2", "", (), 1,
    sample=lambda r: {"n": grid(r, "200", "99998", "2")},
    exact=lambda p: (frac(p["n"]) + 1) / 2,
    approx=lambda p: (float(p["n"]) + 1.0) / 2.0,
    accept=between(100, 99999))

t3c("cs.r0087_battery_life.v1", ("cs", 87, "Smartphone"), "mobile computing",
    "A smartphone has a {cap} mAh battery and draws {draw} mA on average. For how many "
    "hours does the battery last? Give the answer to three decimal places.",
    "h = cap / draw", "h", ("{v} h", "{v} hours"), 3,
    sample=lambda r: {"cap": grid(r, "1000", "9000", "10"), "draw": grid(r, "10", "900", "1")},
    exact=lambda p: frac(p["cap"]) / frac(p["draw"]),
    approx=lambda p: float(p["cap"]) / float(p["draw"]),
    accept=between(1, 999))

t3c("cs.r0094_array_element_address.v1", ("cs", 94, "Abstract data type"), "data structures",
    "An array begins at address {base} and each element takes {size} bytes. At what address "
    "does element number {i} begin, counting the first element as number 0? Give the answer "
    "as a whole number.",
    "addr = base + i * size", "", (), 0,
    sample=lambda r: {"base": grid(r, "1000", "60000", "4"), "i": grid(r, "1", "900", "1"),
                      "size": pick(r, ("2", "4", "8", "16"))},
    exact=lambda p: frac(p["base"]) + frac(p["i"]) * frac(p["size"]),
    approx=lambda p: float(p["base"]) + float(p["i"]) * float(p["size"]),
    accept=between(100, 99999))

t3c("cs.r0095_n_log_n.v1", ("cs", 95, "Big O notation"), "algorithms",
    "An algorithm takes n times the base-2 logarithm of n basic steps. For n = {n}, how many "
    "steps is that? Give the answer to one decimal place.",
    "T = n * log2(n)", "", (), 1,
    sample=lambda r: {"n": grid(r, "100", "9000", "1")},
    exact=lambda p: frac(p["n"]) * Fraction(d_ln(frac(p["n"]))) / LN2,
    approx=lambda p: float(p["n"]) * math.log2(float(p["n"])),
    accept=between(100, 99999))

t3c("cs.r0098_gpu_flops.v1", ("cs", 98, "Graphics processing unit"), "computer architecture",
    "A GPU has {cores} shader cores running at {f} GHz, and each core finishes two "
    "floating-point operations a cycle. What is its peak throughput, in GFLOPS? Give the "
    "answer to one decimal place.",
    "F = cores * f * 2", "GFLOPS", ("{v} GFLOPS",), 1,
    sample=lambda r: {"cores": grid(r, "256", "9000", "64"), "f": grid(r, "0.50", "2.50", "0.05")},
    exact=lambda p: frac(p["cores"]) * frac(p["f"]) * 2,
    approx=lambda p: float(p["cores"]) * float(p["f"]) * 2.0,
    accept=between(100, 99999))

t3c("cs.r0102_dram_refresh.v1", ("cs", 102, "Dynamic random-access memory"), "memory",
    "A DRAM bank has {rows} rows, and every row must be refreshed once in each 64 ms "
    "window. On average, how many microseconds pass between row refreshes, taking 1 ms as "
    "1000 microseconds? Give the answer to three decimal places.",
    "interval = 64000 / rows", "us", ("{v} us", "{v} microseconds"), 3,
    sample=lambda r: {"rows": grid(r, "1024", "8192", "8")},
    exact=lambda p: Fraction(64000) / frac(p["rows"]),
    approx=lambda p: 64000.0 / float(p["rows"]),
    accept=between(1, 999))

t3c("cs.r0103_cpu_time.v1", ("cs", 103, "Central processing unit"), "computer architecture",
    "A program runs {IC} million instructions at {CPI} cycles per instruction on a {f} MHz "
    "processor, where a MHz is a million cycles a second. How long does it take, in "
    "milliseconds? Give the answer to four decimal places.",
    "t = IC * CPI / f", "ms", ("{v} ms", "{v} milliseconds"), 4,
    sample=lambda r: {"IC": grid(r, "50", "9000", "1"), "CPI": grid(r, "0.80", "5.00", "0.01"),
                      "f": grid(r, "200", "4000", "100")},
    exact=lambda p: frac(p["IC"]) * frac(p["CPI"]) / frac(p["f"]),
    approx=lambda p: float(p["IC"]) * float(p["CPI"]) / float(p["f"]),
    accept=between(0.1, 9999))

t3c("cs.r0106_slack_space.v1", ("cs", 106, "Computer file"), "file systems",
    "A file of {size} bytes takes up {n} clusters of {bs} bytes each. How many bytes of the "
    "last cluster are left unused? Give the answer as a whole number.",
    "slack = n * bs - size", "B", ("{v} B", "{v} bytes"), 0,
    sample=_slack_sample,
    exact=lambda p: frac(p["n"]) * frac(p["bs"]) - frac(p["size"]),
    approx=lambda p: float(p["n"]) * float(p["bs"]) - float(p["size"]),
    accept=between(100, 4095))

t3c("cs.r0109_rotational_latency.v1", ("cs", 109, "Data storage"), "storage",
    "A hard disk spins at {rpm} revolutions per minute. What is its average rotational "
    "latency, that is half a revolution, in milliseconds, taking a minute as 60000 ms? Give "
    "the answer to four decimal places.",
    "lat = 60000 / rpm / 2", "ms", ("{v} ms", "{v} milliseconds"), 4,
    sample=lambda r: {"rpm": grid(r, "1800", "15000", "20")},
    exact=lambda p: Fraction(60000) / frac(p["rpm"]) / 2,
    approx=lambda p: 60000.0 / float(p["rpm"]) / 2.0,
    accept=between(1, 99))

t3c("cs.r0110_clock_drift.v1", ("cs", 110, "System time"), "systems",
    "A system clock drifts by {ppm} parts per million, that is {ppm} microseconds every "
    "second. Over {s} seconds, how many milliseconds does it drift, taking 1 ms as 1000 "
    "microseconds? Give the answer to one decimal place.",
    "drift = ppm * s / 1000", "ms", ("{v} ms", "{v} milliseconds"), 1,
    sample=lambda r: {"ppm": grid(r, "1", "200", "1"), "s": grid(r, "3600", "864000", "60")},
    exact=lambda p: frac(p["ppm"]) * frac(p["s"]) / 1000,
    approx=lambda p: float(p["ppm"]) * float(p["s"]) / 1000.0,
    accept=between(100, 99999))

t3c("cs.r0113_defect_density.v1", ("cs", 113, "Software"), "software engineering",
    "A release of {kloc} thousand lines of code reported {d} defects in its first month. "
    "What is the defect density, in defects per thousand lines? Give the answer to three "
    "decimal places.",
    "dd = d / kloc", "", (), 3,
    sample=lambda r: {"d": grid(r, "10", "900", "1"), "kloc": grid(r, "1.0", "90.0", "0.1")},
    exact=lambda p: frac(p["d"]) / frac(p["kloc"]),
    approx=lambda p: float(p["d"]) / float(p["kloc"]),
    accept=between(0.1, 999))

t3c("cs.r0116_unit_roundoff.v1", ("cs", 116, "Floating-point arithmetic"),
    "numerical computing",
    "A floating-point format keeps {p} bits of mantissa, so its unit roundoff is 2 to the "
    "power minus {p}. What is that, in parts per million? Give the answer to four decimal "
    "places.",
    "u = 2^-p * 1e6", "ppm", ("{v} ppm",), 4,
    sample=lambda r: {"p": grid(r, "10", "26", "1")},
    exact=lambda p: Fraction(10 ** 6, 2 ** int(p["p"])),
    approx=lambda p: 1e6 / float(2 ** int(p["p"])),
    accept=between(0.001, 99999))

t3c("cs.r0130_raid5_capacity.v1", ("cs", 130, "Backup"), "storage",
    "A RAID 5 array of {n} disks of {c} TB each gives up one disk's worth of space to "
    "parity. What is its usable capacity, in terabytes? Give the answer to one decimal "
    "place.",
    "usable = (n - 1) * c", "TB", ("{v} TB", "{v} terabytes"), 1,
    sample=lambda r: {"n": grid(r, "3", "24", "1"), "c": grid(r, "0.5", "20.0", "0.5")},
    exact=lambda p: (frac(p["n"]) - 1) * frac(p["c"]),
    approx=lambda p: (float(p["n"]) - 1.0) * float(p["c"]),
    accept=between(1.5, 999))

t3c("cs.r0139_cd_sectors.v1", ("cs", 139, "Compact disc"), "storage",
    "An audio CD holds {m} minutes of sound at 75 sectors a second. How many sectors is "
    "that, taking a minute as 60 seconds? Give the answer as a whole number.",
    "sectors = m * 60 * 75", "", (), 0,
    sample=lambda r: {"m": grid(r, "1.0", "22.0", "0.1")},
    exact=lambda p: frac(p["m"]) * 60 * 75,
    approx=lambda p: float(p["m"]) * 60.0 * 75.0,
    accept=between(100, 99999))

t3c("cs.r0137_text_mode_cells.v1", ("cs", 137, "Home computer"), "graphics",
    "A home computer's display is {W} by {H} pixels and its character cells are {cw} by "
    "{ch} pixels. How many character cells does one screen hold? Give the answer to one "
    "decimal place.",
    "cells = (W / cw) * (H / ch)", "", (), 1,
    sample=lambda r: {"W": grid(r, "320", "1920", "1"), "H": grid(r, "200", "1200", "1"),
                      "cw": pick(r, ("6", "8", "9")), "ch": pick(r, ("8", "14", "16"))},
    exact=lambda p: (frac(p["W"]) / frac(p["cw"])) * (frac(p["H"]) / frac(p["ch"])),
    approx=lambda p: (float(p["W"]) / float(p["cw"])) * (float(p["H"]) / float(p["ch"])),
    accept=between(100, 99999))

t3c("cs.r0142_effective_access_time.v1", ("cs", 142, "Thrashing (computer science)"),
    "operating systems",
    "A memory access takes {ma} ns, and a page fault, which happens on a fraction {p} of "
    "accesses, takes {pf} ms to service. What is the effective access time, in nanoseconds, "
    "taking 1 ms as 10^6 ns? Give the answer to one decimal place.",
    "EAT = ma + p * pf * 1e6", "ns", ("{v} ns", "{v} nanoseconds"), 1,
    sample=lambda r: {"ma": grid(r, "50", "200", "1"), "p": grid(r, "0.0001", "0.0100", "0.0001"),
                      "pf": grid(r, "1.0", "20.0", "0.5")},
    exact=lambda p: frac(p["ma"]) + frac(p["p"]) * frac(p["pf"]) * 10 ** 6,
    approx=lambda p: float(p["ma"]) + float(p["p"]) * float(p["pf"]) * 1e6,
    accept=between(100, 99999))

t3c("cs.r0145_association_lift.v1", ("cs", 145, "Data mining"), "data mining",
    "An association rule's itemset turns up in a fraction {s} of transactions, while its two "
    "items turn up in fractions {s1} and {s2}. What is the rule's lift? Give the answer to "
    "three decimal places.",
    "lift = s / (s1 * s2)", "", (), 3,
    sample=lambda r: {"s": grid(r, "0.010", "0.300", "0.005"),
                      "s1": grid(r, "0.050", "0.900", "0.005"),
                      "s2": grid(r, "0.050", "0.900", "0.005")},
    exact=lambda p: frac(p["s"]) / (frac(p["s1"]) * frac(p["s2"])),
    approx=lambda p: float(p["s"]) / (float(p["s1"]) * float(p["s2"])),
    accept=between(0.5, 999))

t3c("cs.r0148_dynamic_power.v1", ("cs", 148, "ARM architecture family"),
    "computer architecture",
    "A processor core switches {C} nF of capacitance at {V} V and {f} MHz. Taking dynamic "
    "power as the capacitance times the square of the voltage times the frequency, what is "
    "it, in milliwatts? Give the answer to one decimal place.",
    "P = C * V^2 * f", "mW", ("{v} mW", "{v} milliwatts"), 1,
    sample=lambda r: {"C": grid(r, "0.10", "9.00", "0.01"), "V": grid(r, "0.80", "1.50", "0.01"),
                      "f": grid(r, "100", "3000", "10")},
    exact=lambda p: frac(p["C"]) * frac(p["V"]) ** 2 * frac(p["f"]),
    approx=lambda p: float(p["C"]) * float(p["V"]) ** 2 * float(p["f"]),
    accept=between(100, 99999))

# ===========================================================================
# T4c2 - corrected versions of six T7 templates (2026-11-15)
# T4b2's verifier disagreed with every item of these templates but one, and the
# fault was the template's each time (claude/stepT7-composition.md, section 3n
# and T4c2). Each .v2 is its .v1 with only the defect corrected; the .v1 stays
# registered, because the retired items that cite it must still rebuild, but no
# item is drawn from a .v1 again.
#   chem.r0054  the second isotope's abundance and mass were rounded to one
#               significant figure (to_decimal counts significant digits), so the
#               stated abundances did not sum to 100%
#   chem.r0058  the litre-to-cm^3 factor of 1000 was in the formula, not the question
#   chem.r0078  "half of pKa minus the logarithm" read as pKa/2 - log c
#   cs.r0103    the formula gives seconds; the question asked for milliseconds
#   cs.r0142    the question stated no formula; the verifier used the textbook
#               (1 - p) * ma + p * pf, the template ma + p * pf
#   math.r0090  "one undirected edge at every vertex" admitted a degree of s
# ===========================================================================

LN10_V2 = Fraction(d_ln(10))


def _isotope_sample_v2(r: random.Random) -> Params:
    a1 = grid(r, "5.0", "95.0", "0.5")
    a2 = canonical(Decimal(100) - Decimal(a1))                 # exact: a1 + a2 = 100
    m1 = grid(r, "50.0", "120.0", "0.5")
    m2 = canonical(Decimal(m1) + Decimal(grid(r, "1.0", "6.0", "0.5")))
    return {"a1": a1, "a2": a2, "m1": m1, "m2": m2}


t3c("chem.r0054_average_atomic_mass.v2", ("chemistry", 54, "Iron"), "atomic structure",
    "An element has two isotopes: {a1}% of its atoms have a mass of {m1} u and the other "
    "{a2}% have a mass of {m2} u. What is its relative atomic mass? Give the answer to three "
    "decimal places.",
    "M = (a1 * m1 + a2 * m2) / 100", "u", ("{v} u",), 3,
    sample=_isotope_sample_v2,
    exact=lambda p: (frac(p["a1"]) * frac(p["m1"]) + frac(p["a2"]) * frac(p["m2"])) / 100,
    approx=lambda p: (float(p["a1"]) * float(p["m1"])
                      + float(p["a2"]) * float(p["m2"])) / 100.0,
    accept=between(10, 200))

t3c("chem.r0058_molar_conductivity.v2", ("chemistry", 58, "Chloride"), "electrochemistry",
    "A chloride solution of concentration {c} mol/L has a conductivity of {kappa} mS/cm. "
    "Taking molar conductivity as the conductivity divided by the concentration, with the "
    "concentration first expressed in mol/cm^3 (1 L = 1000 cm^3), what is it, in "
    "mS*cm^2/mol? Give the answer as a whole number.",
    "Lambda = kappa / (c / 1000)", "mS*cm^2/mol", ("{v} mS*cm^2/mol",), 0,
    sample=lambda r: {"kappa": grid(r, "0.50", "25.00", "0.05"), "c": grid(r, "0.10", "2.00", "0.05")},
    exact=lambda p: frac(p["kappa"]) * 1000 / frac(p["c"]),
    approx=lambda p: float(p["kappa"]) * 1000.0 / float(p["c"]),
    accept=between(100, 99999))

t3c("chem.r0078_weak_acid_ph.v2", ("chemistry", 78, "Lactic acid"), "acids and bases",
    "A weak acid of pKa {pKa} is dissolved to a concentration of {c} mol/L. Taking the pH "
    "as (pKa - log10(c)) / 2, where c is that concentration in mol/L, what is the pH? Give "
    "the answer to three decimal places.",
    "pH = (pKa - log10(c)) / 2", "", (), 3,
    sample=lambda r: {"pKa": grid(r, "3.00", "5.00", "0.01"),
                      "c": grid(r, "0.0010", "0.5000", "0.0005")},
    exact=lambda p: (frac(p["pKa"]) - Fraction(d_ln(frac(p["c"]))) / LN10_V2) / 2,
    approx=lambda p: (float(p["pKa"]) - math.log10(float(p["c"]))) / 2.0,
    accept=between(1, 7))

t3c("cs.r0103_cpu_time.v2", ("cs", 103, "Central processing unit"), "computer architecture",
    "A program runs {IC} million instructions at {CPI} cycles per instruction on a {f} MHz "
    "processor, where a MHz is a million cycles a second. How long does it take, in "
    "seconds? Give the answer to four decimal places.",
    "t = IC * CPI / f   [s]", "s", ("{v} s", "{v} seconds"), 4,
    sample=lambda r: {"IC": grid(r, "50", "9000", "1"), "CPI": grid(r, "0.80", "5.00", "0.01"),
                      "f": grid(r, "200", "4000", "100")},
    exact=lambda p: frac(p["IC"]) * frac(p["CPI"]) / frac(p["f"]),
    approx=lambda p: float(p["IC"]) * float(p["CPI"]) / float(p["f"]),
    accept=between(0.1, 9999))

t3c("cs.r0142_effective_access_time.v2", ("cs", 142, "Thrashing (computer science)"),
    "operating systems",
    "A memory access takes {ma} ns; a page fault, on a fraction {p} of accesses, takes "
    "{pf} ms to service. Taking the effective access time as (1 - p) x the memory access "
    "time + p x the page-fault service time, with 1 ms = 10^6 ns, what is it, in "
    "nanoseconds? Give the answer to one decimal place.",
    "EAT = (1 - p) * ma + p * pf * 1e6", "ns", ("{v} ns", "{v} nanoseconds"), 1,
    sample=lambda r: {"ma": grid(r, "50", "200", "1"), "p": grid(r, "0.0001", "0.0100", "0.0001"),
                      "pf": grid(r, "1.0", "20.0", "0.5")},
    exact=lambda p: (1 - frac(p["p"])) * frac(p["ma"]) + frac(p["p"]) * frac(p["pf"]) * 10 ** 6,
    approx=lambda p: ((1.0 - float(p["p"])) * float(p["ma"])
                      + float(p["p"]) * float(p["pf"]) * 1e6),
    accept=between(100, 99999))

t3c("math.r0090_cayley_graph_edges.v2", ("maths", 90, "Cayley graph"), "graph theory",
    "In a Cayley graph of a group of order {n}, built from {s} generators none of which is "
    "its own inverse, every vertex is joined by one undirected edge to each of its 2 x {s} "
    "neighbours, one through each generator and one through each inverse. How many edges "
    "does the graph have? Give the answer as a whole number.",
    "E = n * (2 * s) / 2", "", (), 0,
    sample=lambda r: {"n": grid(r, "50", "900", "1"), "s": grid(r, "2", "9", "1")},
    exact=lambda p: frac(p["n"]) * frac(p["s"]),
    approx=lambda p: float(p["n"]) * float(p["s"]),
    accept=between(100, 99999))


# ===========================================================================
# T7r - corrected versions of two T7 templates (2026-11-17)
# T5 round 2 marked one item of each invalid (reason M); the fault is the
# template's wording, so all three items of each are redrawn with their own seeds
# (claude/stepT7-composition.md, D43 and T7r). The .v1 stays registered.
#   cs.r0137   a screen holds whole cells, yet the answer kept a fraction: the
#              question now asks for the area ratio, which is the formula
#   phy.r0081  "whole cycles" contradicted "to the nearest cycle"
# ===========================================================================

t3c("cs.r0137_text_mode_cells.v2", ("cs", 137, "Home computer"), "graphics",
    "A home computer's display is {W} by {H} pixels and its character cells are {cw} by "
    "{ch} pixels. Taking the screen's area divided by the area of one cell, how many "
    "character cells' worth of area does one screen hold? Give the answer to one decimal "
    "place.",
    "cells = (W / cw) * (H / ch)", "", (), 1,
    sample=lambda r: {"W": grid(r, "320", "1920", "1"), "H": grid(r, "200", "1200", "1"),
                      "cw": pick(r, ("6", "8", "9")), "ch": pick(r, ("8", "14", "16"))},
    exact=lambda p: (frac(p["W"]) / frac(p["cw"])) * (frac(p["H"]) / frac(p["ch"])),
    approx=lambda p: (float(p["W"]) / float(p["cw"])) * (float(p["H"]) / float(p["ch"])),
    accept=between(100, 99999))

t3c("phy.r0081_caesium_cycles.v2", ("physics", 81, "Caesium standard"), "metrology",
    "The caesium standard defines the second as 9 192 631 770 cycles of the caesium "
    "transition. How many cycles of that transition pass in {t} nanoseconds? Give the "
    "answer to the nearest cycle.",
    "n = 9192631770 * t   [ns -> s]", "cycles", ("{v} cycles",), 0,
    sample=lambda r: {"t": grid(r, "20", "9000", "10")},
    exact=lambda p: Fraction(9192631770) * frac(p["t"]) / 1000000000,
    approx=lambda p: 9.19263177 * float(p["t"]),
    accept=between(100, 99999))


# ===========================================================================
# Instantiation
# ===========================================================================

def aliases(value_text: str, forms: Tuple[str, ...]) -> List[str]:
    """Every surface form of one numeric answer, canonical first.

    Both the plain and the thousands-grouped number are listed, because
    `gold_match.normalise` turns "12,500" into "12 500" but leaves "12500"
    alone - the two never match each other. The form without trailing zeros
    ("340" for "340.0") is listed too.
    """
    numbers = [value_text]
    for extra in (minimal(value_text), grouped(value_text), grouped(minimal(value_text))):
        if extra not in numbers:
            numbers.append(extra)
    out: List[str] = []
    for n in numbers:
        if n not in out:
            out.append(n)
    for pattern in forms:
        for n in numbers:
            s = pattern.format(v=n)
            if s not in out:
                out.append(s)
    return out


def _leaks(value_text: str, question: str, forms: Tuple[str, ...] = ()) -> bool:
    """True if the answer appears in the question as a whole token run, or
    (added at T3c, 2026-10-05) if every word of one of its M3 all-words
    targets does: "153.5" normalises to "153 5", so a question holding both
    "153" and "5" leaks it under techqa.check_item's leakage rule. The added
    test only rejects more draws, so every draw accepted before still is."""
    q = gm.normalise(question)
    for form in {value_text, grouped(value_text), minimal(value_text)}:
        target = gm.normalise(form)
        if target and re.search(r"\b" + re.escape(target) + r"\b", q):
            return True
    words = set(q.split())
    for kind, value in gm.targets(aliases(value_text, forms), "M3"):
        if kind == "words" and set(value) <= words:
            return True
    return False


def instantiate(template_id: str, seed: int) -> dict:
    """Draw one item from a template. Deterministic in (template_id, seed).

    Returns the item fields a computed item stores: question, gold_answers,
    numeric_value, unit, tolerance, params, and `draws` (how many parameter
    draws were rejected before this one, for the audit trail).
    """
    t = REGISTRY[template_id]
    rng = random.Random(seed)
    for draw in range(1, MAX_DRAWS + 1):
        params = t.sample(rng)
        exact = t.exact(params)
        if exact <= 0 or exact > MAX_VALUE or not t.accept(exact):
            continue
        if on_rounding_boundary(exact, t.decimals):
            continue                                  # 526.5 -> 526 or 527?
        value = round_half_up(exact, t.decimals)
        text = canonical(value)
        if digit_count(minimal(text)) < MIN_DIGITS:
            continue
        if canonical(round_half_up(t.approx(params), t.decimals)) != text:
            continue                                  # rounding boundary: skip
        question = t.question.format(**params)
        if _leaks(text, question, t.forms):
            continue
        tolerance = float(Decimal(1).scaleb(-t.decimals) / 2)
        numeric = int(value) if t.decimals == 0 else float(value)
        return {
            "question": question,
            "gold_answers": aliases(text, t.forms),
            "numeric_value": numeric,
            "unit": t.unit,
            "tolerance": tolerance,
            "params": dict(params),
            "draws": draw,
        }
    raise RuntimeError(f"{template_id}: no acceptable draw in {MAX_DRAWS} (seed {seed})")


def exact_value(template_id: str, params: Params) -> Fraction:
    """The unrounded exact answer for stored params (for audits and tests)."""
    return REGISTRY[template_id].exact(params)

# ===========================================================================
# T7 engineering - pool order (frame walk: t7_frame.jsonl), ranks 45 onward
# Rules C1-C3 of claude/phase-t-techqa-plan.md (T3c), D9, D14.
# ===========================================================================

F_M = ("{v} m", "{v} metres", "{v} meters")


def _slot_sample(r: random.Random) -> Params:
    cap = grid(r, "2000", "20000", "100")
    n = grid(r, "500", str(int(cap) - 100), "50")
    return {"cap": cap, "n": n}


def _brayton_sample(r: random.Random) -> Params:
    Q = grid(r, "120", "900", "5")
    W = grid(r, "25", str(int(float(Q) * 0.55)), "5")
    return {"Q": Q, "W": W}


def _uav_sample(r: random.Random) -> Params:
    mtow = grid(r, "2.0", "600.0", "0.5")
    pay = grid(r, "0.5", str(round(float(mtow) * 0.55, 1)), "0.5")
    return {"mtow": mtow, "pay": pay}


t3c("eng.r0046_radio_horizon.v1", ("engineering", 46, "Radio broadcasting"),
    "telecommunications",
    "A broadcast antenna's radiating centre stands {h} m above level ground. Taking the "
    "radio horizon in kilometres as 3.57 times the square root of the height in metres, how "
    "far away is that horizon? Give the answer to two decimal places.",
    "d = 3.57 * sqrt(h)", "km", ("{v} km", "{v} kilometres"), 2,
    sample=lambda r: {"h": grid(r, "30", "400", "1")},
    exact=lambda p: Fraction(357, 100) * Fraction(d_sqrt(frac(p["h"]))),
    approx=lambda p: 3.57 * math.sqrt(float(p["h"])),
    accept=between(10, 99))

t3c("eng.r0048_stove_energy_cost.v1", ("engineering", 48, "Electric stove"),
    "electrical appliances",
    "An electric stove element rated {P} W is switched on for {t} hours. At {c} cents per "
    "kilowatt-hour, what does that electricity cost, in cents? Give the answer to the "
    "nearest cent.",
    "C = P / 1000 * t * c", "cents", ("{v} cents",), 0,
    sample=lambda r: {"P": grid(r, "800", "3000", "50"), "t": grid(r, "0.5", "5.0", "0.5"),
                      "c": grid(r, "8", "45", "1")},
    exact=lambda p: frac(p["P"]) / 1000 * frac(p["t"]) * frac(p["c"]),
    approx=lambda p: float(p["P"]) / 1000.0 * float(p["t"]) * float(p["c"]),
    accept=between(100, 99999))

t3c("eng.r0050_eroi.v1", ("engineering", 50, "Energy return on investment"),
    "energy economics",
    "A fuel pathway returns {Eo} MJ of fuel energy for every {Ei} MJ of energy invested in "
    "it. What is its energy return on investment? Give the answer to two decimal places.",
    "EROI = Eo / Ei", "", (), 2,
    sample=lambda r: {"Eo": grid(r, "200", "9000", "10"), "Ei": grid(r, "20", "900", "5")},
    exact=lambda p: frac(p["Eo"]) / frac(p["Ei"]),
    approx=lambda p: float(p["Eo"]) / float(p["Ei"]),
    accept=between(1.05, 99))

t3c("eng.r0051_fuel_cell_stack_power.v1", ("engineering", 51, "Fuel cell"),
    "electrochemical power",
    "A fuel cell stack of {n} cells in series holds {V} V across each cell and delivers "
    "{I} A. What is the stack's electrical power output, in watts? Give the answer to the "
    "nearest watt.",
    "P = n * V * I", "W", F_W, 0,
    sample=lambda r: {"n": grid(r, "20", "200", "1"), "V": grid(r, "0.60", "0.85", "0.01"),
                      "I": grid(r, "10", "400", "5")},
    exact=lambda p: frac(p["n"]) * frac(p["V"]) * frac(p["I"]),
    approx=lambda p: float(p["n"]) * float(p["V"]) * float(p["I"]),
    accept=between(100, 99999))

t3c("eng.r0058_slot_utilisation.v1", ("engineering", 58, "Container ship"),
    "naval architecture",
    "A container ship with a capacity of {cap} TEU leaves port with {n} TEU on board. What "
    "percentage of its slots is filled? Give the answer to one decimal place.",
    "u = n / cap * 100", "%", F_PCT, 1,
    sample=_slot_sample,
    exact=lambda p: frac(p["n"]) / frac(p["cap"]) * 100,
    approx=lambda p: float(p["n"]) / float(p["cap"]) * 100.0,
    accept=between(10, 99.9))

t3c("eng.r0060_brayton_thermal_efficiency.v1", ("engineering", 60, "Gas-turbine engine"),
    "thermodynamics",
    "A gas turbine is supplied with {Q} MW of fuel heat and produces {W} MW of net "
    "mechanical work. What is its thermal efficiency, as a percentage? Give the answer to "
    "one decimal place.",
    "eta = W / Q * 100", "%", F_PCT, 1,
    sample=_brayton_sample,
    exact=lambda p: frac(p["W"]) / frac(p["Q"]) * 100,
    approx=lambda p: float(p["W"]) / float(p["Q"]) * 100.0,
    accept=between(10, 60))

t3c("eng.r0061_rayleigh_resolution.v1", ("engineering", 61, "Space telescope"),
    "optical instruments",
    "A space telescope with a primary mirror {D} m across observes at a wavelength of "
    "{lam} nm. Taking the Rayleigh criterion as 1.22 times the wavelength divided by the "
    "mirror diameter, what is its angular resolution, in nanoradians? Give the answer to "
    "one decimal place.",
    "theta = 1.22 * lam / D   [nm/m -> nrad]", "nrad", ("{v} nrad", "{v} nanoradians"), 1,
    sample=lambda r: {"D": grid(r, "0.3", "6.5", "0.1"), "lam": grid(r, "300", "2200", "10")},
    exact=lambda p: Fraction(122, 100) * frac(p["lam"]) / frac(p["D"]),
    approx=lambda p: 1.22 * float(p["lam"]) / float(p["D"]),
    accept=between(100, 9999))

t3c("eng.r0064_hull_speed.v1", ("engineering", 64, "Sailing ship"), "naval architecture",
    "A sailing ship has a waterline length of {L} ft. Taking hull speed in knots as 1.34 "
    "times the square root of the waterline length in feet, what is its hull speed, in "
    "knots? Give the answer to two decimal places.",
    "v = 1.34 * sqrt(L)", "kn", ("{v} kn", "{v} knots"), 2,
    sample=lambda r: {"L": grid(r, "20", "400", "1")},
    exact=lambda p: Fraction(134, 100) * Fraction(d_sqrt(frac(p["L"]))),
    approx=lambda p: 1.34 * math.sqrt(float(p["L"])),
    accept=between(5, 99))

t3c("eng.r0065_charcoal_yield.v1", ("engineering", 65, "Charcoal"), "process engineering",
    "A kiln is charged with {m} kg of dry wood and converts it to charcoal at a yield of "
    "{y}% by mass. How many kilograms of charcoal does the charge give? Give the answer to "
    "one decimal place.",
    "m_c = m * y / 100", "kg", F_KG, 1,
    sample=lambda r: {"m": grid(r, "500", "9000", "50"), "y": grid(r, "15", "38", "1")},
    exact=lambda p: frac(p["m"]) * frac(p["y"]) / 100,
    approx=lambda p: float(p["m"]) * float(p["y"]) / 100.0,
    accept=between(100, 99999))

t3c("eng.r0066_board_sheet_mass.v1", ("engineering", 66, "Cardboard"),
    "packaging materials",
    "A sheet of corrugated board measures {a} m by {b} m and has a grammage of {g} g/m^2. "
    "What is the mass of the sheet, in grams? Give the answer to the nearest gram.",
    "m = a * b * g", "g", F_G, 0,
    sample=lambda r: {"a": grid(r, "0.20", "2.50", "0.05"), "b": grid(r, "0.20", "2.50", "0.05"),
                      "g": grid(r, "120", "800", "10")},
    exact=lambda p: frac(p["a"]) * frac(p["b"]) * frac(p["g"]),
    approx=lambda p: float(p["a"]) * float(p["b"]) * float(p["g"]),
    accept=between(100, 99999))

t3c("eng.r0067_cavity_free_spectral_range.v1",
    ("engineering", 67, "Gravitational-wave observatory"), "optical instruments",
    "A gravitational-wave detector has arm cavities {L} m long. Taking the speed of light "
    "as 3 x 10^8 m/s, what is the free spectral range of one arm, the speed of light "
    "divided by twice the arm length, in kilohertz? Give the answer to one decimal place.",
    "f = 3e8 / (2 * L)   [Hz -> kHz]", "kHz", ("{v} kHz", "{v} kilohertz"), 1,
    sample=lambda r: {"L": grid(r, "300", "4000", "10")},
    exact=lambda p: Fraction(150000) / frac(p["L"]),
    approx=lambda p: 150000.0 / float(p["L"]),
    accept=between(10, 9999))

t3c("eng.r0068_roundabout_circumference.v1", ("engineering", 68, "Roundabout"),
    "transport infrastructure",
    "A roundabout has an inscribed circle diameter of {d} m. Taking pi = 3.14159, what is "
    "the circumference of that circle, in metres? Give the answer to one decimal place.",
    "C = pi * d", "m", F_M, 1,
    sample=lambda r: {"d": grid(r, "14.0", "60.0", "0.5")},
    exact=lambda p: PI5 * frac(p["d"]),
    approx=lambda p: 3.14159 * float(p["d"]))

t3c("eng.r0069_rivet_shear_capacity.v1", ("engineering", 69, "Rivet"), "machine elements",
    "A rivet {d} mm in diameter is loaded in single shear and its allowable shear stress "
    "is {tau} MPa. Taking pi = 3.14159, what load can it carry, in kilonewtons? Give the "
    "answer to two decimal places.",
    "F = tau * pi * d^2 / 4   [N -> kN]", "kN", ("{v} kN", "{v} kilonewtons"), 2,
    sample=lambda r: {"d": grid(r, "3.0", "25.0", "0.5"), "tau": grid(r, "60", "240", "5")},
    exact=lambda p: frac(p["tau"]) * PI5 * frac(p["d"]) ** 2 / 4 / 1000,
    approx=lambda p: float(p["tau"]) * 3.14159 * float(p["d"]) ** 2 / 4000.0,
    accept=between(1, 999))

t3c("eng.r0070_availability.v1", ("engineering", 70, "Maintenance"),
    "reliability engineering",
    "A machine has a mean time between failures of {mtbf} hours and a mean time to repair "
    "of {mttr} hours. What is its availability, as a percentage? Give the answer to two "
    "decimal places.",
    "A = mtbf / (mtbf + mttr) * 100", "%", F_PCT, 2,
    sample=lambda r: {"mtbf": grid(r, "200", "9000", "50"), "mttr": grid(r, "1.0", "48.0", "0.5")},
    exact=lambda p: frac(p["mtbf"]) / (frac(p["mtbf"]) + frac(p["mttr"])) * 100,
    approx=lambda p: float(p["mtbf"]) / (float(p["mtbf"]) + float(p["mttr"])) * 100.0,
    accept=between(80, 99.99))

t3c("eng.r0071_cylinder_swept_volume.v1", ("engineering", 71, "Straight engine"),
    "automotive engineering",
    "One cylinder of a straight engine has a bore of {b} mm and a stroke of {s} mm. Taking "
    "pi = 3.14159, what is that cylinder's swept volume, in cubic centimetres? Give the "
    "answer to one decimal place.",
    "V = pi * b^2 * s / 4   [mm^3 -> cm^3]", "cm^3", ("{v} cm^3", "{v} cc",
                                                      "{v} cubic centimetres"), 1,
    sample=lambda r: {"b": grid(r, "60.0", "105.0", "0.5"), "s": grid(r, "55.0", "110.0", "0.5")},
    exact=lambda p: PI5 * frac(p["b"]) ** 2 * frac(p["s"]) / 4 / 1000,
    approx=lambda p: 3.14159 * float(p["b"]) ** 2 * float(p["s"]) / 4000.0,
    accept=between(100, 9999))

t3c("eng.r0074_tsiolkovsky_delta_v.v1", ("engineering", 74, "Rocket"), "propulsion",
    "A rocket stage has an effective exhaust velocity of {ve} km/s and a mass ratio of "
    "{R}. Taking the ideal velocity change as the exhaust velocity times the natural "
    "logarithm of the mass ratio, what is its delta-v, in kilometres per second? Give the "
    "answer to two decimal places.",
    "dv = ve * ln(R)", "km/s", ("{v} km/s",), 2,
    sample=lambda r: {"ve": grid(r, "2.50", "4.50", "0.05"), "R": grid(r, "1.5", "8.0", "0.1")},
    exact=lambda p: frac(p["ve"]) * Fraction(d_ln(p["R"])),
    approx=lambda p: float(p["ve"]) * math.log(float(p["R"])),
    accept=between(1, 99))

t3c("eng.r0076_noc_link_bandwidth.v1", ("engineering", 76, "Network on a chip"),
    "digital design",
    "A network-on-chip link is {w} bits wide and is clocked at {f} MHz, transferring one "
    "word each clock. What is its bandwidth in megabytes per second, taking 1 MB as 10^6 "
    "bytes? Give the answer to the nearest megabyte per second.",
    "BW = w * f / 8   [Mbit/s -> MB/s]", "MB/s", ("{v} MB/s", "{v} megabytes per second"), 0,
    sample=lambda r: {"w": grid(r, "32", "512", "32"), "f": grid(r, "200", "2000", "50")},
    exact=lambda p: frac(p["w"]) * frac(p["f"]) / 8,
    approx=lambda p: float(p["w"]) * float(p["f"]) / 8.0,
    accept=between(100, 99999))

t3c("eng.r0082_paddle_rim_speed.v1", ("engineering", 82, "Paddle steamer"),
    "marine engineering",
    "A paddle steamer's wheel is {D} m in diameter and turns at {n} rpm. Taking "
    "pi = 3.14159, what is the speed of its rim, in metres per second? Give the answer to "
    "two decimal places.",
    "v = pi * D * n / 60", "m/s", ("{v} m/s", "{v} metres per second"), 2,
    sample=lambda r: {"D": grid(r, "3.0", "9.0", "0.5"), "n": grid(r, "10", "45", "1")},
    exact=lambda p: PI5 * frac(p["D"]) * frac(p["n"]) / 60,
    approx=lambda p: 3.14159 * float(p["D"]) * float(p["n"]) / 60.0,
    accept=between(1, 99))

t3c("eng.r0084_mean_piston_speed.v1", ("engineering", 84, "Reciprocating engine"),
    "mechanical engineering",
    "A reciprocating engine has a stroke of {s} mm and runs at {n} rpm. What is its mean "
    "piston speed, in metres per minute? Give the answer to the nearest metre per minute.",
    "v = 2 * s * n   [mm/min -> m/min]", "m/min", ("{v} m/min", "{v} metres per minute"), 0,
    sample=lambda r: {"s": grid(r, "60.0", "110.0", "0.5"), "n": grid(r, "1000", "7000", "100")},
    exact=lambda p: 2 * frac(p["s"]) * frac(p["n"]) / 1000,
    approx=lambda p: 2.0 * float(p["s"]) * float(p["n"]) / 1000.0,
    accept=between(100, 9999))

t3c("eng.r0085_image_frequency.v1", ("engineering", 85, "Frequency mixer"),
    "radio engineering",
    "A superheterodyne receiver is tuned to {frf} MHz and uses an intermediate frequency "
    "of {fif} MHz, with the local oscillator above the signal. At which frequency, in "
    "megahertz, does its image fall? Give the answer to one decimal place.",
    "f_image = frf + 2 * fif", "MHz", ("{v} MHz", "{v} megahertz"), 1,
    sample=lambda r: {"frf": grid(r, "88.0", "960.0", "0.1"),
                      "fif": grid(r, "10.7", "70.0", "0.1")},
    exact=lambda p: frac(p["frf"]) + 2 * frac(p["fif"]),
    approx=lambda p: float(p["frf"]) + 2.0 * float(p["fif"]),
    accept=between(100, 9999))

t3c("eng.r0089_rss_tolerance_stack.v1", ("engineering", 89, "Interchangeable parts"),
    "production engineering",
    "In an assembly of {n} interchangeable parts, each part's dimension has a standard "
    "deviation of {t} micrometres. Taking the statistical stack-up as the part figure "
    "times the square root of the number of parts, what is the stack-up, in micrometres? "
    "Give the answer to one decimal place.",
    "T = t * sqrt(n)", "um", ("{v} um", "{v} µm", "{v} micrometres"), 1,
    sample=lambda r: {"n": grid(r, "4", "40", "1"), "t": grid(r, "20", "300", "5")},
    exact=lambda p: frac(p["t"]) * Fraction(d_sqrt(frac(p["n"]))),
    approx=lambda p: float(p["t"]) * math.sqrt(float(p["n"])),
    accept=between(100, 9999))

t3c("eng.r0090_annual_flush_volume.v1", ("engineering", 90, "Flush toilet"),
    "sanitary engineering",
    "A household flushes a {v} L cistern {n} times a day. How many litres of water is "
    "that over a year of 365 days? Give the answer to the nearest litre.",
    "V = n * v * 365", "L", ("{v} L", "{v} litres", "{v} liters"), 0,
    sample=lambda r: {"v": grid(r, "3.0", "13.0", "0.5"), "n": grid(r, "3", "12", "1")},
    exact=lambda p: frac(p["n"]) * frac(p["v"]) * 365,
    approx=lambda p: float(p["n"]) * float(p["v"]) * 365.0,
    accept=between(1000, 99999))

t3c("eng.r0091_twilight_factor.v1", ("engineering", 91, "Binoculars"), "optical instruments",
    "A pair of binoculars gives a magnification of {M} with objective lenses {D} mm "
    "across. Taking the twilight factor as the square root of the magnification times the "
    "objective diameter in millimetres, what is its twilight factor? Give the answer to "
    "one decimal place.",
    "TF = sqrt(M * D)", "", (), 1,
    sample=lambda r: {"M": grid(r, "6", "20", "1"), "D": grid(r, "20", "80", "1")},
    exact=lambda p: Fraction(d_sqrt(frac(p["M"]) * frac(p["D"]))),
    approx=lambda p: math.sqrt(float(p["M"]) * float(p["D"])),
    accept=between(10, 99))

t3c("eng.r0092_payload_fraction.v1", ("engineering", 92, "Unmanned aerial vehicle"),
    "aerospace engineering",
    "An unmanned aerial vehicle has a maximum take-off mass of {mtow} kg and carries a "
    "payload of {pay} kg. What percentage of its take-off mass is payload? Give the answer "
    "to one decimal place.",
    "pf = pay / mtow * 100", "%", F_PCT, 1,
    sample=_uav_sample,
    exact=lambda p: frac(p["pay"]) / frac(p["mtow"]) * 100,
    approx=lambda p: float(p["pay"]) / float(p["mtow"]) * 100.0,
    accept=between(5, 60))