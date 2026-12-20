"""Area unit conversions.

International definitions:
    1 acre    = 4046.8564224 m^2 (international acre, 43,560 ft^2)
    1 hectare = 10,000 m^2

Punjab revenue (agricultural land) units, as used by farmers in the cluster:
    1 acre  = 8 kanal
    1 kanal = 20 marla  ->  1 acre = 160 marla, 1 marla = 272.25 ft^2
NOTE: urban/housing "marla" is often 225 ft^2; this module uses the revenue
(agricultural) definition. Confirm with VGreen which unit their staff report in.
"""

M2_PER_ACRE = 4046.8564224
M2_PER_HECTARE = 10_000.0
KANAL_PER_ACRE = 8
MARLA_PER_ACRE = 160


def m2_to_acres(m2):
    return m2 / M2_PER_ACRE


def m2_to_hectares(m2):
    return m2 / M2_PER_HECTARE


def m2_to_kanal(m2):
    return m2 / M2_PER_ACRE * KANAL_PER_ACRE


def m2_to_marla(m2):
    return m2 / M2_PER_ACRE * MARLA_PER_ACRE


def acres_to_m2(acres):
    return acres * M2_PER_ACRE
