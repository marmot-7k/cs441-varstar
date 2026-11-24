"""The six target classes and where each one comes from.

Training/validation data: OGLE-IV Collection of Variable Stars (OCVS),
Galactic disk fields (``gd/``). All six classes are taken from the same
survey footprint so that cadence/depth differences between fields cannot
leak into the class label, and Galactic-disk stars are the closest OGLE
analogue to the ZTF test stars.

Test data: ZTF r-band light curves of stars whose VSX type is in
``vsx_types``. Only exact VSX type codes are accepted -- uncertain types
(trailing ':') and combined types ("EA+DSCT", "DSCT|GDOR") are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass

OGLE_BASE_URL = "https://www.astrouw.edu.pl/ogle/ogle4/OCVS"


@dataclass(frozen=True)
class ClassSpec:
    label: str                   # canonical label used everywhere in the project
    ogle_dir: str                # OCVS directory, relative to OGLE_BASE_URL
    catalog_files: tuple[str, ...]  # parameter file(s) in ogle_dir
    ident_subtypes: tuple[str, ...]  # accepted values of ident.dat column 2 (subtype/mode)
    phot_dir: str                # I-band photometry directory, relative to ogle_dir
    phot_archive: str            # tarball of the photometry directory (members start with phot_dir)
    vsx_types: tuple[str, ...]   # exact VSX type codes for the ZTF test set


CLASSES: dict[str, ClassSpec] = {
    "RRab": ClassSpec(
        label="RRab",
        ogle_dir="gd/rrlyr",
        catalog_files=("RRab.dat",),
        ident_subtypes=("RRab",),
        phot_dir="phot/I",
        phot_archive="phot.tar.gz",
        vsx_types=("RRAB",),
    ),
    "RRc": ClassSpec(
        label="RRc",
        ogle_dir="gd/rrlyr",
        catalog_files=("RRc.dat",),
        ident_subtypes=("RRc",),
        phot_dir="phot/I",
        phot_archive="phot.tar.gz",
        vsx_types=("RRC",),
    ),
    # Single-mode classical Cepheids: fundamental (F) and first overtone (1O).
    # Multi-mode Cepheids are excluded (no clean single-period analogue in VSX).
    "DCEP": ClassSpec(
        label="DCEP",
        ogle_dir="gd/cep",
        catalog_files=("cepF.dat", "cep1O.dat"),
        ident_subtypes=("F", "1O"),
        phot_dir="phot/I",
        phot_archive="phot.tar.gz",
        vsx_types=("DCEP", "DCEPS"),
    ),
    "DSCT": ClassSpec(
        label="DSCT",
        ogle_dir="gd/dsct",
        catalog_files=("dsct.dat",),
        ident_subtypes=("singlemode", "multimode"),
        phot_dir="phot_ogle4/I",
        phot_archive="phot_ogle4.tar.gz",
        vsx_types=("DSCT", "HADS"),
    ),
    # Eclipsing binaries share one catalog file; the contact / non-contact
    # split comes from the subtype column of ident.dat (C / NC).
    "EB_NC": ClassSpec(
        label="EB_NC",
        ogle_dir="gd/ecl",
        catalog_files=("ecl.dat",),
        ident_subtypes=("NC",),
        phot_dir="phot_ogle4/I",
        phot_archive="phot_ogle4.tar.gz",
        vsx_types=("EA",),
    ),
    "EB_C": ClassSpec(
        label="EB_C",
        ogle_dir="gd/ecl",
        catalog_files=("ecl.dat",),
        ident_subtypes=("C",),
        phot_dir="phot_ogle4/I",
        phot_archive="phot_ogle4.tar.gz",
        vsx_types=("EW",),
    ),
}

LABELS: tuple[str, ...] = tuple(CLASSES)

DISPLAY_NAMES: dict[str, str] = {
    "RRab": "RR Lyrae (RRab)",
    "RRc": "RR Lyrae (RRc)",
    "DCEP": "Classical Cepheid",
    "DSCT": "Delta Scuti",
    "EB_NC": "Eclipsing binary (non-contact)",
    "EB_C": "Eclipsing binary (contact)",
}


def label_from_vsx_type(vsx_type: str) -> str | None:
    """Map an exact VSX type code to a project label, or None if not one of ours."""
    code = vsx_type.strip().upper()
    for spec in CLASSES.values():
        if code in spec.vsx_types:
            return spec.label
    return None
