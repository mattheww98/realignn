"""Convert the Fabini JARVIS-style atom dictionaries to canonical records."""

import argparse
import json
from pathlib import Path

from pymatgen.core import Lattice, Structure


def convert(source: Path, destination: Path) -> None:
    raw = json.loads(source.read_text(encoding="utf-8"))
    records = []
    for material_id, values in raw.items():
        atoms = values["atoms"]
        properties = atoms.get("props")
        site_properties = None
        if properties is not None and any(properties):
            site_properties = {"source_property": properties}
        structure = Structure(
            lattice=Lattice(atoms["lattice_mat"]),
            species=atoms["elements"],
            coords=atoms["coords"],
            coords_are_cartesian=bool(atoms.get("cartesian", False)),
            site_properties=site_properties,
        )
        records.append(
            {
                "id": material_id,
                "structure": structure.as_dict(),
                "target": float(values["SLME"]),
            }
        )
    destination.write_text(json.dumps(records), encoding="utf-8")
    print(f"wrote {len(records)} records to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)


if __name__ == "__main__":
    main()
