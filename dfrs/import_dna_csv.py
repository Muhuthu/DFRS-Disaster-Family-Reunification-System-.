"""
Load the STR reference population into the database.

The reference profiles are anonymous. DFRS uses them only to estimate
how common each allele is, which the DNA likelihood ratios need.

Usage:
    python generate_str_dataset.py   # only if data/ is missing the CSV
    python import_dna_csv.py         # load it (skips if already loaded)
    python import_dna_csv.py --replace   # wipe and reload
"""

import csv
import os
import sys

from app import app, db, DNAReferenceProfile
import dna_model

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "str_reference_population.csv")


def import_reference_profiles(replace=False):
    if not os.path.exists(CSV_PATH):
        sys.exit(f"{CSV_PATH} not found. Run 'python generate_str_dataset.py' first.")

    with app.app_context():
        db.create_all()

        existing = DNAReferenceProfile.query.count()
        if existing and not replace:
            print(f"{existing} reference profiles already loaded. "
                  "Use --replace to reload.")
            return

        if replace:
            DNAReferenceProfile.query.delete()

        inserted = skipped = 0
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    profile = dna_model.parse_profile(row["Profile"]).to_string()
                except dna_model.ProfileFormatError as exc:
                    print(f"Skipping {row.get('Sample_ID')}: {exc}")
                    skipped += 1
                    continue
                db.session.add(DNAReferenceProfile(
                    sample_id=row["Sample_ID"],
                    sex=row.get("Sex") or None,
                    profile=profile,
                ))
                inserted += 1

        db.session.commit()
        print(f"Imported {inserted} reference profiles ({skipped} skipped).")


if __name__ == "__main__":
    import_reference_profiles(replace="--replace" in sys.argv)
