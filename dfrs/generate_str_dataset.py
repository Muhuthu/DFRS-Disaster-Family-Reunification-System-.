"""
Generate the synthetic STR datasets used by DFRS.

Outputs (in data/):
  str_reference_population.csv  - 1,000 unrelated synthetic people.
                                  Used only to estimate allele
                                  frequencies for the LR statistics.
  demo_cases.csv                - 200 ready-made test cases. Each has a
                                  missing person (name, age, location),
                                  their personal-item sample, mother and
                                  father, the matching found person and
                                  an unrelated found person. Every 5th
                                  case adds a partial profile and every
                                  7th a one-locus typing error.

All data is synthetic. Allele ranges follow the published ranges of
each locus; the weights are a smooth bell shape, not real population
frequencies.

Usage:  python generate_str_dataset.py
"""

import csv
import os
import random

from dna_model import LOCI, STRProfile

SEED = 2026
POPULATION_SIZE = 1000

# locus -> list of alleles (common range, incl. some microvariants)
ALLELES = {
    "D8S1179": ["8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18"],
    "D21S11": ["26", "27", "28", "29", "29.2", "30", "30.2", "31", "31.2", "32", "32.2", "33.2", "34", "35"],
    "D7S820": ["6", "7", "8", "9", "10", "11", "12", "13", "14"],
    "CSF1PO": ["7", "8", "9", "10", "11", "12", "13", "14"],
    "D3S1358": ["12", "13", "14", "15", "16", "17", "18", "19"],
    "TH01": ["5", "6", "7", "8", "9", "9.3", "10"],
    "D13S317": ["7", "8", "9", "10", "11", "12", "13", "14", "15"],
    "D16S539": ["8", "9", "10", "11", "12", "13", "14", "15"],
    "D2S1338": ["16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26"],
    "D19S433": ["11", "12", "13", "13.2", "14", "14.2", "15", "15.2", "16", "17"],
    "vWA": ["13", "14", "15", "16", "17", "18", "19", "20", "21"],
    "TPOX": ["6", "7", "8", "9", "10", "11", "12"],
    "D18S51": ["11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22"],
    "D5S818": ["7", "8", "9", "10", "11", "12", "13", "14"],
    "FGA": ["18", "19", "20", "21", "22", "22.2", "23", "24", "25", "26", "27"],
}


def _weights(n):
    mid = (n - 1) / 2
    spread = max(n / 4, 1)
    return [2.718 ** (-((i - mid) ** 2) / (2 * spread ** 2)) for i in range(n)]


WEIGHTS = {loc: _weights(len(a)) for loc, a in ALLELES.items()}


def random_allele(rng, locus):
    return rng.choices(ALLELES[locus], WEIGHTS[locus])[0]


def random_person(rng, sex=None):
    sex = sex or rng.choice(["F", "M"])
    loci = {loc: tuple(sorted((random_allele(rng, loc), random_allele(rng, loc)),
                              key=lambda x: float(x)))
            for loc in LOCI}
    return STRProfile(loci, ("X", "X") if sex == "F" else ("X", "Y"))


def child_of(rng, mother, father, sex=None):
    sex = sex or rng.choice(["F", "M"])
    loci = {}
    for loc in LOCI:
        alleles = (rng.choice(mother.loci[loc]), rng.choice(father.loci[loc]))
        loci[loc] = tuple(sorted(alleles, key=lambda x: float(x)))
    return STRProfile(loci, ("X", "X") if sex == "F" else ("X", "Y"))


NUM_CASES = 200

FIRST_F = ["Wanjiku", "Achieng", "Chebet", "Njeri", "Akinyi", "Mwende", "Wairimu", "Atieno",
           "Jepkosgei", "Nafula", "Kerubo", "Moraa", "Zawadi", "Amina", "Halima", "Nyokabi",
           "Cherono", "Auma", "Wambui", "Kemunto"]
FIRST_M = ["Kamau", "Otieno", "Kipchoge", "Mwangi", "Omondi", "Kiprono", "Mutua", "Wafula",
           "Njoroge", "Ochieng", "Barasa", "Kibet", "Juma", "Hassan", "Onyango", "Kariuki",
           "Rotich", "Maina", "Odhiambo", "Kimani"]
SURNAMES = ["Mwangi", "Otieno", "Kiprotich", "Wanjala", "Ndungu", "Ouma", "Chepkoech", "Mutiso",
            "Karanja", "Owino", "Langat", "Nyaga", "Wekesa", "Kirui", "Omollo", "Gitau",
            "Koech", "Mbugua", "Achola", "Ruto"]
LOCATIONS = ["Mai Mahiu", "Budalang'i", "Kano Plains", "Tana River", "Garissa Town", "Narok",
             "Nyando", "Mathare", "Kisumu Nyalenda", "Molo", "Londiani", "Kericho Town",
             "Ahero", "Hola", "Isiolo", "Elgeyo Marakwet", "Pokot", "Voi", "Lamu", "Mukuru"]
DISASTERS = ["Mai Mahiu Floods", "Budalang'i Floods", "Kano Plains Floods", "Tana River Floods",
             "Garissa Floods", "Elgeyo Marakwet Landslide", "Nairobi Building Collapse",
             "Molo Fire"]
SHELTERS = ["Naivasha shelter", "Kisumu Red Cross camp", "Garissa County Hospital",
            "Nakuru Level 5 Hospital", "Hola relief camp", "Busia school shelter",
            "Kenyatta National Hospital", "Narok stadium camp"]

PARTIAL_LOCI = 10   # degraded sample: only some loci could be typed


def partial(profile, rng, keep=PARTIAL_LOCI):
    loci = rng.sample(LOCI, keep)
    return STRProfile({l: profile.loci[l] for l in LOCI if l in loci}, profile.sex)


def typing_error(profile, rng):
    """Copy of the profile with one allele changed at one locus."""
    loci = dict(profile.loci)
    locus = rng.choice(LOCI)
    a, b = loci[locus]
    options = [x for x in ALLELES[locus] if x not in (a, b)]
    loci[locus] = tuple(sorted((a, rng.choice(options)), key=float))
    return STRProfile(loci, profile.sex), locus


def main():
    rng = random.Random(SEED)
    os.makedirs("data", exist_ok=True)

    with open("data/str_reference_population.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sample_ID", "Sex", "Profile"])
        for i in range(1, POPULATION_SIZE + 1):
            p = random_person(rng)
            writer.writerow([f"REF-{i:04d}", "F" if p.sex == ("X", "X") else "M", p.to_string()])

    header = ["Case", "Sample_Code", "Role", "Register_As", "Sample_Source",
              "Person_Name", "Gender", "Age", "Location", "Disaster_Event",
              "Expected_Result", "Profile"]
    rows = []

    for case in range(1, NUM_CASES + 1):
        cid = f"CASE-{case:03d}"
        sex = rng.choice(["F", "M"])
        surname = rng.choice(SURNAMES)
        first = rng.choice(FIRST_F if sex == "F" else FIRST_M)
        name = f"{first} {surname}"
        age = rng.randint(2, 75)
        gender = "Female" if sex == "F" else "Male"
        seen = rng.choice(LOCATIONS)
        disaster = rng.choice(DISASTERS)
        shelter = rng.choice(SHELTERS)

        mother = random_person(rng, "F")
        father = random_person(rng, "M")
        missing = child_of(rng, mother, father, sex)
        unrelated = random_person(rng)
        mother_name = f"{rng.choice(FIRST_F)} {surname}"
        father_name = f"{rng.choice(FIRST_M)} {surname}"

        def row(n, role, register_as, source, pname, pgender, page, loc, expected, profile):
            rows.append([cid, f"{cid}-{n}", role, register_as, source, pname, pgender,
                         page, loc, disaster, expected, profile.to_string()])

        row("M1", "missing_person_personal_item", "missing person DNA",
            "Personal item of missing person (toothbrush, hairbrush, razor)",
            name, gender, age, seen,
            "vs F1: Same person (identity)", missing)
        row("M2", "mother_reference", "missing person DNA",
            "Biological mother", mother_name, "Female", "", seen,
            "vs F1: Parent / child", mother)
        row("M3", "father_reference", "missing person DNA",
            "Biological father", father_name, "Male", "", seen,
            "vs F1: Parent / child", father)
        row("F1", "found_person_true_match", "found person DNA",
            "Found person - buccal swab", f"Unknown {gender} {cid[-3:]}", gender, "",
            shelter, "vs M1: Same person; vs M2/M3: Parent / child", missing)
        row("F2", "found_person_unrelated", "found person DNA",
            "Found person - buccal swab", f"Unknown person {cid[-3:]}-B",
            "Female" if unrelated.sex == ("X", "X") else "Male", "",
            rng.choice(SHELTERS), "vs M1/M2/M3: Excluded", unrelated)

        # Harder scenarios on some cases
        if case % 5 == 0:
            row("F3", "found_person_partial_profile", "found person DNA",
                "Found person - blood sample", f"Unknown {gender} {cid[-3:]}-P", gender, "",
                shelter, f"vs M1: Same person ({PARTIAL_LOCI} loci only)",
                partial(missing, rng))
        if case % 7 == 0:
            err, locus = typing_error(missing, rng)
            row("F4", "found_person_typing_error", "found person DNA",
                "Found person - buccal swab", f"Unknown {gender} {cid[-3:]}-E", gender, "",
                shelter, f"vs M1: Inconclusive (1 locus differs: {locus}) - re-test", err)

    with open("data/demo_cases.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Wrote {POPULATION_SIZE} reference profiles and {NUM_CASES} demo cases "
          f"({len(rows)} profiles) to data/")


if __name__ == "__main__":
    main()
