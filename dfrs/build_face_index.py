"""
Pre-compute face embeddings for every uploaded photo.

Photos are normally encoded the first time they are uploaded or
compared. Run this once after upgrading (or after restoring the
uploads folder) so the first face search is fast.

Usage:  python build_face_index.py
"""

from app import (
    app, db, MissingPerson, FoundPerson,
    get_person_encodings, person_photo_filenames,
)
import face_model


def main():
    if not face_model.FACE_LIB_AVAILABLE:
        raise SystemExit("face_recognition is not installed.")

    with app.app_context():
        db.create_all()
        total = usable = 0
        groups = [
            ("missing", MissingPerson.query.all()),
            ("found", FoundPerson.query.all()),
        ]
        for person_type, people in groups:
            for person in people:
                encodings, problems = get_person_encodings(person_type, person)
                total += len(person_photo_filenames(person_type, person))
                usable += len(encodings)
                for filename, reason in problems:
                    print(f"[{person_type} #{person.id} {person.full_name}] {filename}: {reason}")

        print(f"Done: {usable} of {total} photos have a usable face.")


if __name__ == "__main__":
    main()
