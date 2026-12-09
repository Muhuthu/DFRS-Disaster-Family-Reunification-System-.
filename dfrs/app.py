from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, send_from_directory
)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect, CSRFError
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os
import re
from sqlalchemy import URL
from PIL import Image, UnidentifiedImageError

import face_model
import dna_model
import human_detector
import gemini_validator  


load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv("SECRET_KEY")

if not app.secret_key:
    raise RuntimeError(
        "SECRET_KEY is missing. Please configure it in the .env file."
    )


def env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# =========================
# SESSION SECURITY
# =========================

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Set SESSION_COOKIE_SECURE=true in .env once the site runs on HTTPS.
app.config["SESSION_COOKIE_SECURE"] = env_flag("SESSION_COOKIE_SECURE", False)

app.config["PERMANENT_SESSION_LIFETIME"] = 1800

# CSRF protection for every POST form (token added in each template).
app.config["WTF_CSRF_TIME_LIMIT"] = None   # token lives as long as the session
csrf = CSRFProtect(app)

app.config["UPLOAD_FOLDER"] = os.path.join(
    app.root_path,
    "uploads",
    "persons"
)

app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB total (multiple photos)

ALLOWED_IMAGE_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png"
}

MAX_PHOTOS = 6

# Where a DNA sample came from. For a missing person this decides
# what the comparison tests: a personal item -> same person;
# a relative -> parent/child kinship. Both are always computed.
SAMPLE_SOURCES = [
    "Personal item of missing person (toothbrush, hairbrush, razor)",
    "Stored medical sample of missing person",
    "Biological mother",
    "Biological father",
    "Biological child",
    "Found person - buccal swab",
    "Found person - blood sample",
    "Other",
]

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8


def allowed_image(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_IMAGE_EXTENSIONS
    )

def validate_image_file(file):
    """
    Verify that an uploaded file contains a valid image.
    Only JPEG and PNG images are accepted.
    """

    try:
        file.stream.seek(0)

        with Image.open(file.stream) as image:
            if image.format not in ["JPEG", "PNG"]:
                return False

            image.verify()

        file.stream.seek(0)
        return True

    except (UnidentifiedImageError, OSError, ValueError):
        file.stream.seek(0)
        return False
    
def validate_human_photo(image_path):
    """
    Return (True, warning_message) or (False, error_message).

    Gates:
      1. YOLO   — is there a person here?         (species-aware)
      2. dlib   — is there a usable face?          (needed for matching)
      3. Gemini — is the photo actually good?     (optional, quality only)
    """
    if not face_model.FACE_LIB_AVAILABLE:
        return False, (
            "Face validation is unavailable on the server. "
            "Please contact the administrator."
        )

    # --- Gate 1: YOLO person check ---
    person_ok, person_msg = human_detector.contains_person(image_path)
    if not person_ok:
        return False, (
            "Please upload a human image. " + person_msg + "."
        )

    # --- Gate 2: dlib face check ---
    result = face_model.encode_photo(image_path)
    if not result.ok:
        return False, (
            "Please upload a human image showing a clear, visible face. "
            + (result.message or "No face detected.")
        )

    if result.face_size < 80:
        return False, (
            "The detected face is too small to be the subject. "
            "Please upload a closer photograph."
        )

    # --- Gate 3: Gemini quality check (optional) ---
    assessment = gemini_validator.assess_photo(image_path)

    if not assessment.get("skipped"):
        if assessment.get("is_screenshot"):
            return False, (
                "This looks like a screenshot. Please upload the "
                "original photograph of the person."
            )
        if assessment.get("is_photo_of_photo_or_screen"):
            return False, (
                "This looks like a photo of a photo or screen. "
                "Please upload the original photograph."
            )
        if not assessment.get("contains_person"):
            return False, (
                "No clear person was detected in the photograph. "
                "Please upload a photo of the person."
            )
        if assessment.get("image_quality") == "poor":
            return False, (
                "The photograph is too blurry or poorly lit. "
                "Please upload a clearer photograph."
            )

    warnings = []
    if assessment.get("skipped"):
        warnings.append("Gemini quality check was skipped.")
    elif assessment.get("image_quality") == "acceptable":
        warnings.append("Photo quality is acceptable but not ideal.")
    if assessment.get("issues"):
        warnings.extend(assessment["issues"])

    return True, " | ".join(warnings)

# =========================
# DATABASE CONFIGURATION
# =========================

# DATABASE_URL (optional) overrides the MySQL settings, e.g.
# sqlite:///dfrs_test.db for quick local testing.
database_url = os.getenv("DATABASE_URL")

if not database_url:
    database_url = URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("DB_USERNAME"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        database=os.getenv("DB_NAME", "dfrs_database"),
        query={"charset": "utf8mb4"}
    )

app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


@app.errorhandler(CSRFError)
def handle_csrf_error(error):
    flash(
        "Your form expired or was invalid. Please try again.",
        "error"
    )
    return redirect(request.referrer or url_for("login"))

# =========================
# SESSION FRESHNESS / INACTIVITY
# =========================

INACTIVITY_LIMIT = timedelta(minutes=30)


@app.before_request
def enforce_session_freshness():

    # Endpoints that must never trigger a logout check.
    public_endpoints = {
        "login",
        "register",
        "logout",
        "home",
        "about",
        "services",
        "contact",
        "static",
        "session_leave",
    }

    if request.endpoint in public_endpoints:
        return

    # Logged out already — send to login.
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Check the idle time.
    last_activity = session.get("last_activity")
    last_dt = None

    if last_activity:
        try:
            last_dt = datetime.fromisoformat(last_activity)
        except (ValueError, TypeError):
            last_dt = None

    if last_dt is None or (datetime.utcnow() - last_dt) > INACTIVITY_LIMIT:
        session.clear()
        flash(
            "Your session has expired. Please log in again.",
            "error"
        )
        return redirect(url_for("login"))

    # Refresh the timestamp — user is active.
    session["last_activity"] = datetime.utcnow().isoformat()

@app.after_request
def add_no_cache_headers(response):
    """
    Prevent browsers from caching authenticated pages.

    This stops the back button (or history navigation) from
    showing a previously logged-in page after the session
    has ended. Every navigation re-requests the page from
    the server, which then hits the freshness check above.
    """

    if "user_id" in session:
        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

    return response


@app.route("/session/leave", methods=["POST"])
def session_leave():
    """
    Best-effort logout beacon.

    Called by the browser via navigator.sendBeacon when the
    page is being hidden or unloaded. Clears the session so
    the user must log in again when they return.
    """

    session.clear()
    return ("", 204)

@app.route("/uploads/persons/<path:filename>")
def uploaded_person_photo(filename):
    if "user_id" not in session:
        return redirect(url_for("login"))
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )

# =========================
# DATABASE MODELS
# =========================

class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(50), default="family_member")

class Agency(db.Model):
    __tablename__ = "agencies"

    id = db.Column(db.Integer, primary_key=True)
    agency_name = db.Column(db.String(100), nullable=False)
    agency_type = db.Column(db.String(100))

class DisasterEvent(db.Model):
    __tablename__ = "disaster_events"

    id = db.Column(db.Integer, primary_key=True)
    event_name = db.Column(db.String(100), nullable=False)
    location = db.Column(db.String(100))
    description = db.Column(db.Text)

class MissingPerson(db.Model):
    __tablename__ = 'missing_persons'

    id = db.Column(db.Integer, primary_key=True)

    full_name = db.Column(db.String(150), nullable=False)

    gender = db.Column(db.String(20))

    age = db.Column(db.Integer)

    date_of_birth = db.Column(db.Date)

    phone_number = db.Column(db.String(30))

    last_seen_location = db.Column(db.String(255))

    physical_description = db.Column(db.Text)

    clothing_description = db.Column(db.Text)

    additional_information = db.Column(db.Text)

    photo_filename = db.Column(db.String(255))

    status = db.Column(
        db.String(50),
        default='missing'
    )

    disaster_event_id = db.Column(
        db.Integer,
        db.ForeignKey('disaster_events.id'),
        nullable=True
    )

    reported_by = db.Column(
        db.Integer,
        db.ForeignKey('users.id'),
        nullable=True
    )

class MissingPersonPhoto(db.Model):
    __tablename__ = "missing_person_photos"

    id = db.Column(db.Integer, primary_key=True)

    missing_person_id = db.Column(
        db.Integer,
        db.ForeignKey("missing_persons.id"),
        nullable=False
    )

    photo_filename = db.Column(
        db.String(255),
        nullable=False
    )

    is_primary = db.Column(
        db.Boolean,
        default=False
    )

    uploaded_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

    person = db.relationship(
        "MissingPerson",
        backref=db.backref(
            "photos",
            cascade="all, delete-orphan",
            lazy="selectin"
        )
    )

class FoundPerson(db.Model):
    __tablename__ = 'found_persons'

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(150), nullable=False)
    gender = db.Column(db.String(20))
    estimated_age = db.Column(db.Integer)
    date_found = db.Column(db.Date)
    location_found = db.Column(db.String(255))
    physical_description = db.Column(db.Text)
    clothing_description = db.Column(db.Text)
    additional_information = db.Column(db.Text)
    photo_filename = db.Column(db.String(255))
    status = db.Column(db.String(50), default='unidentified')

    disaster_event_id = db.Column(
        db.Integer,
        db.ForeignKey('disaster_events.id'),
        nullable=True
    )

    registered_by = db.Column(
        db.Integer,
        db.ForeignKey('users.id'),
        nullable=True
    )

class FaceMatchRecord(db.Model):
    __tablename__ = "face_match_records"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    missing_person_id = db.Column(
        db.Integer,
        db.ForeignKey("missing_persons.id"),
        nullable=False
    )

    found_person_id = db.Column(
        db.Integer,
        db.ForeignKey("found_persons.id"),
        nullable=False
    )

    facial_distance = db.Column(
        db.Float,
        nullable=False
    )

    similarity = db.Column(
        db.Float,
        nullable=False
    )

    status = db.Column(
        db.String(50),
        default="pending_review"
    )

    reviewed_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True
    )

    review_notes = db.Column(
        db.Text,
        nullable=True
    )

    reviewed_at = db.Column(
        db.DateTime,
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

class DNARecord(db.Model):
    __tablename__ = "dna_records"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    person_type = db.Column(
        db.String(20),
        nullable=False
    )

    person_id = db.Column(
        db.Integer,
        nullable=False
    )

    sample_code = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    dna_profile = db.Column(
        db.Text,
        nullable=False
    )

    sample_source = db.Column(
        db.String(100),
        nullable=True
    )

    collection_date = db.Column(
        db.Date,
        nullable=True
    )

    laboratory_reference = db.Column(
        db.String(150),
        nullable=True
    )

    status = db.Column(
        db.String(50),
        default="active"
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

class DNAReferenceProfile(db.Model):
    """
    Anonymous STR profiles of a reference population.

    They are never matched against people. They are only used to
    estimate how common each allele is, which the likelihood-ratio
    statistics need. Loaded with import_dna_csv.py.
    """
    __tablename__ = "dna_reference_profiles"

    id = db.Column(db.Integer, primary_key=True)
    sample_id = db.Column(db.String(50), unique=True, nullable=False)
    sex = db.Column(db.String(1))
    profile = db.Column(db.Text, nullable=False)


class FaceEncoding(db.Model):
    """
    Cached face embedding for one uploaded photo, so every photo is
    processed by the face model only once.
    encoding is NULL when no usable face was found in the photo.
    """
    __tablename__ = "face_encodings"

    id = db.Column(db.Integer, primary_key=True)
    photo_filename = db.Column(db.String(255), unique=True, nullable=False)
    person_type = db.Column(db.String(20), nullable=False)
    person_id = db.Column(db.Integer, nullable=False)
    encoding = db.Column(db.LargeBinary, nullable=True)
    face_count = db.Column(db.Integer, default=0)
    message = db.Column(db.String(255))
    model_version = db.Column(db.String(50), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class DNAMatchRecord(db.Model):
    __tablename__ = "dna_match_records"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    missing_dna_id = db.Column(
        db.Integer,
        db.ForeignKey("dna_records.id"),
        nullable=False
    )

    found_dna_id = db.Column(
        db.Integer,
        db.ForeignKey("dna_records.id"),
        nullable=False
    )

    match_score = db.Column(
        db.Float,
        nullable=False
    )

    status = db.Column(
        db.String(50),
        default="pending_review"
    )

    reviewed_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True
    )

    review_notes = db.Column(
        db.Text,
        nullable=True
    )

    reviewed_at = db.Column(
        db.DateTime,
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

class ReunificationCase(db.Model):
    __tablename__ = "reunification_cases"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    missing_person_id = db.Column(
        db.Integer,
        db.ForeignKey("missing_persons.id"),
        nullable=False
    )

    found_person_id = db.Column(
        db.Integer,
        db.ForeignKey("found_persons.id"),
        nullable=False
    )

    identification_status = db.Column(
        db.String(50),
        default="pending",
        nullable=False
    )

    reunification_status = db.Column(
        db.String(50),
        default="pending",
        nullable=False
    )

    created_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False
    )

    assigned_agent = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True
    )

    notes = db.Column(
        db.Text,
        nullable=True
    )

    confirmed_at = db.Column(
        db.DateTime,
        nullable=True
    )

    reunited_at = db.Column(
        db.DateTime,
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    updated_by = db.Column(
    db.Integer,
    db.ForeignKey("users.id"),
    nullable=True
)

    __table_args__ = (
        db.UniqueConstraint(
            "missing_person_id",
            "found_person_id",
            name="unique_reunification_pair"
        ),
    )

class Notification(db.Model):
    __tablename__ = "notifications"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False
    )

    title = db.Column(
        db.String(200),
        nullable=False
    )

    message = db.Column(
        db.Text,
        nullable=False
    )

    notification_type = db.Column(
        db.String(50),
        default="general"
    )

    is_read = db.Column(
        db.Boolean,
        default=False
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

# =========================
# FACE RECOGNITION HELPERS
# =========================

def person_photo_filenames(person_type, person):
    """All photos of a person, primary photo first."""
    if person_type == "missing":
        photos = sorted(
            person.photos,
            key=lambda p: (not p.is_primary, p.id)
        )
        names = [p.photo_filename for p in photos]
        if not names and person.photo_filename:
            names = [person.photo_filename]
        return names

    return [person.photo_filename] if person.photo_filename else []


def get_photo_encoding(filename, person_type, person_id):
    """
    Return the cached FaceEncoding row for a photo, running the face
    model the first time the photo is seen.
    """
    row = FaceEncoding.query.filter_by(photo_filename=filename).first()

    if row and row.model_version == face_model.MODEL_VERSION:
        return row

    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    if not os.path.exists(path):
        return None   # do not cache: the file may be restored later

    result = face_model.encode_photo(path)

    if not face_model.FACE_LIB_AVAILABLE:
        return None

    if row is None:
        row = FaceEncoding(photo_filename=filename)
        db.session.add(row)

    row.person_type = person_type
    row.person_id = person_id
    row.encoding = (
        face_model.encoding_to_bytes(result.encoding)
        if result.ok else None
    )
    row.face_count = result.face_count
    row.message = (result.message or "")[:255]
    row.model_version = face_model.MODEL_VERSION
    row.created_at = datetime.utcnow()

    db.session.commit()
    return row


def get_person_encodings(person_type, person):
    """
    Embeddings for every usable photo of a person.

    Returns (encodings, problems) where encodings is a list of
    (photo_filename, numpy array) and problems lists photos that
    could not be used and why.
    """
    encodings = []
    problems = []

    for filename in person_photo_filenames(person_type, person):
        row = get_photo_encoding(filename, person_type, person.id)

        if row is None:
            problems.append((filename, "Photo file is missing"))
        elif row.encoding is None:
            problems.append((filename, row.message or "No face detected"))
        else:
            encodings.append(
                (filename, face_model.encoding_from_bytes(row.encoding))
            )

    return encodings, problems


def index_new_photos(person_type, person):
    """
    Encode a person's photos right after upload, so problems
    (no face found) are reported to the user immediately.
    """
    if not face_model.FACE_LIB_AVAILABLE:
        return

    try:
        _, problems = get_person_encodings(person_type, person)
    except Exception as exc:   # the report is already saved; never fail it
        app.logger.warning("Face indexing failed: %s", exc)
        db.session.rollback()
        return

    for filename, reason in problems:
        original = filename.split("_", 1)[-1]
        flash(
            f"Photo '{original}': {reason}. It will not be used for "
            "facial matching. A clear, front-facing photo works best.",
            "error"
        )


# =========================
# DNA HELPERS
# =========================

_frequency_cache = {"count": None, "freqs": None}


def get_allele_frequencies():
    """
    Allele frequencies from the reference population, recalculated
    only when the number of reference profiles changes.
    """
    count = DNAReferenceProfile.query.count()

    if _frequency_cache["count"] != count:
        profiles = [
            row.profile for row in
            DNAReferenceProfile.query.with_entities(
                DNAReferenceProfile.profile
            ).all()
        ]
        _frequency_cache["freqs"] = dna_model.build_frequencies(profiles)
        _frequency_cache["count"] = count

    return _frequency_cache["freqs"]


def analyse_dna(missing_record, found_record):
    """
    Compare two DNA records.

    Returns (analysis, score, error). analysis is a
    dna_model.DNAComparison for STR profiles, or None for records
    saved in the old marker format (compared with the legacy method).
    """
    freqs = get_allele_frequencies()

    if freqs.sample_size == 0:
        return None, None, (
            "The DNA reference population is empty. Run "
            "'python import_dna_csv.py' to load it."
        )

    try:
        analysis = dna_model.compare_profiles(
            missing_record.dna_profile,
            found_record.dna_profile,
            freqs
        )
        return analysis, analysis.match_score, None

    except dna_model.ProfileFormatError:
        score = dna_model.compare_legacy_profiles(
            missing_record.dna_profile,
            found_record.dna_profile
        )
        if score is None:
            return None, None, "The DNA profiles could not be compared."
        return None, score, None


# =========================
# WEBSITE ROUTES
# =========================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/services")
def services():
    return render_template("services.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        # Find user by email (case-insensitive)
        user = User.query.filter(
            db.func.lower(User.email) == email
        ).first() if email else None

        # Check user and password
        if user and check_password_hash(user.password, password):

            # Store user information in session
            session["user_id"] = user.id
            session.permanent = True
            session["user_name"] = user.full_name
            session["user_role"] = user.role
            session["last_activity"] = datetime.utcnow().isoformat()

            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))

        else:
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

    return render_template("login.html")

@app.route("/dashboard")
def dashboard():

    # Check whether the user is logged in
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Get the user's role
    role = session.get("user_role")

    # Send the user to the appropriate dashboard
    if role == "administrator":
        return redirect(url_for("admin_dashboard"))

    elif role == "disaster_response_agent":
        return redirect(url_for("agent_dashboard"))

    elif role == "family_member":
        return redirect(url_for("family_dashboard"))

    else:
        flash("Your account has an invalid role.", "error")
        session.clear()
        return redirect(url_for("login"))

@app.route("/admin/dashboard")
def admin_dashboard():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "administrator":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    return render_template("admin_dashboard.html")

@app.route("/admin/users")
def admin_users():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "administrator":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    users = User.query.order_by(User.id.desc()).all()

    return render_template("admin_users.html", users=users)

@app.route("/admin/agencies", methods=["GET", "POST"])
def admin_agencies():

    # Check login
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Check administrator role
    if session.get("user_role") != "administrator":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    # Register a new agency
    if request.method == "POST":

        agency_name = request.form.get("agency_name")
        agency_type = request.form.get("agency_type")

        # Check that required information was provided
        if not agency_name:
            flash("Agency name is required.", "error")
            return redirect(url_for("admin_agencies"))

        # Create agency
        new_agency = Agency(
            agency_name=agency_name,
            agency_type=agency_type
        )

        db.session.add(new_agency)
        db.session.commit()

        flash("Agency registered successfully.", "success")

        return redirect(url_for("admin_agencies"))

    # Retrieve all agencies
    agencies = Agency.query.order_by(Agency.id.desc()).all()

    return render_template(
        "admin_agencies.html",
        agencies=agencies
    )

@app.route("/admin/disasters", methods=["GET", "POST"])
def admin_disasters():

    # Check login
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Check administrator role
    if session.get("user_role") != "administrator":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    # Create a disaster event
    if request.method == "POST":

        event_name = request.form.get("event_name")
        location = request.form.get("location")
        description = request.form.get("description")

        if not event_name:
            flash("Disaster event name is required.", "error")
            return redirect(url_for("admin_disasters"))

        new_event = DisasterEvent(
            event_name=event_name,
            location=location,
            description=description
        )

        db.session.add(new_event)
        db.session.commit()

        flash("Disaster event registered successfully.", "success")

        return redirect(url_for("admin_disasters"))

    # Get all disaster events
    disasters = DisasterEvent.query.order_by(
        DisasterEvent.id.desc()
    ).all()

    return render_template(
        "admin_disasters.html",
        disasters=disasters
    )

@app.route("/report-missing", methods=["GET", "POST"])
def report_missing():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "family_member":
        flash(
            "You are not authorized to report missing persons.",
            "error"
        )
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        full_name = request.form.get("full_name")
        gender = request.form.get("gender")
        age = request.form.get("age")
        date_of_birth = request.form.get("date_of_birth")
        phone_number = request.form.get("phone_number")
        last_seen_location = request.form.get("last_seen_location")
        physical_description = request.form.get("physical_description")
        clothing_description = request.form.get("clothing_description")
        additional_information = request.form.get("additional_information")
        disaster_event_id = request.form.get("disaster_event_id")

        if not full_name:
            flash("The missing person's name is required.", "error")
            return redirect(url_for("report_missing"))

        if age:
            try:
                age = int(age)
            except ValueError:
                flash("Age must be a valid number.", "error")
                return redirect(url_for("report_missing"))
        else:
            age = None

        if date_of_birth:
            try:
                date_of_birth = datetime.strptime(
                    date_of_birth, "%Y-%m-%d"
                ).date()
            except ValueError:
                flash("Invalid date of birth.", "error")
                return redirect(url_for("report_missing"))
        else:
            date_of_birth = None

        if disaster_event_id:
            try:
                disaster_event_id = int(disaster_event_id)
            except ValueError:
                flash("Invalid disaster event.", "error")
                return redirect(url_for("report_missing"))
        else:
            disaster_event_id = None

        # =====================================================
        # Process photographs (supports multiple uploads)
        # =====================================================
        photos = request.files.getlist("photos")
        photos = [p for p in photos if p and p.filename]

        saved_filenames = []
        no_face_files = []

        if photos:

            if len(photos) > MAX_PHOTOS:
                flash(
                    f"You can upload at most {MAX_PHOTOS} photos.",
                    "error"
                )
                return redirect(url_for("report_missing"))

            os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

            def _cleanup_saved():
                for saved in saved_filenames:
                    try:
                        os.remove(
                            os.path.join(
                                app.config["UPLOAD_FOLDER"],
                                saved
                            )
                        )
                    except OSError:
                        pass

            for photo in photos:

                if not allowed_image(photo.filename):
                    flash(
                        f"Invalid image format for '{photo.filename}'. "
                        "Please upload JPG, JPEG or PNG.",
                        "error"
                    )
                    _cleanup_saved()
                    return redirect(url_for("report_missing"))

                if not validate_image_file(photo):
                    flash(
                        f"'{photo.filename}' is not a valid JPEG or PNG image.",
                        "error"
                    )
                    _cleanup_saved()
                    return redirect(url_for("report_missing"))

                filename = secure_filename(photo.filename)
                unique_filename = (
                    f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{filename}"
                )
                dest_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    unique_filename
                )
                photo.save(dest_path)

                # =====================================================
                # HUMAN PHOTO VERIFICATION (server-side, authoritative)
                # Gates: YOLO person check + dlib face check + optional Gemini quality
                # =====================================================
                is_valid, message = validate_human_photo(dest_path)

                if not is_valid:
                    try:
                        os.remove(dest_path)
                    except OSError:
                        pass
                    no_face_files.append(photo.filename)
                    continue

                if message:
                    app.logger.info(
                        "Photo %s: %s", photo.filename, message
                    )

                saved_filenames.append(unique_filename)

            if not saved_filenames:
                _cleanup_saved()
                flash(
                    "No human could be detected in the uploaded photo(s): "
                    + ", ".join(no_face_files)
                    + ". Please upload a clear photograph of a person.",
                    "error"
                )
                return redirect(url_for("report_missing"))

            if no_face_files:
                flash(
                    "Some photos were skipped because no human was detected: "
                    + ", ".join(no_face_files) + ".",
                    "error"
                )

        # =====================================================
        # Create missing person record
        # =====================================================
        new_person = MissingPerson(
            full_name=full_name,
            gender=gender,
            age=age,
            date_of_birth=date_of_birth,
            phone_number=phone_number,
            last_seen_location=last_seen_location,
            physical_description=physical_description,
            clothing_description=clothing_description,
            additional_information=additional_information,
            photo_filename=(
                saved_filenames[0] if saved_filenames else None
            ),
            status="missing",
            disaster_event_id=disaster_event_id,
            reported_by=session["user_id"]
        )

        db.session.add(new_person)
        db.session.flush()

        for index, filename in enumerate(saved_filenames):
            db.session.add(
                MissingPersonPhoto(
                    missing_person_id=new_person.id,
                    photo_filename=filename,
                    is_primary=(index == 0)
                )
            )

        db.session.commit()

        if saved_filenames:
            flash(
                f"Missing person report submitted successfully with "
                f"{len(saved_filenames)} photo(s).",
                "success"
            )
        else:
            flash(
                "Missing person report submitted successfully.",
                "success"
            )

        index_new_photos("missing", new_person)

        return redirect(url_for("report_missing"))

    disasters = DisasterEvent.query.order_by(
        DisasterEvent.id.desc()
    ).all()

    return render_template(
        "report_missing.html",
        disasters=disasters
    )

@app.route("/report-found", methods=["GET", "POST"])
def report_found():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to register found persons.",
            "error"
        )
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        full_name = request.form.get("full_name")
        gender = request.form.get("gender")
        estimated_age = request.form.get("estimated_age")
        date_found = request.form.get("date_found")
        location_found = request.form.get("location_found")
        physical_description = request.form.get("physical_description")
        clothing_description = request.form.get("clothing_description")
        additional_information = request.form.get("additional_information")
        disaster_event_id = request.form.get("disaster_event_id")

        photo = request.files.get("photo")
        photo_filename = None

        if not full_name:
            flash("The found person's name is required.", "error")
            return redirect(url_for("report_found"))

        if estimated_age:
            try:
                estimated_age = int(estimated_age)
            except ValueError:
                flash("Estimated age must be a valid number.", "error")
                return redirect(url_for("report_found"))
        else:
            estimated_age = None

        if date_found:
            try:
                date_found = datetime.strptime(
                    date_found, "%Y-%m-%d"
                ).date()
            except ValueError:
                flash("Invalid date found.", "error")
                return redirect(url_for("report_found"))
        else:
            date_found = None

        if disaster_event_id:
            try:
                disaster_event_id = int(disaster_event_id)
            except ValueError:
                flash("Invalid disaster event.", "error")
                return redirect(url_for("report_found"))
        else:
            disaster_event_id = None

        # =====================================================
        # Process photograph (single upload)
        # =====================================================
        if photo and photo.filename:

            if not allowed_image(photo.filename):
                flash(
                    "Invalid image format. Please upload JPG, JPEG or PNG.",
                    "error"
                )
                return redirect(url_for("report_found"))

            if not validate_image_file(photo):
                flash(
                    "The uploaded file is not a valid JPEG or PNG image.",
                    "error"
                )
                return redirect(url_for("report_found"))

            filename = secure_filename(photo.filename)
            unique_filename = (
                f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{filename}"
            )

            os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

            dest_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                unique_filename
            )

            photo.save(dest_path)

            # =====================================================
            # HUMAN PHOTO VERIFICATION (server-side, authoritative)
            # Gates: YOLO person check + dlib face check + optional Gemini quality
            # =====================================================
            is_valid, message = validate_human_photo(dest_path)

            if not is_valid:
                try:
                    os.remove(dest_path)
                except OSError:
                    pass
                flash(message, "error")
                return redirect(url_for("report_found"))

            if message:
                app.logger.info(
                    "Photo %s: %s", photo.filename, message
                )

            photo_filename = unique_filename

        # Create found person record
        new_person = FoundPerson(
            full_name=full_name,
            gender=gender,
            estimated_age=estimated_age,
            date_found=date_found,
            location_found=location_found,
            physical_description=physical_description,
            clothing_description=clothing_description,
            additional_information=additional_information,
            photo_filename=photo_filename,
            status="unidentified",
            disaster_event_id=disaster_event_id,
            registered_by=session["user_id"]
        )

        db.session.add(new_person)
        db.session.commit()

        flash(
            "Found person registered successfully.",
            "success"
        )

        index_new_photos("found", new_person)

        return redirect(url_for("report_found"))

    disasters = DisasterEvent.query.order_by(
        DisasterEvent.id.desc()
    ).all()

    return render_template(
        "report_found.html",
        disasters=disasters
    )
    
@app.route("/agent/found-persons")
def found_persons():

    # User must be logged in
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Only disaster response agents can access this page
    if session.get("user_role") != "disaster_response_agent":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    # Get all found persons
    persons = FoundPerson.query.order_by(
        FoundPerson.id.desc()
    ).all()

    # Get all missing persons registered by family members
    missing_persons = MissingPerson.query.order_by(
        MissingPerson.id.desc()
    ).all()

    # Build a lookup of user_id -> full_name for all reporters
    reporter_ids = {
        person.reported_by
        for person in missing_persons
        if person.reported_by
    }

    reporters = {}

    if reporter_ids:
        users = User.query.filter(
            User.id.in_(reporter_ids)
        ).all()

        reporters = {
            user.id: user.full_name
            for user in users
        }

    return render_template(
        "found_persons.html",
        persons=persons,
        missing_persons=missing_persons,
        reporters=reporters
    )

@app.route("/agent/search-persons")
def search_persons():

    # User must be logged in
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Only disaster response agents can access this page
    if session.get("user_role") != "disaster_response_agent":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    search_query = request.args.get("q", "").strip()

    missing_results = []
    found_results = []

    if search_query:

        # Search missing persons
        missing_results = MissingPerson.query.filter(
            MissingPerson.full_name.ilike(
                f"%{search_query}%"
            )
        ).order_by(
            MissingPerson.id.desc()
        ).all()

        # Search found persons
        found_results = FoundPerson.query.filter(
            FoundPerson.full_name.ilike(
                f"%{search_query}%"
            )
        ).order_by(
            FoundPerson.id.desc()
        ).all()

    return render_template(
        "search_persons.html",
        search_query=search_query,
        missing_results=missing_results,
        found_results=found_results
    )

@app.route("/agent/face-matching")
def face_matching():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    missing_persons = MissingPerson.query.filter(
        MissingPerson.photo_filename.isnot(None)
    ).order_by(
        MissingPerson.id.desc()
    ).all()

    found_persons = FoundPerson.query.filter(
        FoundPerson.photo_filename.isnot(None)
    ).order_by(
        FoundPerson.id.desc()
    ).all()

    return render_template(
        "face_matching.html",
        missing_persons=missing_persons,
        found_persons=found_persons
    )

def agent_required():
    """Return a redirect if the current user is not an agent, else None."""
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    return None


def describe_problems(label, problems):
    if not problems:
        return None
    reasons = "; ".join(sorted({reason for _, reason in problems}))
    return f"{len(problems)} photo(s) of the {label} could not be used ({reasons})."


@app.route("/agent/compare-faces", methods=["POST"])
def compare_person_faces():

    denied = agent_required()
    if denied:
        return denied

    try:
        missing_person_id = int(request.form.get("missing_person_id"))
        found_person_id = int(request.form.get("found_person_id"))
    except (TypeError, ValueError):
        flash(
            "Please select both a missing person and a found person.",
            "error"
        )
        return redirect(url_for("face_matching"))

    missing_person = db.session.get(MissingPerson, missing_person_id)
    found_person = db.session.get(FoundPerson, found_person_id)

    if not missing_person or not found_person:
        flash(
            "The selected person could not be found.",
            "error"
        )
        return redirect(url_for("face_matching"))

    if not face_model.FACE_LIB_AVAILABLE:
        flash(
            "The face recognition library is not installed on the server.",
            "error"
        )
        return redirect(url_for("face_matching"))

    # Compare every photo of the missing person with the found
    # person's photo(s); the closest pair decides the result.
    missing_encodings, missing_problems = get_person_encodings(
        "missing", missing_person
    )
    found_encodings, found_problems = get_person_encodings(
        "found", found_person
    )

    if not missing_encodings or not found_encodings:
        flash(
            "A usable face could not be detected in the photographs of "
            + ("the missing person" if not missing_encodings else "the found person")
            + ". Upload a clear, front-facing photo and try again.",
            "error"
        )
        return redirect(url_for("face_matching"))

    result = face_model.compare_encodings(
        missing_encodings,
        found_encodings
    )

    # Re-use an existing pending record for this pair instead of
    # creating a duplicate every time the agent clicks Compare.
    match_record = FaceMatchRecord.query.filter_by(
        missing_person_id=missing_person.id,
        found_person_id=found_person.id,
        status="pending_review"
    ).first()

    if match_record:
        match_record.facial_distance = result.distance
        match_record.similarity = result.similarity
    else:
        match_record = FaceMatchRecord(
            missing_person_id=missing_person.id,
            found_person_id=found_person.id,
            facial_distance=result.distance,
            similarity=result.similarity,
            status="pending_review",
            reviewed_by=None
        )
        db.session.add(match_record)

    db.session.commit()

    warnings = [
        w for w in (
            describe_problems("missing person", missing_problems),
            describe_problems("found person", found_problems),
        ) if w
    ]

    return render_template(
        "face_match_result.html",
        missing_person=missing_person,
        found_person=found_person,
        result=result,
        distance=result.distance,
        similarity=result.similarity,
        match_record=match_record,
        warnings=warnings,
        thresholds={
            "strong": face_model.STRONG_THRESHOLD,
            "probable": face_model.PROBABLE_THRESHOLD,
            "possible": face_model.POSSIBLE_THRESHOLD,
        },
    )


@app.route("/agent/face-search")
def face_search():
    """
    Automatic 1-to-many search: compare one person against everyone
    on the other list and rank the most similar faces.
    """
    denied = agent_required()
    if denied:
        return denied

    if not face_model.FACE_LIB_AVAILABLE:
        flash(
            "The face recognition library is not installed on the server.",
            "error"
        )
        return redirect(url_for("face_matching"))

    missing_person_id = request.args.get("missing_person_id", type=int)
    found_person_id = request.args.get("found_person_id", type=int)
    show_all = request.args.get("show") == "all"

    if missing_person_id:
        subject_type, candidate_type = "missing", "found"
        subject = db.session.get(MissingPerson, missing_person_id)
        candidates = FoundPerson.query.filter(
            FoundPerson.photo_filename.isnot(None)
        ).all()
    elif found_person_id:
        subject_type, candidate_type = "found", "missing"
        subject = db.session.get(FoundPerson, found_person_id)
        candidates = MissingPerson.query.filter(
            MissingPerson.photo_filename.isnot(None)
        ).all()
    else:
        flash("Select a person to search for.", "error")
        return redirect(url_for("face_matching"))

    if not subject:
        flash("The selected person could not be found.", "error")
        return redirect(url_for("face_matching"))

    subject_encodings, subject_problems = get_person_encodings(
        subject_type, subject
    )

    if not subject_encodings:
        flash(
            f"No usable face was found in the photos of {subject.full_name}. "
            "Upload a clear, front-facing photo first.",
            "error"
        )
        return redirect(url_for("face_matching"))

    ranked = []
    skipped = 0

    for candidate in candidates:
        encodings, _ = get_person_encodings(candidate_type, candidate)

        if not encodings:
            skipped += 1
            continue

        result = face_model.compare_encodings(subject_encodings, encodings)

        if show_all or result.is_match:
            ranked.append({"person": candidate, "result": result})

    ranked.sort(key=lambda item: item["result"].distance)

    return render_template(
        "face_search_results.html",
        subject=subject,
        subject_type=subject_type,
        candidate_type=candidate_type,
        subject_photo_count=len(subject_encodings),
        subject_warning=describe_problems("selected person", subject_problems),
        ranked=ranked[:25],
        total_candidates=len(candidates),
        skipped=skipped,
        show_all=show_all,
    )

@app.route("/agent/dna-records", methods=["GET", "POST"])
def dna_records():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to access DNA records.",
            "error"
        )
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        person_type = request.form.get("person_type")
        person_id = request.form.get("person_id")
        sample_code = request.form.get("sample_code")
        dna_profile = request.form.get("dna_profile")
        sample_source = request.form.get("sample_source")
        collection_date = request.form.get("collection_date")
        laboratory_reference = request.form.get(
            "laboratory_reference"
        )

        if person_type not in ["missing", "found"]:

            flash(
                "Please select a valid person type.",
                "error"
            )

            return redirect(url_for("dna_records"))

        if not person_id:

            flash(
                "Person ID is required.",
                "error"
            )

            return redirect(url_for("dna_records"))

        try:

            person_id = int(person_id)

        except ValueError:

            flash(
                "Person ID must be a valid number.",
                "error"
            )

            return redirect(url_for("dna_records"))

                # Verify that the selected person exists
        if person_type == "missing":
            person = db.session.get(MissingPerson, person_id)
        else:
            person = db.session.get(FoundPerson, person_id)

        if not person:
            flash(
                "The selected person does not exist.",
                "error"
            )
            return redirect(url_for("dna_records"))

        if not sample_code or not dna_profile:

            flash(
                "Sample code and DNA profile are required.",
                "error"
            )

            return redirect(url_for("dna_records"))

        if collection_date:

            try:

                collection_date = datetime.strptime(
                    collection_date,
                    "%Y-%m-%d"
                ).date()

            except ValueError:

                flash(
                    "Invalid collection date.",
                    "error"
                )

                return redirect(url_for("dna_records"))

        else:

            collection_date = None

        # Validate and normalise the STR profile.
        try:
            dna_profile = dna_model.parse_profile(dna_profile).to_string()
        except dna_model.ProfileFormatError as exc:
            flash(
                f"Invalid DNA profile: {exc} Use the format "
                "LOCUS:allele,allele; e.g. D8S1179:13,14; TH01:6,9.3",
                "error"
            )
            return redirect(url_for("dna_records"))

        existing_record = DNARecord.query.filter_by(
            sample_code=sample_code
        ).first()

        if existing_record:

            flash(
                "That DNA sample code already exists.",
                "error"
            )

            return redirect(url_for("dna_records"))

        new_record = DNARecord(

            person_type=person_type,

            person_id=person_id,

            sample_code=sample_code,

            dna_profile=dna_profile,

            sample_source=sample_source,

            collection_date=collection_date,

            laboratory_reference=laboratory_reference,

            status="active"

        )

        db.session.add(new_record)

        db.session.commit()

        flash(
            "DNA record registered successfully.",
            "success"
        )

        return redirect(url_for("dna_records"))

    records = DNARecord.query.order_by(
        DNARecord.id.desc()
    ).all()

    return render_template(
        "dna_records.html",
        records=records,
        loci=dna_model.LOCI,
        sample_sources=SAMPLE_SOURCES,
    )

@app.route("/agent/dna-matching")
def dna_matching():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to perform DNA matching.",
            "error"
        )
        return redirect(url_for("dashboard"))

    # Pull real people from the DB
    missing_persons = MissingPerson.query.order_by(
        MissingPerson.id.desc()
    ).all()

    found_persons = FoundPerson.query.order_by(
        FoundPerson.id.desc()
    ).all()

    # Build a lookup: person_id -> DNARecord (missing)
    missing_dna_by_person = {}
    for record in DNARecord.query.filter_by(
        person_type="missing",
        status="active"
    ).all():
        missing_dna_by_person[record.person_id] = record

    # Build a lookup: person_id -> DNARecord (found)
    found_dna_by_person = {}
    for record in DNARecord.query.filter_by(
        person_type="found",
        status="active"
    ).all():
        found_dna_by_person[record.person_id] = record

    return render_template(
        "dna_matching.html",
        missing_persons=missing_persons,
        found_persons=found_persons,
        missing_dna_by_person=missing_dna_by_person,
        found_dna_by_person=found_dna_by_person,
    )

@app.route("/agent/search-dna")
def search_dna_page():
    denied = agent_required()
    if denied:
        return denied

    return render_template(
        "search_dna.html",
        total_reference=DNAReferenceProfile.query.count(),
        total_registered=DNARecord.query.count(),
    )


@app.route("/agent/search-dna/results", methods=["GET", "POST"])
def search_dna_results():
    """
    Database search, like a DNA index system:
      - text query -> find registered records by sample code
      - STR profile -> compare it with every registered record and
        rank them by strength of evidence (identity or parent/child)
    """
    denied = agent_required()
    if denied:
        return denied

    query = (request.values.get("q") or "").strip()
    profile_text = (request.values.get("profile") or "").strip()

    code_matches = []
    ranked = []
    profile_error = None

    if query:
        code_matches = (
            DNARecord.query
            .filter(DNARecord.sample_code.ilike(f"%{query}%"))
            .order_by(DNARecord.id.desc())
            .limit(25)
            .all()
        )

    if profile_text:
        freqs = get_allele_frequencies()
        try:
            dna_model.parse_profile(profile_text)
        except dna_model.ProfileFormatError as exc:
            profile_error = str(exc)
        else:
            if freqs.sample_size == 0:
                profile_error = (
                    "The reference population is empty. Run "
                    "'python import_dna_csv.py' first."
                )
            else:
                for record in DNARecord.query.filter_by(status="active").all():
                    try:
                        analysis = dna_model.compare_profiles(
                            profile_text, record.dna_profile, freqs
                        )
                    except dna_model.ProfileFormatError:
                        continue   # old-format record
                    if analysis.hypothesis in ("identity", "parent_child", "inconclusive") \
                            and analysis.loci_compared >= dna_model.MIN_LOCI \
                            and analysis.strength != "none":
                        lr = analysis.identity_lr or analysis.kinship_lr or 0
                        ranked.append({
                            "record": record,
                            "person": person_for_dna_record(record),
                            "analysis": analysis,
                            "lr": lr,
                        })
                ranked.sort(key=lambda item: item["lr"], reverse=True)

    if not query and not profile_text:
        flash("Enter a sample code or paste a DNA profile.", "error")
        return redirect(url_for("search_dna_page"))

    return render_template(
        "search_dna_results.html",
        query=query,
        profile_text=profile_text,
        profile_error=profile_error,
        code_matches=code_matches,
        ranked=ranked[:25],
        searched_records=DNARecord.query.filter_by(status="active").count(),
    )


def person_for_dna_record(record):
    if record.person_type == "missing":
        return db.session.get(MissingPerson, record.person_id)
    return db.session.get(FoundPerson, record.person_id)


@app.route("/agent/compare-dna", methods=["POST"])
def compare_dna():

    denied = agent_required()
    if denied:
        return denied

    try:
        missing_person_id = int(request.form.get("missing_person_id"))
        found_person_id = int(request.form.get("found_person_id"))
    except (TypeError, ValueError):
        flash("Please select both a missing person and a found person.", "error")
        return redirect(url_for("dna_matching"))

    missing_person = db.session.get(MissingPerson, missing_person_id)
    found_person = db.session.get(FoundPerson, found_person_id)

    if not missing_person or not found_person:
        flash("One or both selected persons could not be found.", "error")
        return redirect(url_for("dna_matching"))

    missing_record = DNARecord.query.filter_by(
        person_type="missing",
        person_id=missing_person.id,
        status="active"
    ).first()

    found_record = DNARecord.query.filter_by(
        person_type="found",
        person_id=found_person.id,
        status="active"
    ).first()

    if not missing_record:
        flash(
            f"No active DNA record for missing person "
            f"'{missing_person.full_name}' (ID {missing_person.id}). "
            "Please register a DNA record first.",
            "error"
        )
        return redirect(url_for("dna_matching"))

    if not found_record:
        flash(
            f"No active DNA record for found person "
            f"'{found_person.full_name}' (ID {found_person.id}). "
            "Please register a DNA record first.",
            "error"
        )
        return redirect(url_for("dna_matching"))

    analysis, match_score, error = analyse_dna(missing_record, found_record)

    if error:
        flash(error, "error")
        return redirect(url_for("dna_matching"))

    # One record per pair of samples: update it if it is still
    # pending, otherwise just show the reviewed record.
    match_record = DNAMatchRecord.query.filter_by(
        missing_dna_id=missing_record.id,
        found_dna_id=found_record.id,
    ).order_by(DNAMatchRecord.id.desc()).first()

    if match_record is None:
        match_record = DNAMatchRecord(
            missing_dna_id=missing_record.id,
            found_dna_id=found_record.id,
            match_score=match_score,
            status="pending_review",
            reviewed_by=None,
        )
        db.session.add(match_record)
    elif match_record.status == "pending_review":
        match_record.match_score = match_score

    db.session.commit()

    return render_template(
        "dna_match_result.html",
        missing_record=missing_record,
        found_record=found_record,
        missing_person=missing_person,
        found_person=found_person,
        match_score=match_score,
        match_record=match_record,
        analysis=analysis,
        reference_size=get_allele_frequencies().sample_size,
    )

@app.route("/agent/identification-review/<int:missing_person_id>/<int:found_person_id>")
def identification_review(
    missing_person_id,
    found_person_id
):

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to access identification review.",
            "error"
        )
        return redirect(url_for("dashboard"))

    missing_person = db.session.get(MissingPerson,
        missing_person_id
    )

    found_person = db.session.get(FoundPerson,
        found_person_id
    )

    if not missing_person or not found_person:

        flash(
            "The selected persons could not be found.",
            "error"
        )

        return redirect(
            url_for("agent_dashboard")
        )

    face_match = FaceMatchRecord.query.filter_by(
        missing_person_id=missing_person.id,
        found_person_id=found_person.id
    ).order_by(
        FaceMatchRecord.id.desc()
    ).first()

    missing_dna = DNARecord.query.filter_by(
        person_type="missing",
        person_id=missing_person.id,
        status="active"
    ).first()

    found_dna = DNARecord.query.filter_by(
        person_type="found",
        person_id=found_person.id,
        status="active"
    ).first()

    dna_match = None

    if missing_dna and found_dna:

        dna_match = DNAMatchRecord.query.filter_by(
            missing_dna_id=missing_dna.id,
            found_dna_id=found_dna.id
        ).order_by(
            DNAMatchRecord.id.desc()
        ).first()

    return render_template(
        "identification_review.html",
        missing_person=missing_person,
        found_person=found_person,
        face_match=face_match,
        dna_match=dna_match
    )

@app.route("/agent/combined-identification")
def combined_identification():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to access combined identification.",
            "error"
        )
        return redirect(url_for("dashboard"))

    missing_persons = MissingPerson.query.order_by(
        MissingPerson.id.desc()
    ).all()

    found_persons = FoundPerson.query.order_by(
        FoundPerson.id.desc()
    ).all()

    return render_template(
        "combined_identification.html",
        missing_persons=missing_persons,
        found_persons=found_persons
    )


@app.route(
    "/agent/combined-verification",
    methods=["POST"]
)
def combined_verification():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to verify identification.",
            "error"
        )
        return redirect(url_for("dashboard"))

    missing_person_id = request.form.get(
        "missing_person_id"
    )

    found_person_id = request.form.get(
        "found_person_id"
    )

    decision = request.form.get(
        "decision"
    )

    review_notes = request.form.get(
        "review_notes"
    )

    allowed_decisions = [
        "confirmed",
        "rejected",
        "further_investigation"
    ]

    if decision not in allowed_decisions:

        flash(
            "Invalid identification decision.",
            "error"
        )

        return redirect(
            url_for(
                "identification_review",
                missing_person_id=missing_person_id,
                found_person_id=found_person_id
            )
        )

    try:

        missing_person_id = int(
            missing_person_id
        )

        found_person_id = int(
            found_person_id
        )

    except (TypeError, ValueError):

        flash(
            "Invalid person identification.",
            "error"
        )

        return redirect(
            url_for("agent_dashboard")
        )

    missing_person = db.session.get(MissingPerson,
        missing_person_id
    )

    found_person = db.session.get(FoundPerson,
        found_person_id
    )

    if not missing_person or not found_person:

        flash(
            "The selected persons could not be found.",
            "error"
        )

        return redirect(
            url_for("agent_dashboard")
        )

    # --------------------------------------------------
    # Find the facial match
    # --------------------------------------------------

    face_match = FaceMatchRecord.query.filter_by(
        missing_person_id=missing_person_id,
        found_person_id=found_person_id
    ).order_by(
        FaceMatchRecord.id.desc()
    ).first()

    # --------------------------------------------------
    # Find the DNA records
    # --------------------------------------------------

    missing_dna = DNARecord.query.filter_by(
        person_type="missing",
        person_id=missing_person_id,
        status="active"
    ).first()

    found_dna = DNARecord.query.filter_by(
        person_type="found",
        person_id=found_person_id,
        status="active"
    ).first()

    dna_match = None

    if missing_dna and found_dna:

        dna_match = DNAMatchRecord.query.filter_by(
            missing_dna_id=missing_dna.id,
            found_dna_id=found_dna.id
        ).order_by(
            DNAMatchRecord.id.desc()
        ).first()

            # Ensure at least one match record exists
    if not face_match and not dna_match:

        flash(
            "No facial or DNA match records exist for the selected persons.",
            "error"
        )

        return redirect(
            url_for(
                "identification_review",
                missing_person_id=missing_person_id,
                found_person_id=found_person_id
            )
        )

    # --------------------------------------------------
    # Update facial match
    # --------------------------------------------------

    if face_match:

        face_match.status = decision

        face_match.reviewed_by = session["user_id"]

        face_match.review_notes = review_notes

        face_match.reviewed_at = datetime.utcnow()

    # --------------------------------------------------
    # Update DNA match
    # --------------------------------------------------

    if dna_match:

        dna_match.status = decision

        dna_match.reviewed_by = session["user_id"]

        dna_match.review_notes = review_notes

        dna_match.reviewed_at = datetime.utcnow()

    # --------------------------------------------------
    # Create reunification case if confirmed
    # --------------------------------------------------

    if decision == "confirmed":

        existing_case = ReunificationCase.query.filter_by(
            missing_person_id=missing_person_id,
            found_person_id=found_person_id
        ).first()

        if existing_case:

            existing_case.identification_status = "confirmed"

            existing_case.reunification_status = "pending"

            existing_case.notes = review_notes

            existing_case.confirmed_at = datetime.utcnow()

            existing_case.assigned_agent = session["user_id"]

        else:

            new_case = ReunificationCase(

                missing_person_id=missing_person_id,

                found_person_id=found_person_id,

                identification_status="confirmed",

                reunification_status="pending",

                created_by=session["user_id"],

                assigned_agent=session["user_id"],

                notes=review_notes,

                confirmed_at=datetime.utcnow()

            )

            db.session.add(new_case)

    # --------------------------------------------------
    # Handle rejected identification
    # --------------------------------------------------

    elif decision == "rejected":

        existing_case = ReunificationCase.query.filter_by(
            missing_person_id=missing_person_id,
            found_person_id=found_person_id
        ).first()

        if existing_case:

            existing_case.identification_status = "rejected"

            existing_case.reunification_status = "closed"

            existing_case.notes = review_notes

    # --------------------------------------------------
    # Handle further investigation
    # --------------------------------------------------

    elif decision == "further_investigation":

        existing_case = ReunificationCase.query.filter_by(
            missing_person_id=missing_person_id,
            found_person_id=found_person_id
        ).first()

        if existing_case:

            existing_case.identification_status = (
                "further_investigation"
            )

            existing_case.reunification_status = (
                "verification"
            )

            existing_case.notes = review_notes

        else:

            new_case = ReunificationCase(

                missing_person_id=missing_person_id,

                found_person_id=found_person_id,

                identification_status=(
                    "further_investigation"
                ),

                reunification_status="verification",

                created_by=session["user_id"],

                assigned_agent=session["user_id"],

                notes=review_notes

            )

            db.session.add(new_case)

    db.session.commit()

    if decision == "confirmed":

        # Create a notification for the family member
        # who reported the missing person.
        if missing_person.reported_by:

            notification = Notification(
                user_id=missing_person.reported_by,
                title="Identification Confirmed",
                message=(
                    f"The identification process for "
                    f"{missing_person.full_name} has been confirmed. "
                    "Please log in to the DFRS system to view the "
                    "reunification case and further updates."
                ),
                notification_type="identification",
                is_read=False
            )

            db.session.add(notification)

        flash(
            "Identification confirmed and reunification case created.",
            "success"
        )

    elif decision == "rejected":

        flash(
            "Identification rejected successfully.",
            "success"
        )

    else:

        flash(
            "Case marked for further investigation.",
            "success"
        )

    db.session.commit()

    return redirect(
        url_for("reunification_cases")
    )

@app.route("/agent/match-verification")
def match_verification():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to access this page.",
            "error"
        )
        return redirect(url_for("dashboard"))

    matches = FaceMatchRecord.query.order_by(
        FaceMatchRecord.id.desc()
    ).all()

    return render_template(
        "match_verification.html",
        matches=matches
    )

@app.route("/agent/verify-match/<int:match_id>", methods=["GET", "POST"])
def verify_match(match_id):

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to verify matches.",
            "error"
        )
        return redirect(url_for("dashboard"))

    match = db.session.get(FaceMatchRecord, match_id)

    if not match:
        flash(
            "The selected match could not be found.",
            "error"
        )
        return redirect(url_for("match_verification"))

    # Only pending matches can be reviewed
    if match.status != "pending_review":
        flash(
            "This match has already been reviewed.",
            "error"
        )
        return redirect(url_for("match_verification"))

    if request.method == "POST":

        decision = request.form.get("decision")
        review_notes = request.form.get("review_notes")

        allowed_decisions = [
            "confirmed",
            "rejected",
            "further_investigation"
        ]

        if decision not in allowed_decisions:

            flash(
                "Invalid verification decision.",
                "error"
            )

            return redirect(
                url_for(
                    "verify_match",
                    match_id=match.id
                )
            )

        match.status = decision

        match.reviewed_by = session["user_id"]

        match.review_notes = review_notes

        match.reviewed_at = datetime.utcnow()

        db.session.commit()

        flash(
            "Match verification decision saved successfully.",
            "success"
        )

        return redirect(
            url_for("match_verification")
        )

    return render_template(
        "verify_match.html",
        match=match
    )

@app.route("/agent/reunification-cases")
def reunification_cases():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to access reunification cases.",
            "error"
        )
        return redirect(url_for("dashboard"))

    cases = ReunificationCase.query.order_by(
        ReunificationCase.id.desc()
    ).all()

    for case in cases:

        case.missing_person = db.session.get(MissingPerson,
            case.missing_person_id
        )

        case.found_person = db.session.get(FoundPerson,
            case.found_person_id
        )

    return render_template(
        "reunification_cases.html",
        cases=cases
    )

@app.route("/agent/reunification-case/<int:case_id>")
def reunification_case_detail(case_id):

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to view reunification cases.",
            "error"
        )
        return redirect(url_for("dashboard"))

    case = db.session.get(ReunificationCase, case_id)

    if not case:
        flash(
            "The reunification case could not be found.",
            "error"
        )
        return redirect(url_for("reunification_cases"))

    missing_person = db.session.get(MissingPerson,
        case.missing_person_id
    )

    found_person = db.session.get(FoundPerson,
        case.found_person_id
    )

    # Facial evidence
    face_match = FaceMatchRecord.query.filter_by(
        missing_person_id=case.missing_person_id,
        found_person_id=case.found_person_id
    ).order_by(
        FaceMatchRecord.id.desc()
    ).first()

    # DNA evidence
    missing_dna = DNARecord.query.filter_by(
        person_type="missing",
        person_id=case.missing_person_id,
        status="active"
    ).first()

    found_dna = DNARecord.query.filter_by(
        person_type="found",
        person_id=case.found_person_id,
        status="active"
    ).first()

    dna_match = None

    if missing_dna and found_dna:

        dna_match = DNAMatchRecord.query.filter_by(
            missing_dna_id=missing_dna.id,
            found_dna_id=found_dna.id
        ).order_by(
            DNAMatchRecord.id.desc()
        ).first()

    return render_template(
        "reunification_case_detail.html",
        case=case,
        missing_person=missing_person,
        found_person=found_person,
        face_match=face_match,
        dna_match=dna_match
    )

@app.route(
    "/agent/reunification-case/<int:case_id>/update",
    methods=["POST"]
)
def update_reunification_case(case_id):

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash(
            "You are not authorized to update reunification cases.",
            "error"
        )
        return redirect(url_for("dashboard"))

    case = db.session.get(ReunificationCase, case_id)

    if not case:
        flash(
            "The reunification case could not be found.",
            "error"
        )
        return redirect(url_for("reunification_cases"))

    reunification_status = request.form.get(
        "reunification_status"
    )

    notes = request.form.get(
        "notes"
    )

    allowed_statuses = [
        "pending",
        "verification",
        "approved",
        "contacting_family",
        "reunited",
        "closed"
    ]

    if reunification_status not in allowed_statuses:

        flash(
            "Invalid reunification status.",
            "error"
        )

        return redirect(
            url_for(
                "reunification_case_detail",
                case_id=case.id
            )
        )

    # Require confirmed identification before contacting the family
    # or marking the case as reunited.
    if (
        reunification_status in ["contacting_family", "reunited"]
        and case.identification_status != "confirmed"
    ):
        flash(
            "Identification must be confirmed before proceeding "
            "with family contact or reunification.",
            "error"
        )
        return redirect(
            url_for(
                "reunification_case_detail",
                case_id=case.id
            )
        )

    previous_status = case.reunification_status

    case.reunification_status = reunification_status

    case.notes = notes

    # Record the agent responsible for this update
    case.updated_by = session["user_id"]

    if reunification_status == "reunited":

        case.reunited_at = datetime.utcnow()

    else:

        case.reunited_at = None

    # Send a notification only when the reunification status changes.
    if (
        reunification_status != previous_status
        and reunification_status in [
            "contacting_family",
            "reunited",
            "closed"
        ]
    ):

        missing_person = db.session.get(MissingPerson,
            case.missing_person_id
        )

        if missing_person and missing_person.reported_by:

            status_messages = {

                "contacting_family":
                    "The DFRS team is now contacting the family "
                    "regarding the identified person.",

                "reunited":
                    "The missing and found person have been "
                    "marked as reunited.",

                "closed":
                    "The reunification case has been closed."
            }

            notification = Notification(
                user_id=missing_person.reported_by,
                title="Reunification Case Update",
                message=(
                    f"{status_messages[reunification_status]} "
                    f"Case ID: {case.id}."
                ),
                notification_type="reunification",
                is_read=False
            )

            db.session.add(notification)

    db.session.commit()
    flash(
        "Reunification case updated successfully.",
        "success"
    )

    return redirect(
        url_for(
            "reunification_case_detail",
            case_id=case.id
        )
    )

@app.route("/notifications")
def notifications():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    user_id = session["user_id"]

    user_notifications = Notification.query.filter_by(
        user_id=user_id
    ).order_by(
        Notification.created_at.desc()
    ).all()

    return render_template(
        "notifications.html",
        notifications=user_notifications
    )


@app.route(
    "/notifications/<int:notification_id>/read",
    methods=["POST"]
)
def mark_notification_read(notification_id):

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    notification = Notification.query.filter_by(
        id=notification_id,
        user_id=session["user_id"]
    ).first()

    if not notification:

        flash(
            "Notification could not be found.",
            "error"
        )

        return redirect(
            url_for("notifications")
        )

    notification.is_read = True

    db.session.commit()

    flash(
        "Notification marked as read.",
        "success"
    )

    return redirect(
        url_for("notifications")
    )
@app.route("/my-missing-reports")
def my_missing_reports():

    # Check whether the user is logged in.
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # Only family members can view their missing-person reports.
    if session.get("user_role") != "family_member":
        flash(
            "You are not authorized to access your missing-person reports.",
            "error"
        )
        return redirect(url_for("dashboard"))

    # Retrieve only reports submitted by the logged-in family member.
    reports = MissingPerson.query.filter_by(
        reported_by=session["user_id"]
    ).order_by(MissingPerson.id.desc()).all()

    return render_template(
        "my_missing_reports.html",
        reports=reports
    )

@app.route("/track-case")
def track_case():

    # 1. Ensure user is logged in
    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    # 2. Ensure user is a family member
    if session.get("user_role") != "family_member":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    # 3. Get all missing persons reported by this family member
    my_missing_persons = MissingPerson.query.filter_by(
        reported_by=session["user_id"]
    ).order_by(MissingPerson.id.desc()).all()

    # 4. Find any reunification cases linked to those missing persons
    case_data = []
    
    for person in my_missing_persons:
        # Look for a reunification case for this missing person
        case = ReunificationCase.query.filter_by(
            missing_person_id=person.id
        ).first()

        # We only care if a case actually exists (meaning identification started)
        if case:
            # Get the found person's details to show the family
            found_person = db.session.get(FoundPerson, case.found_person_id)
            
            case_data.append({
                "missing_person": person,
                "case": case,
                "found_person": found_person
            })

    return render_template(
        "track_case.html",
        case_data=case_data
    )

@app.route("/agent/dashboard")
def agent_dashboard():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "disaster_response_agent":
        flash("You are not authorized to access this page.", "error")
        return redirect(url_for("dashboard"))

    return render_template("agent_dashboard.html")

@app.route("/family-dashboard")
def family_dashboard():

    if "user_id" not in session:
        flash("Please log in first.", "error")
        return redirect(url_for("login"))

    if session.get("user_role") != "family_member":
        flash(
            "You are not authorized to access the family dashboard.",
            "error"
        )
        return redirect(url_for("dashboard"))

    unread_notifications = Notification.query.filter_by(
        user_id=session["user_id"],
        is_read=False
    ).count()

    return render_template(
        "family_dashboard.html",
        unread_notifications=unread_notifications
    )

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not full_name or not email or not password:
            flash("Full name, email and password are all required.", "error")
            return redirect(url_for("register"))

        if not EMAIL_PATTERN.match(email):
            flash("Please enter a valid email address.", "error")
            return redirect(url_for("register"))

        if len(password) < MIN_PASSWORD_LENGTH:
            flash(
                f"Password must be at least {MIN_PASSWORD_LENGTH} characters.",
                "error"
            )
            return redirect(url_for("register"))

        # Check whether the email already exists
        existing_user = User.query.filter_by(email=email).first()

        if existing_user:
            flash("An account with this email already exists.", "error")
            return redirect(url_for("register"))

        # Securely hash the password
        hashed_password = generate_password_hash(password)

        # Create the new user
        new_user = User(
            full_name=full_name,
            email=email,
            password=hashed_password,
            role="family_member"
        )

        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful. You can now log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")

# =========================
# CREATE DATABASE TABLES
# =========================

with app.app_context():
    db.create_all()


# =========================
# RUN APPLICATION
# =========================

if __name__ == "__main__":
    # FLASK_DEBUG=true in .env for development only; never in production.
    app.run(debug=env_flag("FLASK_DEBUG", False))
