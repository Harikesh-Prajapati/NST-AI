

import os
import uuid
import torch

from pathlib import Path
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory
)

from flask_wtf import FlaskForm
from flask_bootstrap import Bootstrap
from werkzeug.utils import secure_filename

from wtforms import FileField, SubmitField, FloatField, HiddenField
from wtforms.validators import InputRequired, NumberRange

from PIL import Image
from torchvision import transforms

# Import AdaIN models and utility functions
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VGG_PATH = os.path.join(BASE_DIR, "vgg_normalised.pth")
DECODER_PATH = os.path.join(BASE_DIR, "decoder.pth")

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "static", "uploads"
)

EXAMPLES_FOLDER = os.path.join(
    BASE_DIR, "examples"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==================================================
# 2. FLASK CONFIGURATION
# ==================================================

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY", "change-this-secret-key"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

app.config["ALLOWED_EXTENSIONS"] = {
    "png", "jpg", "jpeg"
}

Bootstrap(app)


# ==================================================
# 3. LOAD PRE-TRAINED MODELS
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if not os.path.isfile(VGG_PATH):
    raise FileNotFoundError(
        f"VGG model missing: {VGG_PATH}"
    )

if not os.path.isfile(DECODER_PATH):
    raise FileNotFoundError(
        f"Decoder model missing: {DECODER_PATH}"
    )

print("Loading VGG Encoder...")

encoder = VGGEncoder(VGG_PATH).to(device)

print("Loading Decoder...")

decoder = Decoder().to(device)

decoder.load_state_dict(
    torch.load(
        DECODER_PATH,
        map_location=device
    )
)

encoder.eval()
decoder.eval()

print("Both models loaded successfully!")
print("Running on:", device)


# ==================================================
# 4. UPLOAD FORM
# ==================================================

class UploadForm(FlaskForm):

    content = FileField("Content Image")

    style = FileField("Style Image")

    content_path = HiddenField()

    style_path = HiddenField()

    alpha = FloatField(
        "Alpha",
        default=1.0,
        validators=[
            InputRequired(),
            NumberRange(min=0, max=1)
        ]
    )

    submit = SubmitField("Transfer Style")


# ==================================================
# 5. CHECK ALLOWED IMAGE FILES
# ==================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in app.config["ALLOWED_EXTENSIONS"]
    )


# ==================================================
# 6. STYLE TRANSFER FUNCTION
# ==================================================

def style_transfer(
    content_image,
    style_image,
    encoder,
    decoder,
    alpha,
    device
):

    image_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])

    content_tensor = image_transform(
        content_image
    ).unsqueeze(0).to(device)

    style_tensor = image_transform(
        style_image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        content_features = encoder(
            content_tensor,
            is_test=True
        )

        style_features = encoder(
            style_tensor,
            is_test=True
        )

        # Apply Adaptive Instance Normalization
        stylized_features = adaptive_instance_normalization(
            content_features,
            style_features
        )

        # Adjust style strength
        stylized_features = (
            alpha * stylized_features
            + (1 - alpha) * content_features
        )

        # Decode stylized features
        stylized_image = decoder(stylized_features)

    return stylized_image


# ==================================================
# 7. SAVE GENERATED IMAGE
# ==================================================

def save_image(image, path):

    image = image.detach().cpu().clone()

    image = image.squeeze(0)

    image = image.clamp(0, 1)

    image = transforms.ToPILImage()(image)

    image.save(path)


# ==================================================
# 8. HOME PAGE AND IMAGE UPLOAD
# ==================================================

@app.route("/", methods=["GET", "POST"])
def index():

    form = UploadForm()

    result_image = None

    content_filename = None

    style_filename = None

    error = None

    if form.validate_on_submit():

        try:

            # --------------------------------------
            # Content image upload
            # --------------------------------------

            if form.content.data and form.content.data.filename:

                if not allowed_file(form.content.data.filename):
                    raise ValueError(
                        "Invalid content image format."
                    )

                content_filename = (
                    uuid.uuid4().hex[:8]
                    + "_"
                    + secure_filename(
                        form.content.data.filename
                    )
                )

                content_path = os.path.join(
                    UPLOAD_FOLDER,
                    content_filename
                )

                form.content.data.save(content_path)

            else:

                content_filename = secure_filename(
                    form.content_path.data or ""
                )

            # --------------------------------------
            # Style image upload
            # --------------------------------------

            if form.style.data and form.style.data.filename:

                if not allowed_file(form.style.data.filename):
                    raise ValueError(
                        "Invalid style image format."
                    )

                style_filename = (
                    uuid.uuid4().hex[:8]
                    + "_"
                    + secure_filename(
                        form.style.data.filename
                    )
                )

                style_path = os.path.join(
                    UPLOAD_FOLDER,
                    style_filename
                )

                form.style.data.save(style_path)

            else:

                style_filename = secure_filename(
                    form.style_path.data or ""
                )

            # --------------------------------------
            # Validate uploaded images
            # --------------------------------------

            if not content_filename or not style_filename:
                raise ValueError(
                    "Please upload both content and style images."
                )

            content_path = os.path.join(
                UPLOAD_FOLDER,
                content_filename
            )

            style_path = os.path.join(
                UPLOAD_FOLDER,
                style_filename
            )

            if not os.path.isfile(content_path):
                raise FileNotFoundError(
                    "Content image not found."
                )

            if not os.path.isfile(style_path):
                raise FileNotFoundError(
                    "Style image not found."
                )

            # --------------------------------------
            # Open uploaded images
            # --------------------------------------

            content_image = Image.open(
                content_path
            ).convert("RGB")

            style_image = Image.open(
                style_path
            ).convert("RGB")

            alpha = float(form.alpha.data)

            # --------------------------------------
            # Generate stylized image
            # --------------------------------------

            stylized_image = style_transfer(
                content_image,
                style_image,
                encoder,
                decoder,
                alpha,
                device
            )

            # --------------------------------------
            # Save result
            # --------------------------------------

            result_filename = (
                "stylized_"
                + uuid.uuid4().hex[:8]
                + ".png"
            )

            result_path = os.path.join(
                UPLOAD_FOLDER,
                result_filename
            )

            save_image(
                stylized_image,
                result_path
            )

            result_image = result_filename

        except Exception as e:

            error = str(e)

    elif request.method == "POST":

        error = "Please check your uploaded images and alpha value."

    # ------------------------------------------
    # Render HTML page
    # ------------------------------------------

    return render_template(
        "index.html",
        form=form,
        result_image=result_image,
        content_image=content_filename,
        style_image=style_filename,
        error=error
    )


# ==================================================
# 9. SERVE UPLOADED IMAGES
# ==================================================

@app.route("/uploads/<filename>")
def send_image(filename):

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


# ==================================================
# 10. SERVE EXAMPLE IMAGES
# ==================================================

@app.route("/examples/<path:filename>")
def send_example(filename):

    return send_from_directory(
        EXAMPLES_FOLDER,
        filename
    )


# ==================================================
# 11. RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
