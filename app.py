import base64
import numpy as np
import cv2
from flask import Flask, request, render_template, redirect, url_for, flash

from magic_card_detector import MagicCardDetector

# --- Configuration ---
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
REFERENCE_HASH_FILE = 'phash_data/9394_reference_phash.dat'

# --- Flask App Initialization ---
app = Flask(__name__)
app.secret_key = 'your secret key here'

# --- Load MagicCardDetector ONCE ---
print("Initializing Magic Card Detector...")
detector = MagicCardDetector()
try:
    detector.read_prehashed_reference_data(REFERENCE_HASH_FILE)
    print(f"Successfully loaded reference data from {REFERENCE_HASH_FILE}")
except FileNotFoundError:
    print(f"ERROR: Reference hash file '{REFERENCE_HASH_FILE}' not found!")
    # We still allow detector to initialize to show Debug steps even if recognition fails
except Exception as e:
    print(f"ERROR loading reference data: {e}")
    # detector = None # Keep detector alive for segmentation demo

# --- Helper Function ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Routes ---
@app.route('/')
def index():
    """Serves the main upload page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handles image upload, processing, and displays results."""
    if detector is None:
         flash('Detector failed to initialize completely.', 'error')
         # return redirect(url_for('index')) # proceed anyway to test

    if 'image_file' not in request.files:
        flash('No file part in the request.', 'error')
        return redirect(url_for('index'))

    file = request.files['image_file']

    if file.filename == '':
        flash('No image selected for uploading.', 'error')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        try:
            # Read image file stream into OpenCV
            filestr = file.read()
            npimg = np.frombuffer(filestr, np.uint8)
            img_cv = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

            if img_cv is None:
                 flash('Could not decode image.', 'error')
                 return redirect(url_for('index'))

            # Process the image
            # RETURNS: original_bytes, annotated_bytes, debug_snapshots, warped_card_bytes
            original_bytes, annotated_bytes, debug_snapshots, warped_card_bytes = detector.process_image_data(img_cv, file.filename)

            # Encode main images
            original_b64 = base64.b64encode(original_bytes).decode('utf-8') if original_bytes else None
            result_b64 = base64.b64encode(annotated_bytes).decode('utf-8') if annotated_bytes else None
            warped_b64 = base64.b64encode(warped_card_bytes).decode('utf-8') if warped_card_bytes else None

            # Encode Debug Snapshots
            debug_b64_list = []
            for snap in debug_snapshots:
                b64 = base64.b64encode(snap['bytes']).decode('utf-8')
                debug_b64_list.append({'title': snap['title'], 'img': b64})

            # Render the results page
            return render_template('results.html',
                                   original_image_b64=original_b64,
                                   result_image_b64=result_b64,
                                   warped_image_b64=warped_b64,
                                   debug_images=debug_b64_list)

        except Exception as e:
            print(f"An error occurred during processing: {e}")
            import traceback
            traceback.print_exc() 
            flash(f'An error occurred: {e}', 'error')
            return redirect(url_for('index'))

    else:
        flash('Allowed image types are -> png, jpg, jpeg', 'error')
        return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5001)