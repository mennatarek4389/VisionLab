#  lab 4
import cv2
import numpy as np
from skimage.transform import rescale, resize


def crop_image(image_path, y1=50, y2=100, x1=200, x2=300):
  img = cv2.imread(image_path)
  img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  return img[y1:y2, x1:x2]


def resize_image(image_path, row_div=5, col_div=6):
  img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
  rows, columns = img.shape
  return resize(img, (rows // row_div, columns // col_div))


def rescale_image(image_path, scale_factor=0.5):
  img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
  return rescale(img, scale_factor)


def quantize_image(image_path, bits=4):
  image = cv2.imread(image_path)
  image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  bins = np.linspace(0, image.max(), 2**bits)
  image_digitization = np.digitize(image, bins)
  image_digitization = np.vectorize(bins.tolist().__getitem__)(
      image_digitization - 1
  ).astype(int)
  return image_digitization

 #lab 6

import cv2
import numpy as np


def _validate_bgr_image(image_bgr):
    """Check that the input is a valid 3-channel BGR image."""
    if image_bgr is None:
        raise ValueError("No image was loaded. Please choose an image first.")

    if not isinstance(image_bgr, np.ndarray):
        raise TypeError("The image must be a NumPy array.")

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("The image must have 3 color channels (BGR).")

    if image_bgr.size == 0:
        raise ValueError("The selected image is empty.")

    return image_bgr


def bgr_to_cmy(image_bgr):
    """
    Convert a BGR image to CMY using the instructor's formula.

    Returns:
        cmy_image: uint8 image with C, M, Y channels.
    """
    image_bgr = _validate_bgr_image(image_bgr)

    # Normalize pixel values from 0-255 to 0-1.
    image = image_bgr.astype(np.float32) / 255.0

    # OpenCV channel order is B, G, R.
    B, G, R = cv2.split(image)

    # Instructor's CMY equations.
    C = 1 - R
    M = 1 - G
    Y = 1 - B

    cmy_image = cv2.merge([C, M, Y])
    cmy_image = np.clip(cmy_image * 255, 0, 255).astype(np.uint8)

    return cmy_image


def bgr_to_cmyk(image_bgr):
    """
    Convert a BGR image to CMYK using the instructor's formula.

    Returns:
        cmyk_image: uint8 array with C, M, Y, K channels.
    """
    image_bgr = _validate_bgr_image(image_bgr)

    # Convert BGR to RGB, as in the instructor's code.
    rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_image = rgb_image.astype(np.float32) / 255.0

    r, g, b = cv2.split(rgb_image)

    # Instructor's CMYK equations.
    k = 1 - np.maximum(np.maximum(r, g), b)

    c = (1 - r - k) / (1 - k + 1e-10)
    m = (1 - g - k) / (1 - k + 1e-10)
    y = (1 - b - k) / (1 - k + 1e-10)

    cmyk_image = cv2.merge([c, m, y, k])
    cmyk_image = np.clip(cmyk_image * 255, 0, 255).astype(np.uint8)

    return cmyk_image


def bgr_to_hsv(image_bgr):
    """
    Convert a BGR image to HSV.

    Returns:
        hsv_image: HSV data (H, S, V).
    """
    image_bgr = _validate_bgr_image(image_bgr)
    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return hsv_image


def hsv_to_display_rgb(hsv_image):
    """
    Convert HSV data to RGB only for displaying it in a GUI or Matplotlib.
    This does not change the HSV conversion result.
    """
    if hsv_image is None or not isinstance(hsv_image, np.ndarray):
        raise ValueError("No HSV image was provided.")

    return cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)


def process_section6(image_bgr):
    """
    Run all Section 6 operations.

    Returns a dictionary that the main team application can use:
      results["CMY"]          -> 3-channel CMY data
      results["CMYK"]         -> 4-channel CMYK data
      results["HSV"]          -> HSV data
      results["HSV_display"]  -> RGB preview of the HSV result
    """
    image_bgr = _validate_bgr_image(image_bgr)

    cmy_image = bgr_to_cmy(image_bgr)
    cmyk_image = bgr_to_cmyk(image_bgr)
    hsv_image = bgr_to_hsv(image_bgr)

    return {
        "CMY": cmy_image,
        "CMYK": cmyk_image,
        "HSV": hsv_image,
        "HSV_display": hsv_to_display_rgb(hsv_image),
    }


# Example of how to connect this file to the team's main program:
#
# import cv2
# from section6 import bgr_to_cmy, bgr_to_cmyk, bgr_to_hsv
#
# image = cv2.imread("your_image.jpg")
# cmy_result = bgr_to_cmy(image)
# cmyk_result = bgr_to_cmyk(image)
# hsv_result = bgr_to_hsv(image)
#
# The CMYK result has 4 channels (C, M, Y, K).
# To show its channels separately, display each channel as a grayscale image.

# lab 7
import cv2
import numpy as np
import scipy.fftpack


def dct_2d(arr):
  dct = scipy.fftpack.dct(arr, axis=0, norm="ortho")
  return scipy.fftpack.dct(dct, axis=1, norm="ortho")


def idct_2d(arr):
  idct = scipy.fftpack.idct(arr, axis=0, norm="ortho")
  return scipy.fftpack.idct(idct, axis=1, norm="ortho")


def compress_section7(image_path):
  img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
  img_size = img.shape

  dct_result = np.zeros(img_size)
  for i in range(0, img_size[0], 8):
    for j in range(0, img_size[1], 8):
      dct_result[i : (i + 8), j : (j + 8)] = dct_2d(
          img[i : (i + 8), j : (j + 8)]
      )

  dct_max = np.max(dct_result)
  thresh = 0.012
  dct_thresh = dct_result * (np.abs(dct_result) > thresh * dct_max)

  img_dict = np.zeros(img_size)
  for i in range(0, img_size[0], 8):
    for j in range(0, img_size[1], 8):
      img_dict[i : (i + 8), j : (j + 8)] = idct_2d(
          dct_thresh[i : (i + 8), j : (j + 8)]
      )

  return np.clip(img_dict, 0, 255).astype(np.uint8)

import base64
import os
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
LAST_UPLOADED_IMAGE = None

app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")


def _fit_to_block8(img):
    h, w = img.shape[:2]
    new_h = (h // 8) * 8
    new_w = (w // 8) * 8
    if new_h == 0 or new_w == 0:
        return cv2.resize(img, (8, 8))
    return img[:new_h, :new_w]


def compress_section7_safe(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read uploaded image.")

    img = _fit_to_block8(img)
    img_size = img.shape

    dct_result = np.zeros(img_size, dtype=np.float64)
    for i in range(0, img_size[0], 8):
        for j in range(0, img_size[1], 8):
            dct_result[i : (i + 8), j : (j + 8)] = dct_2d(
                img[i : (i + 8), j : (j + 8)].astype(np.float64)
            )

    dct_max = np.max(dct_result)
    thresh = 0.012
    dct_thresh = dct_result * (np.abs(dct_result) > thresh * dct_max)

    img_dct = np.zeros(img_size, dtype=np.float64)
    for i in range(0, img_size[0], 8):
        for j in range(0, img_size[1], 8):
            img_dct[i : (i + 8), j : (j + 8)] = idct_2d(
                dct_thresh[i : (i + 8), j : (j + 8)]
            )

    return np.clip(img_dct, 0, 255).astype(np.uint8)


def _img_to_data_url(img_array):
    success, buffer = cv2.imencode(".png", img_array)
    if not success:
        raise ValueError("Failed to encode output image.")
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "main.html")


@app.route("/api/upload", methods=["POST"])
def api_upload():
    global LAST_UPLOADED_IMAGE
    file = request.files.get("image") or request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"error": "No image file provided."}), 400

    safe_name = os.path.basename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(save_path)
    LAST_UPLOADED_IMAGE = save_path

    return jsonify({"message": "Image uploaded successfully.", "filename": safe_name})


@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "")
    image_path = data.get("image_path") or LAST_UPLOADED_IMAGE

    if not image_path or not os.path.exists(image_path):
        return jsonify({"error": "Please upload an image first."}), 400

    if action in ("dctCompress", "compress7"):
        try:
            compressed = compress_section7_safe(image_path)
            return jsonify({
                "message": "2D DCT compression completed.",
                "results": [
                    {
                        "title": "2D DCT Compressed Image (8x8)",
                        "image": _img_to_data_url(compressed),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    elif action in ("original", "preview", "showOriginal"):
             try:
                 img = cv2.imread(image_path)
                 if img is None:
                    return jsonify({"error": "Failed to read uploaded image."}), 400
                 return jsonify({
                "message": "Original image loaded.",
                "results": [
                    {
                        "title": "Original Image",
                        "image": _img_to_data_url(img),
                    }
                ],
            })
             except Exception as e:
                return jsonify({"error": str(e)}), 500
    elif action == "crop":
        try:
            cropped = crop_image(image_path)
            cropped_bgr = cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
            return jsonify({
                "message": "Image cropped successfully.",
                "results": [
                    {
                        "title": "Cropped Image",
                        "image": _img_to_data_url(cropped_bgr),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif action == "resize":
        try:
            resized = resize_image(image_path)
            if resized.dtype != np.uint8:
                resized_u8 = np.clip(resized * 255, 0, 255).astype(np.uint8)
            else:
                resized_u8 = resized
            return jsonify({
                "message": "Image resized successfully.",
                "results": [
                    {
                        "title": "Resized Image",
                        "image": _img_to_data_url(resized_u8),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif action == "rescale":
        try:
            rescaled = rescale_image(image_path)
            if rescaled.dtype != np.uint8:
                rescaled_u8 = np.clip(rescaled * 255, 0, 255).astype(np.uint8)
            else:
                rescaled_u8 = rescaled
            return jsonify({
                "message": "Image rescaled successfully.",
                "results": [
                    {
                        "title": "Rescaled Image",
                        "image": _img_to_data_url(rescaled_u8),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif action == "quantize":
        try:
            quantized = quantize_image(image_path)
            quantized_bgr = cv2.cvtColor(quantized.astype(np.uint8), cv2.COLOR_RGB2BGR)
            return jsonify({
                "message": "Image quantized successfully.",
                "results": [
                    {
                        "title": "Quantized Image (4-bit)",
                        "image": _img_to_data_url(quantized_bgr),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    elif action == "cmy":
        try:
            image = cv2.imread(image_path)
            if image is None:
                return jsonify({"error": "Failed to read image."}), 400
            image_norm = image / 255.0
            B, G, R = cv2.split(image_norm)
            C = 1.0 - R
            M = 1.0 - G
            Y = 1.0 - B
            cmy_image = cv2.merge([C, M, Y])
            cmy_u8 = np.clip(cmy_image * 255.0, 0, 255).astype(np.uint8)
            cmy_bgr = cv2.cvtColor(cmy_u8, cv2.COLOR_RGB2BGR)
            return jsonify({
                "message": "Converted image to CMY successfully.",
                "results": [
                    {
                        "title": "CMY Color Model",
                        "image": _img_to_data_url(cmy_bgr),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif action == "cmyk":
        try:
            bgr_image = cv2.imread(image_path)
            if bgr_image is None:
                return jsonify({"error": "Failed to read image."}), 400
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB) / 255.0
            r, g, b = cv2.split(rgb_image)
            k = 1.0 - np.maximum(np.maximum(r, g), b)
            denom = 1.0 - k + 1e-10
            c = (1.0 - r - k) / denom
            m = (1.0 - g - k) / denom
            y = (1.0 - b - k) / denom
            rgb_from_cmyk = np.dstack([
                (1.0 - c) * (1.0 - k),
                (1.0 - m) * (1.0 - k),
                (1.0 - y) * (1.0 - k),
            ])
            cmyk_vis_u8 = np.clip(rgb_from_cmyk * 255.0, 0, 255).astype(np.uint8)
            cmyk_vis_bgr = cv2.cvtColor(cmyk_vis_u8, cv2.COLOR_RGB2BGR)
            return jsonify({
                "message": "Converted image to CMYK successfully.",
                "results": [
                    {
                        "title": "CMYK Color Model",
                        "image": _img_to_data_url(cmyk_vis_bgr),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif action == "hsv":
        try:
            image = cv2.imread(image_path)
            if image is None:
                return jsonify({"error": "Failed to read image."}), 400
            hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            return jsonify({
                "message": "Converted image to HSV successfully.",
                "results": [
                    {
                        "title": "HSV Color Model",
                        "image": _img_to_data_url(hsv_image),
                    }
                ],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"error": f"Action '{action}' is not supported yet."}), 400

    
if __name__ == "__main__":
    app.run(debug=True)