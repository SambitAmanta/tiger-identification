from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
from PIL import Image
import io
import torch
import timm
from torchvision import transforms
import numpy as np
import cv2
from ultralytics import YOLO
import ssl
import os
import json
# from pathlib import path
import tempfile
import requests
import io
import base64

# ---------- Configuration ----------
CLASS_NAMES = ['left', 'right']
MODEL_PATH = "weights/efficientnet_b2_best_model.pth"
IMAGE_SIZE = (260, 260)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DETECT_MODEL_PATH = "weights/best_detect_tiger_body.pt"
SEGMENT_MODEL_PATH = "weights/best_seg_tiger.pt"

# ---------- Flask App ----------
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# ---------- Classifier (EfficientNet) ----------
model = timm.create_model("efficientnet_b2", pretrained=False, num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def classify_pil(image_pil: Image.Image) -> str:
    input_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)
        label = CLASS_NAMES[predicted.item()]
    return label

# ---------- YOLO (Seg + Detect) ----------
# Load once at startup
detection_model = YOLO(DETECT_MODEL_PATH)
segmentation_model = YOLO(SEGMENT_MODEL_PATH)

# Safe segmentation: build mask from polygons if present, else from data
def build_binary_mask_from_results(r, h, w):
    masks = getattr(r, "masks", None)
    if masks is None:
        return None
    # Prefer polygon segments; they are present across variants
    xy_list = getattr(masks, "xy", None)
    if xy_list:
        # Choose the largest polygon by area
        best_idx, best_area = -1, -1.0
        for i, poly in enumerate(xy_list):
            try:
                area = cv2.contourArea(poly.astype(np.float32))
            except Exception:
                area = 0.0
            if area > best_area:
                best_area = area
                best_idx = i
        if best_idx >= 0:
            mask = np.zeros((h, w), dtype=np.uint8)
            poly = xy_list[best_idx].astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [poly], 255)
            return mask

    # Fallback to masks.data if polygons not available
    md = getattr(masks, "data", None)
    if md is None:
        return None
    # Convert to numpy safely
    try:
        md_np = md.cpu().numpy()
    except Exception:
        md_np = np.array(md)
    if md_np.ndim != 3 or md_np.shape == 0:
        return None
    # Pick largest mask by sum
    sums = md_np.reshape(md_np.shape, -1).sum(axis=1)
    idx = int(np.argmax(sums))
    m = (md_np[idx] > 0.5).astype(np.uint8) * 255
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m

def segment_tiger_cv2(image_bgr: np.ndarray):
    results = segmentation_model.predict(source=image_bgr, conf=0.7, verbose=False)
    if not results:
        return None, "no_results"
    h, w = image_bgr.shape[:2]
    for r in results:
        mask = build_binary_mask_from_results(r, h, w)
        if mask is None:
            continue
        # Apply mask; OpenCV bitwise_and accepts 1-channel mask with same HxW
        segmented = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)
        return segmented, None
    return None, "no_mask"

def detect_and_crop_torso_cv2(image_bgr: np.ndarray):
    results = detection_model.predict(source=image_bgr, conf=0.6, verbose=False)
    if not results:
        return None, "no_results"
    best_box, best_area = None, -1
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = getattr(boxes, "xyxy", None)
        cls = getattr(boxes, "cls", None)
        if xyxy is None or cls is None:
            continue
        # Ensure iterable length
        n = len(xyxy)
        for i in range(n):
            try:
                c = int(cls[i].item() if hasattr(cls[i], "item") else int(cls[i]))
            except Exception:
                continue
            if c != 0:
                continue
            coords = xyxy[i]
            # coords may be tensor or array
            try:
                x1, y1, x2, y2 = list(map(float, coords.tolist()))
            except Exception:
                x1, y1, x2, y2 = list(map(float, coords))
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area > best_area:
                best_area = area
                best_box = (x1, y1, x2, y2)
    if best_box is None:
        return None, "no_torso_box"
    x1, y1, x2, y2 = best_box
    h, w = image_bgr.shape[:2]
    m = 20
    x1, y1 = max(0, x1 - m), max(0, y1 - m)
    x2, y2 = min(w, x2 + m), min(h, y2 + m)
    if x2 <= x1 or y2 <= y1:
        return None, "invalid_box"
    return image_bgr[y1:y2, x1:x2], None

# ---------- Routes ----------
@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/predict/', methods=['POST'])
def predict_image():
    """Classification endpoint - Updated to store uploaded file"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Store the uploaded file for later use in analysis
        # Create a copy since the original file object gets consumed
        file.seek(0)  # Reset file pointer
        file_content = file.read()
        file.seek(0)  # Reset again for immediate use
        
        # Store as BytesIO object
        app.current_uploaded_file = io.BytesIO(file_content)
        app.current_uploaded_file.name = file.filename
        
        image = Image.open(io.BytesIO(file_content)).convert("RGB")
        label = classify_pil(image)
        return jsonify({"prediction": label, "filename": file.filename})
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    


@app.route('/torso/', methods=['POST'])
def torso():
    """
    Returns the cropped torso as JPEG (image/jpeg).
    Client will save it under <sorted>/<side>/extracted_torso.
    """
    try:
        if 'file' not in request.files:
            return "No file provided", 400
        
        file = request.files['file']
        if file.filename == '':
            return "No file selected", 400
        
        data = file.read()
        pil = Image.open(io.BytesIO(data)).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        segmented, seg_err = segment_tiger_cv2(bgr)
        if segmented is None:
            return f"segmentation_failed:{seg_err}", 422

        torso_img, det_err = detect_and_crop_torso_cv2(segmented)
        if torso_img is None:
            return f"torso_detection_failed:{det_err}", 422

        ok, buf = cv2.imencode(".jpg", torso_img)
        if not ok:
            return "encoding_failed", 500

        # Create a BytesIO object to return the image
        img_io = io.BytesIO(buf.tobytes())
        img_io.seek(0)
        
        return send_file(
            img_io,
            mimetype='image/jpeg',
            as_attachment=False
        )
    except Exception as e:
        return str(e), 400

@app.route('/identify/', methods=['POST'])
def identify_tiger():
    """
    Mock identification endpoint for tiger matching
    """
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Mock response - in real implementation, this would use your identification model
        mock_results = [
            {"id": 1, "name": "Tiger Alpha-001", "confidence": 95.2},
            {"id": 2, "name": "Tiger Beta-007", "confidence": 87.8},
            {"id": 3, "name": "Tiger Gamma-123", "confidence": 72.1}
        ]
        
        return jsonify({"matches": mock_results, "total_matches": len(mock_results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# Add these helper functions for image matching
def preprocess_image(image):
    """Preprocess image for feature detection"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced

def detect_features(image):
    """Detect features using AKAZE"""
    akaze = cv2.AKAZE_create()
    keypoints, descriptors = akaze.detectAndCompute(image, None)
    return keypoints, descriptors

def match_and_verify_features(kp1, desc1, kp2, desc2):
    """Match and verify features between two images"""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    if desc1 is None or desc2 is None:
        return [], None, 0

    if desc1.dtype != np.uint8:
        desc1 = desc1.astype(np.uint8)
    if desc2.dtype != np.uint8:
        desc2 = desc2.astype(np.uint8)

    matches = matcher.knnMatch(desc1, desc2, k=2)

    good_matches = []
    ratio_thresh = 0.85
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    num_inliers = 0
    matches_mask = None
    if len(good_matches) > 10:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if mask is not None:
            matches_mask = mask.ravel().tolist()
            num_inliers = int(np.sum(matches_mask))

    return good_matches, matches_mask, num_inliers

def find_torso_folders(base_path, prediction):
    """Find all torso folders based on prediction (left/right)"""
    torso_folders = []
    
    # If base_path is just a folder name, we need to search more broadly
    # This assumes the folder structure is in the current working directory or a known location
    
    # Option 1: Search in current directory
    search_paths = ['.', base_path]  # Search current dir and the provided path
    
    for search_path in search_paths:
        if not os.path.exists(search_path):
            continue
            
        for root, dirs, files in os.walk(search_path):
            # Check if any directory in the path ends with "_sorted"
            path_parts = root.split(os.sep)
            has_sorted_folder = any(part.endswith('_sorted') for part in path_parts)
            
            if has_sorted_folder:
                side_folder = os.path.join(root, prediction)
                torso_folder = os.path.join(side_folder, "extracted_torso")
                if os.path.exists(torso_folder) and os.path.isdir(torso_folder):
                    torso_folders.append(torso_folder)
    
    return torso_folders

def get_images_from_folder(folder_path):
    """Get all image files from a folder"""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = []
    
    if os.path.exists(folder_path):
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                images.append(os.path.join(folder_path, file))
    
    return images

def extract_torso_from_file(uploaded_file):
    """Extract torso from uploaded image and returns image"""
    try:
        uploaded_file.seek(0)  # Reset file pointer
        data = uploaded_file.read()
        pil = Image.open(io.BytesIO(data)).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        segmented, seg_err = segment_tiger_cv2(bgr)
        if segmented is None:
            print(f"Segmentation failed: {seg_err}")
            return None
            
        torso_img, det_err = detect_and_crop_torso_cv2(segmented)
        if torso_img is None:
            print(f"Torso detection failed: {det_err}")
            return None
        

        ok, buf = cv2.imencode(".jpg", torso_img)

        # Create a BytesIO object to return the image
        img_io = io.BytesIO(buf.tobytes())
        img_io.seek(0)

            
        return img_io
        
    except Exception as e:
        print(f"Error extracting torso: {e}")
        return None


def extract_torso_from_uploaded(uploaded_file):
    """Extract torso from uploaded file and return as cv2 image"""
    try:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            uploaded_file.seek(0)  # Reset file pointer
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name
        
        try:
            # Read the image file
            with open(temp_file_path, 'rb') as f:
                files = {'file': f}
                
                # Call your torso extraction endpoint
                extracted_torso_image = extract_torso_from_file(files) # verify=False for self-signed certs
                
                if extracted_torso_image is not None:
                    # Convert response bytes to cv2 image
                    # nparr = np.frombuffer(extracted_torso_image.content, np.uint8)
                    # img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    return extracted_torso_image
                else:
                    print(f"Torso extraction failed")
                    return None
                    
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
        
    except Exception as e:
        print(f"Error extracting torso: {e}")
        return None

@app.route('/analyse_tigers_direct/', methods=['POST'])
def analyse_tigers_direct():
    """Analyse uploaded tiger against directly uploaded torso images"""
    try:
        prediction = request.form.get('prediction')
        threshold = int(request.form.get('threshold', 8))
        total_images = int(request.form.get('total_images', 0))
        
        if total_images == 0:
            return jsonify({"error": "No images to analyze"}), 400
        
        # Get the uploaded file from session
        if not hasattr(app, 'current_uploaded_file') or not app.current_uploaded_file:
            return jsonify({"error": "No uploaded file found"}), 400
        
        # Extract torso from uploaded image
        app.current_uploaded_file.seek(0)

        torso_extracted_image = extract_torso_from_file(app.current_uploaded_file)

        file_bytes = np.asarray(bytearray(torso_extracted_image.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


        
        # Preprocess uploaded image
        uploaded_processed = preprocess_image(img)
        uploaded_kp, uploaded_desc = detect_features(uploaded_processed)
        
        results = []
        
        # Process each uploaded torso image
        for i in range(total_images):
            image_key = f'image_{i}'
            folder_key = f'folder_{i}'
            filename_key = f'filename_{i}'
            original_key = f'original_{i}'
            
            if image_key not in request.files:
                continue
                
            comparison_file = request.files[image_key]
            folder_name = request.form.get(folder_key, 'Unknown')
            filename = request.form.get(filename_key, comparison_file.filename)
            
            # Get original image if available
            original_image_data = None
            if original_key in request.files:
                original_file = request.files[original_key]
                original_file.seek(0)
                original_image_bytes = original_file.read()
                # Convert to base64 for frontend display
                import base64
                original_image_data = f"data:image/jpeg;base64,{base64.b64encode(original_image_bytes).decode('utf-8')}"
            
            try:
                # Load comparison image
                comparison_file.seek(0)

                file_bytes = np.asarray(bytearray(comparison_file.read()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                comparison_img = img
                    
                # comparison_pil = Image.open(comparison_file).convert("RGB")
                # comparison_array = np.array(comparison_pil)
                # comparison_img = cv2.cvtColor(comparison_array, cv2.COLOR_RGB2BGR)
                
                # Process comparison image
                comparison_processed = preprocess_image(comparison_img)
                comparison_kp, comparison_desc = detect_features(comparison_processed)
                
                # Match features
                verified_matches, inlier_mask, num_inliers = match_and_verify_features(
                    comparison_kp, comparison_desc, uploaded_kp, uploaded_desc
                )
                
                # Determine if it's a match
                is_match = num_inliers >= threshold
                match_status = "✅ SAME TIGER" if is_match else "❌ DIFFERENT TIGERS"
                
                result_data = {
                    "folder": folder_name.replace('_sorted', ''),
                    "image": filename,
                    "inliers": num_inliers,
                    "match": match_status,
                    "is_match": is_match
                }
                
                # Add image data if available
                if original_image_data:
                    result_data["image_data"] = original_image_data
                
                results.append(result_data)
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        # Sort results: matches first, then by inliers descending
        results.sort(key=lambda x: (x['is_match'], x['inliers']), reverse=True)
        
        return jsonify({
            "results": results,
            "total_processed": len(results),
            "matches_found": sum(1 for r in results if r['is_match']),
            "threshold": threshold
        })
        
    except Exception as e:
        print(f"Error in analyse_tigers_direct: {e}")
        return jsonify({"error": str(e)}), 500



# Add new route for tiger analysis
@app.route('/analyse_tigers/', methods=['POST'])
def analyse_tigers():
    """Analyse uploaded tiger against sorted folder structure"""
    try:
        # Get form data
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        prediction = data.get('prediction')
        folder_path = data.get('folder_path')  
        threshold = int(data.get('threshold', 8))
        
        # Get the uploaded file from session or temporary storage
        if not hasattr(app, 'current_uploaded_file') or not app.current_uploaded_file:
            return jsonify({"error": "No uploaded file found"}), 400
        
        # Extract torso from uploaded image using the direct approach
        uploaded_torso = extract_torso_from_uploaded(app.current_uploaded_file)
        if uploaded_torso is None:
            return jsonify({"error": "Failed to extract torso from uploaded image"}), 500
        
        # Preprocess uploaded image
        uploaded_processed = preprocess_image(uploaded_torso)
        uploaded_kp, uploaded_desc = detect_features(uploaded_processed)
        
        # Find all torso folders based on prediction
        torso_folders = find_torso_folders(folder_path, prediction)
        
        if not torso_folders:
            return jsonify({"error": f"No {prediction} torso folders found in selected directory"}), 404
        
        results = []
        
        # Process each torso folder
        for folder in torso_folders:
            folder_name = os.path.basename(os.path.dirname(os.path.dirname(folder)))
            torso_images = get_images_from_folder(folder)
            
            for img_path in torso_images:
                try:
                    # Load and process comparison image
                    comparison_img = cv2.imread(img_path)
                    if comparison_img is None:
                        continue
                        
                    comparison_processed = preprocess_image(comparison_img)
                    comparison_kp, comparison_desc = detect_features(comparison_processed)
                    
                    # Match features
                    verified_matches, inlier_mask, num_inliers = match_and_verify_features(
                        uploaded_kp, uploaded_desc, comparison_kp, comparison_desc
                    )
                    
                    # Determine if it's a match
                    is_match = num_inliers >= threshold
                    match_status = "✅ SAME TIGER" if is_match else "❌ DIFFERENT TIGERS"
                    
                    results.append({
                        "folder": folder_name,
                        "image": os.path.basename(img_path),
                        "image_path": img_path,
                        "inliers": num_inliers,
                        "match": match_status,
                        "is_match": is_match
                    })
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        # Sort results: matches first, then by inliers descending
        results.sort(key=lambda x: (x['is_match'], x['inliers']), reverse=True)
        
        return jsonify({
            "results": results,
            "total_processed": len(results),
            "matches_found": sum(1 for r in results if r['is_match']),
            "threshold": threshold
        })
        
    except Exception as e:
        print(f"Error in analyse_tigers: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/get_original_image/', methods=['POST'])
def get_original_image():
    """Serve original images from the uploaded folder structure"""
    try:
        data = request.get_json()
        folder_name = data.get('folder_name')
        image_name = data.get('image_name')
        
        if not folder_name or not image_name:
            return jsonify({"error": "Missing folder_name or image_name"}), 400
        
        # We need to store the folder structure information when analyzing
        # For now, we'll return the image data directly
        
        # Try to find the image in the stored folder structure
        if hasattr(app, 'folder_images') and app.folder_images:
            for img_data in app.folder_images:
                if (img_data.get('folderName') == folder_name and 
                    img_data.get('fileName') == image_name):
                    
                    # Return the image file directly
                    return send_file(
                        io.BytesIO(img_data['imageData']),
                        mimetype='image/jpeg',
                        as_attachment=False
                    )
        
        return jsonify({"error": "Image not found in stored data"}), 404
        
    except Exception as e:
        print(f"Error serving image: {e}")
        return jsonify({"error": str(e)}), 400




"""
Identity 2 tab apis
"""

def preprocess_image_for_identity2(file_storage):
    img_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image file")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return image, enhanced

def detect_features(image):
    akaze = cv2.AKAZE_create()
    keypoints, descriptors = akaze.detectAndCompute(image, None)
    return keypoints, descriptors

def mutual_match(desc1, desc2, ratio_thresh=0.85):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    good12, good21 = [], []
    matches12 = matcher.knnMatch(desc1, desc2, k=2) if desc1 is not None and desc2 is not None else []
    for m_n in matches12:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good12.append(m)
    matches21 = matcher.knnMatch(desc2, desc1, k=2) if desc2 is not None and desc1 is not None else []
    for m_n in matches21:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good21.append(m)
    mutual = [m for m in good12 if any(m.queryIdx == n.trainIdx and m.trainIdx == n.queryIdx for n in good21)]
    return mutual

def count_inliers(kp1, kp2, matches):
    if len(matches) < 4:
        return 0
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if mask is not None:
        return int(np.sum(mask.ravel())), mask.ravel().tolist()
    return 0, None



def draw_verified_matches(img1, kp1, img2, kp2, matches, matches_mask):
    inlier_matches = [m for m, keep in zip(matches, matches_mask) if keep]
    matched_img = cv2.drawMatches(img1, kp1, img2, kp2,
                                  inlier_matches, None,
                                  matchColor=(0, 255, 0),
                                  singlePointColor=None,
                                  flags=2)
    return matched_img

@app.route("/identity2", methods=["POST"])
def identity2_api():
    threshold = int(request.form.get("threshold", 15))
    ref_file = request.files.get("reference")
    gallery_files = request.files.getlist("gallery")
    if not ref_file or not gallery_files:
        return jsonify({"error": "Reference and at least one gallery image required"}), 400

    try:
        ref_img, ref_pre = preprocess_image_for_identity2(ref_file)
        kp_ref, desc_ref = detect_features(ref_pre)

        # print(f"\nReference image: {ref_img} — {len(kp_ref)} features found.")
        # print(f"Gallery size: {len(gallery_paths)} images.")

        results = []
        for g_file in gallery_files:
            g_img, g_pre = preprocess_image_for_identity2(g_file)
            kp_g, desc_g = detect_features(g_pre)
            matches = mutual_match(desc_ref, desc_g)
            inliers, mask = count_inliers(kp_ref, kp_g, matches) if matches else 0
            is_same = inliers > threshold
            matched_img = draw_verified_matches(ref_img, kp_ref, g_img, kp_g, matches, mask)
            
            _, buffer = cv2.imencode('.png', matched_img)
            img_bytes = buffer.tobytes()
            img_b64 = base64.b64encode(img_bytes).decode('utf-8')

            results.append({
                "gallery_name": g_file.filename,
                "features": len(kp_g),
                "inliers": inliers,
                "match": "SAME TIGER" if is_same else "DIFFERENT TIGER",
                "match_image_b64": img_b64,
                "is_same": is_same,
            })
        return jsonify({"results": results, "threshold": threshold})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


#------------------------
# api route for facing direction detection
@app.route("/detectFacing/", methods=['POST'])
def facing_detect():
    """Facing Detection Endpoint"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Store the uploaded file for later use in analysis
        # Create a copy since the original file object gets consumed
        file.seek(0)  # Reset file pointer
        file_content = file.read()
        file.seek(0)  # Reset again for immediate use
        
        # Store as BytesIO object
        app.current_uploaded_file = io.BytesIO(file_content)
        app.current_uploaded_file.name = file.filename
        
        image = Image.open(io.BytesIO(file_content)).convert("RGB")
        label = classify_pil(image)
        return jsonify({"prediction": label, "filename": file.filename})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# api route for facing direction detection
@app.route("/torsoExtract/", methods=['POST'])
def extract_torso():
    """
    Returns the cropped torso as JPEG (image/jpeg).
    """
    try:
        if 'file' not in request.files:
            return "No file provided", 400
        
        file = request.files['file']
        if file.filename == '':
            return "No file selected", 400
        
        data = file.read()
        pil = Image.open(io.BytesIO(data)).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        segmented, seg_err = segment_tiger_cv2(bgr)
        if segmented is None:
            return f"segmentation_failed:{seg_err}", 422

        torso_img, det_err = detect_and_crop_torso_cv2(segmented)
        if torso_img is None:
            return f"torso_detection_failed:{det_err}", 422

        ok, buf = cv2.imencode(".jpg", torso_img)
        if not ok:
            return "encoding_failed", 500

        # Create a BytesIO object to return the image
        img_io = io.BytesIO(buf.tobytes())
        img_io.seek(0)
        
        return send_file(
            img_io,
            mimetype='image/jpeg',
            as_attachment=False
        )
    except Exception as e:
        return str(e), 400

if __name__ == '__main__':
    # SSL context
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile='cert.pem', keyfile='key.pem')
    
    # Run Flask app with SSL
    app.run(
        host='0.0.0.0',
        port=8080,
        debug=True,
        ssl_context=context
    )
