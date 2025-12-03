import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

def preprocess_for_stripes(img):
    """
    Preprocess image to enhance stripe patterns for better feature detection.
    Handles both scale variations and lighting differences.
    """
    # Stage 1: Normalize lighting variations using adaptive histogram equalization
    # This makes the algorithm robust to brightness/contrast differences
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)
    
    # Stage 2: Additional global histogram equalization for extreme lighting differences
    # Stretches the intensity range to use full 0-255 spectrum
    equalized = cv2.equalizeHist(enhanced)
    
    # Stage 3: Blend CLAHE and global equalization for best results
    # 70% CLAHE (local) + 30% global equalization
    blended = cv2.addWeighted(enhanced, 0.7, equalized, 0.3, 0)
    
    # Stage 4: Light denoising while preserving stripe edges
    denoised = cv2.fastNlMeansDenoising(blended, None, h=7, templateWindowSize=7, searchWindowSize=21)
    
    return denoised

def create_valid_region_mask(img):
    """
    Creates a mask to identify valid regions with visible stripe patterns.
    Excludes overexposed/washed-out areas where no features can be detected.
    """
    # Detect overexposed regions (bright, washed-out areas)
    # These areas have lost stripe information
    overexposed_threshold = 240  # Pixels brighter than this are likely overexposed
    _, overexposed_mask = cv2.threshold(img, overexposed_threshold, 255, cv2.THRESH_BINARY)
    
    # Detect underexposed regions (too dark)
    underexposed_threshold = 15
    _, underexposed_mask = cv2.threshold(img, underexposed_threshold, 255, cv2.THRESH_BINARY_INV)
    
    # Combine: valid regions are NOT overexposed AND NOT underexposed
    invalid_mask = cv2.bitwise_or(overexposed_mask, underexposed_mask)
    valid_mask = cv2.bitwise_not(invalid_mask)
    
    # Morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_CLOSE, kernel)
    valid_mask = cv2.morphologyEx(valid_mask, cv2.MORPH_OPEN, kernel)
    
    # Calculate valid region percentage
    valid_percentage = (np.sum(valid_mask > 0) / valid_mask.size) * 100
    
    return valid_mask, valid_percentage

def rate_match_confidence(inlier_count, total_matches, inlier_ratio):
    """
    Calculates a confidence score based on geometrically verified matches.
    Ultra-permissive thresholds for extreme scale/zoom/lighting variations.
    """
    score = 0
    verdict = "NO MATCH"
    color = (255, 0, 0) # Red by default

    # Primary quality gate: inlier ratio (geometric consistency)
    # Lowered to 8% for extreme zoom/crop/lighting variations in real-world scenarios
    # As long as matches are geometrically consistent, accept them
    if inlier_ratio < 0.08:
        score = 0
        verdict = "REJECTED (Insufficient geometric consistency)"
        color = (255, 0, 0) # Red
        return round(score, 2), verdict, color

    # Secondary check: need minimum absolute evidence
    if inlier_count < 4:
        score = 0
        verdict = "REJECTED (Too few matches)"
        color = (255, 0, 0) # Red
        return round(score, 2), verdict, color

    # Adaptive scoring based on both count and ratio
    # Bonus points for high inlier ratio (quality over quantity)
    ratio_bonus = min(35, (inlier_ratio - 0.08) * 150)
    
    if inlier_count < 8:
        score = (inlier_count / 8) * 35 + ratio_bonus
        verdict = "Low Confidence (Limited Evidence)"
        color = (255, 165, 0) # Orange
    elif 8 <= inlier_count < 18:
        score = 35 + ((inlier_count - 8) / 10) * 25 + ratio_bonus
        verdict = "Medium Confidence (Probable Match)"
        color = (255, 255, 0) # Yellow
    elif 18 <= inlier_count < 40:
        score = 60 + ((inlier_count - 18) / 22) * 25 + ratio_bonus
        verdict = "High Confidence (Likely Match)"
        color = (0, 255, 255) # Cyan
    else:
        score = 85 + min(15, (inlier_count - 40) / 10) + ratio_bonus
        verdict = "VERY HIGH CONFIDENCE (DEFINITE MATCH)"
        color = (0, 255, 0) # Green

    score = min(100, round(score, 2))
    return score, verdict, color

def match_stripe_patterns(ref_path, target_path, show_visualization=True):
    
    # 1. Load Images in Grayscale
    img1_orig = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE) # Reference
    img2_orig = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE) # Target
    
    if img1_orig is None or img2_orig is None:
        print("Error loading images.")
        return None, None, None, None

    # 2. Create masks for valid regions (exclude overexposed/washed-out areas)
    print("Creating valid region masks (excluding washed-out areas)...")
    mask1, valid_pct1 = create_valid_region_mask(img1_orig)
    mask2, valid_pct2 = create_valid_region_mask(img2_orig)
    
    print(f"Reference valid region: {valid_pct1:.1f}%")
    print(f"Target valid region: {valid_pct2:.1f}%")
    
    # 3. Preprocess to enhance stripe patterns and normalize lighting
    print("Preprocessing images to enhance stripe visibility and normalize lighting...")
    img1 = preprocess_for_stripes(img1_orig)
    img2 = preprocess_for_stripes(img2_orig)

    # 4. SIFT Feature Detection with maximum sensitivity for stripes
    # ONLY in valid regions (using masks to exclude washed-out areas)
    # Optimized for detecting features on linear stripe patterns across scales
    sift = cv2.SIFT_create(
        nfeatures=0,           # No limit on features
        contrastThreshold=0.01, # Maximum sensitivity for any stripe edge
        edgeThreshold=20,      # Very high to strongly accept edge features (stripes!)
        sigma=2.0              # Larger sigma for maximum scale invariance
    )
    
    # Use masks to detect features ONLY in valid regions
    kp1, des1 = sift.detectAndCompute(img1, mask=mask1)
    kp2, des2 = sift.detectAndCompute(img2, mask=mask2)

    if des1 is None or des2 is None:
        print("Error: Not enough features found in one of the images.")
        return None, None, None, None

    print(f"Detected {len(kp1)} features in reference (in valid regions)")
    print(f"Detected {len(kp2)} features in target (in valid regions)")

    # 4. Feature Matching with BFMatcher for more accurate results
    # Using BFMatcher instead of FLANN for better accuracy on stripe patterns
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    # 5. Lowe's Ratio Test - Very permissive for extreme scale variations
    good_matches = []
    for pair in matches:
        if len(pair) == 2:  # Need 2 matches for ratio test
            m, n = pair
            if m.distance < 0.78 * n.distance:  # More permissive for zoom
                good_matches.append(m)

    print(f"Good matches after ratio test: {len(good_matches)}")

    # 6. Geometric Verification (RANSAC) - Ultra permissive for extreme zoom/scale
    MIN_MATCH_COUNT = 4  # Absolute minimum for heavily zoomed images
    inlier_count = 0
    matchesMask = None
    homography_quality = 0

    if len(good_matches) >= MIN_MATCH_COUNT:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # RANSAC with very high threshold for maximum scale/zoom tolerance
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 8.0)
        
        if mask is not None and M is not None:
            matchesMask = mask.ravel().tolist()
            inlier_count = int(np.sum(matchesMask))
            
            # Check homography quality (well-conditioned transformation)
            try:
                # Compute condition number to assess homography quality
                homography_quality = 1.0 / np.linalg.cond(M)
            except:
                homography_quality = 0
            
            # Draw the bounding box on the target image
            h, w = img1.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
            try:
                dst = cv2.perspectiveTransform(pts, M)
                img2_orig = cv2.polylines(img2_orig, [np.int32(dst)], True, 255, 3, cv2.LINE_AA)
            except:
                pass  # Skip if transformation is degenerate
        else:
            matchesMask = None
    else:
        print(f"Not enough matches ({len(good_matches)}) to compute homography (need {MIN_MATCH_COUNT})")

    # 7. Calculate Quality Metrics
    inlier_ratio = inlier_count / len(good_matches) if len(good_matches) > 0 else 0
    
    # 8. Rate the Match
    score, verdict, color = rate_match_confidence(inlier_count, len(good_matches), inlier_ratio)

    # 9. Output Results
    print(f"\n{'='*60}")
    print(f"TIGER STRIPE MATCHING RESULTS")
    print(f"{'='*60}")
    print(f"Reference: {ref_path}")
    print(f"Target:    {target_path}")
    print(f"{'-'*60}")
    print(f"Total Feature Matches:      {len(good_matches)}")
    print(f"Geometrically Verified:     {inlier_count}")
    print(f"Inlier Ratio:               {inlier_ratio:.1%} {'✓' if inlier_ratio >= 0.08 else '✗'}")
    print(f"Homography Quality:         {homography_quality:.4f}")
    print(f"Ratio Bonus:                +{min(35, (inlier_ratio - 0.08) * 150):.1f} points")
    print(f"{'-'*60}")
    print(f"Confidence Score:           {score}%")
    print(f"Verdict:                    {verdict}")
    print(f"{'='*60}\n")

    # 10. Visualization
    if show_visualization:
        draw_params = dict(
            matchColor=color, 
            singlePointColor=(128, 128, 128),
            matchesMask=matchesMask, 
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        result_img = cv2.drawMatches(img1_orig, kp1, img2_orig, kp2, good_matches, None, **draw_params)
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(18, 9))
        plt.imshow(result_img_rgb)
        title = f"{verdict} | Score: {score}% | Inliers: {inlier_count}/{len(good_matches)} ({inlier_ratio:.1%})"
        plt.title(title, fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    return score, verdict, inlier_count, inlier_ratio

def bidirectional_match(ref_path, target_path):
    """
    Performs bidirectional matching to ensure symmetric results.
    Matches in both directions and returns the better result.
    """
    print("\n" + "="*60)
    print("🔄 BIDIRECTIONAL MATCHING MODE 🔄")
    print("="*60)
    print("Matching will be performed in BOTH directions to ensure")
    print("symmetric results regardless of which image is uploaded first.")
    print("="*60 + "\n")
    
    # Direction 1: ref → target
    print("\n🔄 DIRECTION 1: Reference → Target")
    print("-" * 60)
    score1, verdict1, inliers1, ratio1 = match_stripe_patterns(ref_path, target_path, show_visualization=False)
    
    if score1 is None:
        print("Direction 1 failed!")
        return
    
    # Direction 2: target → ref (reversed)
    print("\n🔄 DIRECTION 2: Target → Reference (Reversed)")
    print("-" * 60)
    score2, verdict2, inliers2, ratio2 = match_stripe_patterns(target_path, ref_path, show_visualization=False)
    
    if score2 is None:
        print("Direction 2 failed!")
        return
    
    # Choose the better result
    print("\n" + "="*60)
    print("📊 BIDIRECTIONAL MATCHING SUMMARY")
    print("="*60)
    print(f"Direction 1 (Ref→Tgt): {score1:.1f}% confidence, {inliers1} inliers, {ratio1:.1%} ratio")
    print(f"Direction 2 (Tgt→Ref): {score2:.1f}% confidence, {inliers2} inliers, {ratio2:.1%} ratio")
    print("-" * 60)
    
    if score1 >= score2:
        print(f"✅ Using Direction 1 result (better confidence)")
        final_verdict = verdict1
        final_score = score1
        # Re-run with visualization
        match_stripe_patterns(ref_path, target_path, show_visualization=True)
    else:
        print(f"✅ Using Direction 2 result (better confidence)")
        final_verdict = verdict2
        final_score = score2
        # Re-run with visualization
        match_stripe_patterns(target_path, ref_path, show_visualization=True)
    
    print("\n" + "="*60)
    print(f"🏆 FINAL VERDICT: {final_verdict}")
    print(f"🏆 FINAL SCORE:   {final_score:.1f}%")
    print("="*60 + "\n")

# --- SEPARATE UPLOAD EXECUTION BLOCK ---

print("Step 1: Upload the REFERENCE Image (The pattern to find)")
uploaded_ref = files.upload()

if not uploaded_ref:
    print("No reference image uploaded.")
else:
    ref_filename = list(uploaded_ref.keys())[0]
    print(f"Reference set to: {ref_filename}\n")

    print("Step 2: Upload the TARGET Image (The image to search inside)")
    uploaded_tgt = files.upload()
    
    if not uploaded_tgt:
        print("No target image uploaded.")
    else:
        tgt_filename = list(uploaded_tgt.keys())[0]
        print(f"Target set to: {tgt_filename}\n")
        
        # Run the bidirectional matcher
        bidirectional_match(ref_filename, tgt_filename)