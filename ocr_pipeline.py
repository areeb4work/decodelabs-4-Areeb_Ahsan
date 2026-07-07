#DecodeLabs Project 4 - Image or Text Recognition - OCR
#Author Areeb Ahsan
#Systematic Image Pre-Processing
#Adaptive Thresholding: Forcing The Binary Decision
import cv2
import numpy as np
import os
import pytesseract

# --- CONFIG ---
INPUT_PATH = "input_images/test_image.png"  # change to your actual filename
OUTPUT_DIR = "output_results"

def load_image(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at {path}. Check the filename/path.")
    return image

def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def apply_gaussian_blur(gray_image):
    # (5,5) kernel size smooths noise without destroying character edges
    return cv2.GaussianBlur(gray_image, (5, 5), 0)

def apply_adaptive_threshold(blurred_image):
    # Otsu's method auto-calculates the cutoff (like the "88" example in your slides)
    _, thresh = cv2.threshold(
        blurred_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresh

def deskew(thresh_image):
    coords = np.column_stack(np.where(thresh_image > 0))
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = thresh_image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        thresh_image, M, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle
def extract_text_with_confidence(processed_image, confidence_threshold=80):
    # image_to_data gives per-word text + confidence scores
    data = pytesseract.image_to_data(processed_image, output_type=pytesseract.Output.DICT)

    results = []
    n_boxes = len(data['text'])

    for i in range(n_boxes):
        conf = int(data['conf'][i])
        text = data['text'][i].strip()

        if conf >= confidence_threshold and text != "":
            results.append({
                "text": text,
                "confidence": conf,
                "x": data['left'][i],
                "y": data['top'][i],
                "w": data['width'][i],
                "h": data['height'][i]
            })

    return results
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = load_image(INPUT_PATH)
    gray = to_grayscale(image)
    blurred = apply_gaussian_blur(gray)
    thresh = apply_adaptive_threshold(blurred)
    deskewed, angle = deskew(thresh)

    cv2.imwrite(f"{OUTPUT_DIR}/1_grayscale.png", gray)
    cv2.imwrite(f"{OUTPUT_DIR}/2_blurred.png", blurred)
    cv2.imwrite(f"{OUTPUT_DIR}/3_threshold.png", thresh)
    cv2.imwrite(f"{OUTPUT_DIR}/4_deskewed.png", deskewed)

    print(f"Detected skew angle: {angle:.2f} degrees")

    # --- OCR STAGE ---
    results = extract_text_with_confidence(deskewed, confidence_threshold=80)

    print(f"\nExtracted {len(results)} words with confidence >= 80%:\n")
    full_text = ""
    for r in results:
        print(f"  '{r['text']}'  (confidence: {r['confidence']}%)")
        full_text += r['text'] + " "

    # Save extracted text to a file
    with open(f"{OUTPUT_DIR}/extracted_text.txt", "w", encoding="utf-8") as f:
        f.write(full_text.strip())

    # Draw bounding boxes + labels on a color copy for visual confirmation
    annotated = cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)
    for r in results:
        x, y, w, h = r['x'], r['y'], r['w'], r['h']
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(annotated, f"{r['confidence']}%", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.imwrite(f"{OUTPUT_DIR}/5_annotated_output.png", annotated)

    print(f"\nAll stages saved to '{OUTPUT_DIR}/'")
    print(f"Extracted text saved to '{OUTPUT_DIR}/extracted_text.txt'")

if __name__ == "__main__":
    main()