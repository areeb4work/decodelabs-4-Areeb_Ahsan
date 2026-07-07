# Project 4: Teaching a Computer to Read (OCR Text Recognition Pipeline)

## What is this project?

Imagine handing a computer a photo of a document — a receipt, an invoice, a page from a book — and asking it to "read" the words on it and turn them into actual text you could copy, search, or edit. That's exactly what this project does.

Computers don't naturally know how to read. To them, a photo is just a giant grid of colored dots (pixels), not letters and words. This project builds a step-by-step pipeline that cleans up a messy, real-world image and feeds it to an OCR (Optical Character Recognition) engine that converts those pixels into readable, digital text — along with a confidence score telling us how sure the computer is about each word it read.

## Why does this matter?

Think about how much information in the world still exists only as scanned paper, photos, or screenshots — old invoices, handwritten forms, street signs, ID cards. A human has to manually retype all of that to make it searchable or usable in a computer system. OCR automates that. It's the same basic technology behind things like:
- Scanning a business card into your phone contacts
- Google Translate reading text from a photo
- Banking apps that let you "photograph a check" to deposit it

## How does the computer actually do it? (The Pipeline, Explained Simply)

Raw photos are messy — shadows, blur, tilted angles, background clutter. If you feed a messy photo straight into an OCR engine, it gets confused and makes mistakes. So before we ever try to "read" anything, we clean the image up in stages, like preparing a blurry photocopy before scanning it properly.

### Step 1: Grayscale Conversion — "Removing the color noise"
Color doesn't help a computer recognize letters — it actually gets in the way. So the first step strips out all color information and keeps only brightness (light vs. dark). Think of it like converting a color photo to black-and-white to focus purely on shapes.

### Step 2: Gaussian Blur — "Smoothing out the grain"
Photos taken with a phone or scanner often have tiny specks of noise (like static on an old TV). A slight blur smooths these tiny imperfections out, similar to how squinting your eyes can make grainy text look cleaner and more uniform, without losing the actual shape of the letters.

### Step 3: Adaptive Thresholding — "Forcing black or white, no in-between"
This is the most important cleanup step. The computer looks at every single pixel and forces it to become either pure black or pure white — no gray areas allowed. This creates crisp, high-contrast letters that are much easier for an OCR engine to recognize, similar to how a stamped ink signature is easier to read than a smudged pencil note. The computer automatically calculates the best "cutoff point" for what counts as black vs. white using a method called Otsu's Method, so it adapts to each image instead of using one fixed rule.

### Step 4: Deskewing — "Straightening a tilted photo"
If a photo was taken at a slight angle (very common with phone photos), the text will be tilted. This step automatically detects that tilt angle and rotates the image back to perfectly horizontal — like using the "straighten" tool in a photo editing app, but done automatically by calculating the rotation mathematically.

### Step 5: OCR Extraction — "Actually reading the words"
Now that the image is clean, straight, and high-contrast, it gets fed into **Tesseract**, a well known open-source OCR engine (originally built by Google). Tesseract scans the image and identifies individual words, converting the shapes of the letters into actual machine-readable text — the same kind of text you could copy and paste.

### Step 6: Confidence Filtering — "Only trusting the computer when it's sure"
Here's the catch: OCR isn't perfect. It sometimes misreads letters, especially in blurry or low-quality sections of an image. So for every single word it reads, Tesseract also gives a **confidence score** — basically the computer's own opinion of how sure it is that it read that word correctly (0% = total guess, 100% = totally certain).

This project only accepts words where the computer is **at least 80% confident**. Anything below that gets thrown out. This matters because it's much better to have a slightly incomplete but accurate result than a complete but partly wrong one — imagine an invoice-reading system that confidently misreads "$500" as "$800." The confidence filter protects against that kind of silent, dangerous error.

## What you actually get out of it

When you run the script on an image, it produces:
1. **Four "before and after" images** showing each cleanup stage (grayscale, blurred, thresholded, deskewed) — so you can visually see exactly what happened to the image at each step
2. **A text file** containing all the words the computer was confident enough to extract
3. **An annotated image** with red boxes drawn around every recognized word, labeled with its confidence percentage — so you can see exactly what the computer read and how sure it was

## Tools Used (and what they actually do)

| Tool | What it's for, in plain terms |
|---|---|
| **OpenCV (cv2)** | A toolbox for editing and analyzing images programmatically — handles the grayscale, blur, thresholding, and rotation steps |
| **pytesseract** | A Python "remote control" for the Tesseract OCR engine — sends it the cleaned image and gets back the text + confidence scores |
| **NumPy** | Handles the math behind the scenes — since to a computer, an image is really just a giant grid of numbers |

## Results

On a sample scanned document, the pipeline successfully extracted the majority of the text with confidence scores ranging from roughly **80% to 96%**, correctly ignoring a low-quality embedded photo (which isn't text, so it was appropriately filtered out) and producing a clean, labeled visual output confirming exactly what the machine "read" and how confident it was in each word.

## Why this is a meaningful skill

This project is really about a core idea in AI and machine learning: **machines don't "understand" things the way humans do — they calculate probabilities**. Every result an AI model gives you, whether it's OCR, image recognition, or even a chatbot's answer, comes with an underlying confidence level. Learning to build systems that respect that uncertainty — instead of blindly trusting every output — is one of the most important practical skills in working with AI responsibly.
