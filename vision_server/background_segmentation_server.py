"""
Background segmentation server.

Runs on the vision PC. Takes a camera frame from the robot, asks SAM 3 for
everything it considers background, blacks those pixels out and sends the
result back. The robot then extracts the rack lower edge from the returned
image, which is far more stable than running Sobel on the raw frame with the
lab bench and surroundings still in it.

    POST /process_image   {"image": "<base64 png>"}
    GET  /health

Start this before the robot server.
"""

from flask import Flask, request, jsonify
from PIL import Image
import torch
import numpy as np
import io
import base64
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

import os

HOST = os.environ.get("SEGMENTATION_HOST", "0.0.0.0")
PORT = int(os.environ.get("SEGMENTATION_PORT", "5001"))

# Text prompt SAM 3 is given. "background" makes it return the surroundings
# rather than the rack, which is what gets blacked out.
PROMPT = os.environ.get("SEGMENTATION_PROMPT", "background")


app = Flask(__name__)

# setup SAM3
print("Loading SAM3 model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_sam3_image_model().to(device)
processor = Sam3Processor(model)
print(f"SAM3 model loaded on {device}")


@app.route('/process_image', methods=['POST'])
def process_image():
    """
    Receives raw image, removes background, returns image with black background
    
    Expected JSON:
    {
        "image": "base64_encoded_image_string"
    }
    
    Returns JSON:
    {
        "success": True/False,
        "image": "base64_encoded_processed_image",
        "error": "error_message" (if failed)
    }
    """
    try:
        # Get image from request
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_np = np.array(image)
        
        print(f"Received image: {image_np.shape}")
        
        # Run SAM3
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=PROMPT)
        masks = output["masks"]
        
        if masks.shape[0] == 0:
            print("  no background detected, returning the original frame")
            result = image_np
        else:
            # Combine ALL background masks
            masks_np = masks.cpu().numpy()
            combined_bg_mask = np.zeros(masks_np.shape[-2:], dtype=bool)
            
            for m in masks_np:
                m2d = m[0] if m.ndim == 3 else m
                combined_bg_mask |= (m2d > 0.5)
            
            # Black out background
            result = image_np.copy()
            result[combined_bg_mask] = [0, 0, 0]
            
            print(f"  background removed, {combined_bg_mask.sum()} pixels blacked out")
        
        # Convert result back to base64
        result_image = Image.fromarray(result)
        buffered = io.BytesIO()
        result_image.save(buffered, format="PNG")
        result_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': result_base64
        })
        
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'device': device,
        'model_loaded': True
    })


if __name__ == '__main__':
    print(f"Background segmentation server on {HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=False)