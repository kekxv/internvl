import sys
import uuid
import time
import json
import base64
import io
from flask import Flask, request, jsonify

# Configuration and custom modules
from config import logger, MODEL_BACKEND, DEFAULT_OCR_PROMPT # Import logger and config
from device_manager import DeviceManager
from model_provider import ModelProvider
from inference_engine import InferenceEngine
from image_generator import ImageGenerator

# --- Flask App Initialization ---
app = Flask(__name__)

# --- Global Service Objects ---
# These will be initialized at startup
device_manager_instance = None
model_provider_instance = None
inference_engine_instance = None
image_generator_instance = None

def initialize_services():
  """Initializes and loads all necessary services (device, model, processor, engine)."""
  global device_manager_instance, model_provider_instance, inference_engine_instance, image_generator_instance

  logger.info(f"Starting service initialization with backend: {MODEL_BACKEND.upper()}")
  try:
    device_manager_instance = DeviceManager()

    model_provider_instance = ModelProvider(device_manager_instance)
    model_provider_instance.load_resources() # This loads model and processor

    inference_engine_instance = InferenceEngine(
      model=model_provider_instance.model,
      processor=model_provider_instance.processor,
      device_manager=device_manager_instance
    )

    image_generator_instance = ImageGenerator(device_manager_instance)
    image_generator_instance.load_resources()

    logger.info("All services initialized successfully.")
  except Exception as e:
    logger.critical(f"Fatal error during service initialization: {e}", exc_info=True)
    # Exit if essential services fail to load, as the app cannot function.
    sys.exit(f"Service initialization failed: {e}")


@app.route('/infer', methods=['POST'])
def infer_route():
  global inference_engine_instance
  if not inference_engine_instance:
    logger.error("Inference engine not available. Services might not have initialized correctly.")
    return jsonify({"code": 503, "error": "Service Unavailable: Inference engine not initialized"}), 503

  try:
    request_data = request.get_json()
    if not request_data:
      logger.warning("No JSON data received in request.")
      return jsonify({"code": 400, "error": "Bad Request: No JSON data received"}), 400

    image_urls = request_data.get('images')
    custom_prompt = request_data.get('prompt', DEFAULT_OCR_PROMPT)

    if not image_urls or not isinstance(image_urls, list) or not all(isinstance(url, str) for url in image_urls):
      logger.warning(f"Invalid 'images' field: {image_urls}")
      return jsonify({"code": 400, "error": "Bad Request: Invalid or missing 'images' field. It should be a list of URLs."}), 400
    if not image_urls: # Check after type validation
      logger.warning("'images' list is empty.")
      return jsonify({"code": 400, "error": "Bad Request: 'images' list cannot be empty."}), 400

    response_payload, http_status_code = inference_engine_instance.run_inference(image_urls, custom_prompt)
    return jsonify(response_payload), http_status_code

  except Exception as e:
    logger.error(f"Unhandled error during /infer request: {str(e)}", exc_info=True)
    # Construct a detailed error message for the client if appropriate,
    # but avoid leaking too much internal detail in production.
    return jsonify({"code": 500, "error": "Internal Server Error", "details": "An unexpected error occurred during inference."}), 500


@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions_route():
  global inference_engine_instance
  if not inference_engine_instance:
    logger.error("Inference engine not available. Services might not have initialized correctly.")
    return jsonify({"error": {"message": "Service Unavailable: Inference engine not initialized", "type": "internal_error"}}), 503

  try:
    request_data = request.get_json()
    if not request_data:
      logger.warning("No JSON data received in request.")
      return jsonify({"error": {"message": "Bad Request: No JSON data received", "type": "invalid_request_error"}}), 400

    model = request_data.get('model', 'internvl')
    messages = request_data.get('messages', [])

    if not messages:
      return jsonify({"error": {"message": "Bad Request: messages field is required", "type": "invalid_request_error"}}), 400

    # Extract content from the last user message
    user_message = messages[-1]
    content = user_message.get('content', [])

    text = ''
    image_urls = []

    if isinstance(content, str):
      text = content
    elif isinstance(content, list):
      for item in content:
        if item.get('type') == 'text':
          text += item.get('text', '')
        elif item.get('type') == 'image_url':
          image_urls.append(item['image_url']['url'])
    else:
      text = str(content)

    # Run inference
    response_payload, http_status_code = inference_engine_instance.run_inference(image_urls, text)

    if http_status_code != 200:
      return jsonify({"error": {"message": response_payload.get('error', 'Inference failed'), "type": "internal_error"}}), http_status_code

    # Get the data from response
    data = response_payload.get('data', {})
    content_response = json.dumps(data, ensure_ascii=False) if data else response_payload.get('raw_model_output', '')

    # Format as OpenAI response
    response = {
      "id": f"chatcmpl-{uuid.uuid4().hex}",
      "object": "chat.completion",
      "created": int(time.time()),
      "model": model,
      "choices": [
        {
          "index": 0,
          "message": {
            "role": "assistant",
            "content": content_response
          },
          "finish_reason": "stop"
        }
      ],
      "usage": {
        "prompt_tokens": 0,  # Simplified
        "completion_tokens": 0,
        "total_tokens": 0
      }
    }

    return jsonify(response)

  except Exception as e:
    logger.error(f"Unhandled error during /v1/chat/completions request: {str(e)}", exc_info=True)
    return jsonify({"error": {"message": "Internal Server Error", "type": "internal_error"}}), 500


@app.route('/v1/images/generations', methods=['POST'])
def images_generations_route():
  global image_generator_instance
  if not image_generator_instance:
    logger.error("Image generator not available. Services might not have initialized correctly.")
    return jsonify({"error": {"message": "Service Unavailable: Image generator not initialized", "type": "internal_error"}}), 503

  try:
    request_data = request.get_json()
    if not request_data:
      logger.warning("No JSON data received in request.")
      return jsonify({"error": {"message": "Bad Request: No JSON data received", "type": "invalid_request_error"}}), 400

    prompt = request_data.get('prompt')
    if not prompt:
      return jsonify({"error": {"message": "Bad Request: prompt field is required", "type": "invalid_request_error"}}), 400

    n = request_data.get('n', 1)
    size = request_data.get('size', '1024x1024')
    model = request_data.get('model', 'z-image-turbo')

    # Parse size
    try:
      width, height = map(int, size.split('x'))
    except ValueError:
      return jsonify({"error": {"message": "Bad Request: Invalid size format. Use WIDTHxHEIGHT", "type": "invalid_request_error"}}), 400

    # For simplicity, generate only one image
    if n != 1:
      logger.warning(f"Requested {n} images, but only generating 1 for simplicity.")

    seed = request_data.get('seed')

    # Generate image
    image = image_generator_instance.generate_image(
      prompt=prompt,
      height=height,
      width=width,
      num_inference_steps=9,
      guidance_scale=0.0,
      seed=seed
    )

    # Convert to base64
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    response = {
      "created": int(time.time()),
      "data": [
        {
          "url": f"data:image/png;base64,{image_base64}",
          "revised_prompt": prompt  # For compatibility
        }
      ]
    }

    return jsonify(response)

  except Exception as e:
    logger.error(f"Unhandled error during /v1/images/generations request: {str(e)}", exc_info=True)
    return jsonify({"error": {"message": "Internal Server Error", "type": "internal_error"}}), 500


if __name__ == '__main__':
  # Ensure 'accelerate' is installed for device_map="auto" to work effectively
  # And other dependencies like 'transformers', 'torch', 'modelscope' (if used), 'flask'

  # Initialize services before starting the Flask app
  initialize_services()

  # Determine port based on platform (as in original script)
  port = 8080 if sys.platform == "darwin" else 5000
  logger.info(f"Starting Flask application on host 0.0.0.0, port {port}")
  app.run(host='0.0.0.0', port=port, debug=False) # debug=False for production
