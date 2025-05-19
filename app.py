import os
import time
import base64
import io
import re
import json
import uuid
from dataclasses import dataclass, field

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from flask import Flask, request, jsonify, make_response

# --- Environment Variable to prevent tokenizer parallelism warnings with Flask/Gunicorn ---
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Configuration ---
@dataclass
class ModelConfig:
  MODEL_PATH: str = "OpenGVLab/InternVL2_5-1B"
  MODEL_ID_FOR_API: str = "internvl2_5-1b" # The ID served via the API
  DEFAULT_IMAGE_SIZE: int = 448
  MAX_IMAGE_TILES: int = 12 # Default max_num for dynamic_preprocess
  DEFAULT_MAX_NEW_TOKENS: int = 1024
  # For InternVL prompt structure (adjust if your model uses different tokens)
  SYSTEM_PROMPT_START: str = "<|system|>"
  USER_PROMPT_START: str = "<|user|>"
  IMAGE_PLACEHOLDER: str = "<image>" # Placeholder to insert in prompt if image exists


# --- Global variables for Model, Tokenizer, Device ---
model_config = ModelConfig()
model = None
tokenizer = None
device = None
model_dtype = None
use_flash_attn_for_device = False

# --- Constants for Image Preprocessing ---
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --- Helper Functions (Image Preprocessing - largely unchanged) ---
def build_transform(input_size):
  MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
  transform = T.Compose([
    T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
    T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD)
  ])
  return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
  best_ratio_diff = float('inf')
  best_ratio = (1, 1)
  area = width * height
  for ratio in target_ratios:
    target_aspect_ratio = ratio[0] / ratio[1]
    ratio_diff = abs(aspect_ratio - target_aspect_ratio)
    if ratio_diff < best_ratio_diff:
      best_ratio_diff = ratio_diff
      best_ratio = ratio
    elif ratio_diff == best_ratio_diff:
      if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
        best_ratio = ratio
  return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False): # max_num adjusted
  orig_width, orig_height = image.size
  aspect_ratio = orig_width / orig_height

  target_ratios = set(
    (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
    i * j <= max_num and i * j >= min_num)
  target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

  if not target_ratios: # Handle case where max_num is too small
    target_ratios = [(1,1)]


  target_aspect_ratio = find_closest_aspect_ratio(
    aspect_ratio, target_ratios, orig_width, orig_height, image_size)

  target_width = image_size * target_aspect_ratio[0]
  target_height = image_size * target_aspect_ratio[1]
  blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

  resized_img = image.resize((target_width, target_height))
  processed_images = []
  for i in range(blocks):
    box = (
      (i % target_aspect_ratio[0]) * image_size,
      (i // target_aspect_ratio[0]) * image_size,
      ((i % target_aspect_ratio[0]) + 1) * image_size,
      ((i // target_aspect_ratio[0]) + 1) * image_size
    )
    split_img = resized_img.crop(box)
    processed_images.append(split_img)
  assert len(processed_images) == blocks
  if use_thumbnail and len(processed_images) != 1:
    thumbnail_img = image.resize((image_size, image_size))
    processed_images.append(thumbnail_img)
  return processed_images

def load_pil_image_to_tensors(pil_image, input_size, max_num_tiles):
  image = pil_image.convert('RGB')
  transform = build_transform(input_size=input_size)
  # dynamic_preprocess expects max_num (total tiles), not max_num_tiles
  images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num_tiles)
  pixel_values = [transform(image_part) for image_part in images]
  pixel_values = torch.stack(pixel_values)
  return pixel_values

def parse_base64_from_data_uri(data_uri: str):
  match = re.match(r"data:image/(?:jpeg|png|gif|webp);base64,(.*)", data_uri)
  if match:
    return match.group(1)
  return None

# --- Flask App Definition ---
app = Flask(__name__)

def initialize_globals():
  global model, tokenizer, device, model_dtype, use_flash_attn_for_device, model_config
  print("Initializing model and device...")
  if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("MPS device found. Using MPS.")
  elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("CUDA device found. Using CUDA.")
  else:
    device = torch.device("cpu")
    print("MPS and CUDA not found. Using CPU.")

  model_dtype = torch.bfloat16
  if device.type == 'mps':
    # M1/M2 macs don't support bfloat16 for matmuls etc.
    # M3 series does. Check for specific support.
    if hasattr(torch.backends.mps, 'is_bf16_supported') and not torch.backends.mps.is_bf16_supported():
      print("Warning: bfloat16 is not fully supported on this MPS device. Falling back to float32 for model.")
      model_dtype = torch.float32
    else:
      print("MPS device supports bfloat16 or no specific check available, proceeding with bfloat16.")


  use_flash_attn_for_device = False if device.type == 'mps' else True # Flash Attention 2 not typically for MPS

  print(f"Loading model from {model_config.MODEL_PATH}...")
  model = AutoModel.from_pretrained(
    model_config.MODEL_PATH,
    torch_dtype=model_dtype,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    # use_flash_attention_2 was for older transformers, use_flash_attn for newer
    # use_flash_attn=use_flash_attn_for_device # Check if your transformers version supports this
  ).to(device).eval()

  # For newer transformers versions, flash_attention_2 might be specified differently or auto-detected
  # If you have issues, you might need `attn_implementation="flash_attention_2"` if `use_flash_attn` is deprecated/not working
  # For now, let's assume the default or older `use_flash_attn` is okay.
  # If using transformers >= 4.36, you might load with:
  # model = AutoModelForCausalLM.from_pretrained(..., attn_implementation="flash_attention_2")
  # For InternVL, it's AutoModel, so its internal handling of flash_attn is key.

  tokenizer = AutoTokenizer.from_pretrained(model_config.MODEL_PATH, trust_remote_code=True, use_fast=False)
  print("Model and tokenizer loaded successfully.")

# --- OpenAI Compatible Endpoints ---

@app.route('/v1/models', methods=['GET'])
def list_models_endpoint():
  model_data = {
    "id": model_config.MODEL_ID_FOR_API,
    "object": "model",
    "created": int(time.time()),
    "owned_by": "OpenGVLab", # Or your organization
  }
  return jsonify({
    "object": "list",
    "data": [model_data]
  })

@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions_endpoint():
  global model, tokenizer, device, model_dtype, model_config

  if not request.is_json:
    return jsonify({"error": {"message": "Request must be JSON", "type": "invalid_request_error"}}), 400

  data = request.get_json()
  app.logger.debug(f"Received request data: {data}")

  # --- Validate request ---
  if "model" not in data:
    return jsonify({"error": {"message": "Missing 'model' field in request.", "type": "invalid_request_error"}}), 400
  if data["model"] != model_config.MODEL_ID_FOR_API:
    return jsonify({"error": {"message": f"Unknown model: {data['model']}. Available models: {model_config.MODEL_ID_FOR_API}", "type": "invalid_request_error"}}), 400
  if "messages" not in data or not isinstance(data["messages"], list) or not data["messages"]:
    return jsonify({"error": {"message": "Missing or invalid 'messages' field.", "type": "invalid_request_error"}}), 400

  # --- Extract system prompt, user query, and image ---
  system_prompt_content = None
  user_texts = []
  image_base64_str = None
  pil_image = None

  for msg in data["messages"]:
    role = msg.get("role")
    content = msg.get("content")

    if role == "system":
      if isinstance(content, str):
        system_prompt_content = content # Takes the first system prompt
      else: # OpenAI spec says content is string for system role
        app.logger.warning("System message content is not a string, ignoring.")


    elif role == "user":
      if isinstance(content, str):
        user_texts.append(content)
      elif isinstance(content, list): # Multi-modal content
        for item in content:
          if item.get("type") == "text":
            user_texts.append(item.get("text", ""))
          elif item.get("type") == "image_url":
            image_url_obj = item.get("image_url")
            if image_url_obj and "url" in image_url_obj:
              # Takes the last image provided in user messages
              parsed_b64 = parse_base64_from_data_uri(image_url_obj["url"])
              if parsed_b64:
                image_base64_str = parsed_b64
              else:
                return jsonify({"error": {"message": "Invalid image_url format or unsupported image type. Use data URI (e.g., data:image/jpeg;base64,...).", "type": "invalid_request_error"}}), 400
      else:
        return jsonify({"error": {"message": "Invalid 'content' format in user message.", "type": "invalid_request_error"}}), 400

  full_user_query = "\n".join(user_texts).strip()

  if image_base64_str:
    try:
      image_bytes = base64.b64decode(image_base64_str)
      pil_image = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
      app.logger.error(f"Error decoding Base64 image: {str(e)}")
      return jsonify({"error": {"message": f"Invalid Base64 image data: {str(e)}", "type": "invalid_request_error"}}), 400

  if not full_user_query and not pil_image:
    return jsonify({"error": {"message": "No user query or image found in messages.", "type": "invalid_request_error"}}), 400

  if not full_user_query and pil_image:
    full_user_query = "Describe this image." # Default query if only image is provided
    app.logger.info(f"No text query provided with image, using default: '{full_user_query}'")

  # --- Construct the prompt for the InternVL model ---
  # Format: <|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<image>
  # Adjust this format if your specific InternVL model expects something different.
  prompt_parts = []
  if system_prompt_content:
    prompt_parts.append(f"{model_config.SYSTEM_PROMPT_START}\n{system_prompt_content}")

  prompt_parts.append(f"{model_config.USER_PROMPT_START}\n{full_user_query}")

  if pil_image:
    prompt_parts.append(f"\n{model_config.IMAGE_PLACEHOLDER}") # Add image placeholder if image exists

  final_model_prompt = "\n".join(prompt_parts)
  app.logger.info(f"Constructed model prompt (first 100 chars): {final_model_prompt[:100]}...")


  # --- Prepare image tensors if image is present ---
  pixel_values = None
  if pil_image:
    try:
      # Get max_num_tiles from request or use default
      max_num_tiles_req = data.get('max_num_tiles', model_config.MAX_IMAGE_TILES)
      pixel_values = load_pil_image_to_tensors(
        pil_image,
        input_size=model_config.DEFAULT_IMAGE_SIZE,
        max_num_tiles=max_num_tiles_req
      ).to(dtype=model_dtype, device=device)
    except Exception as e:
      app.logger.error(f"Error processing PIL image: {str(e)}", exc_info=True)
      return jsonify({"error": {"message": f"Error processing image: {str(e)}", "type": "internal_server_error"}}), 500

  # Sanity check: if prompt expects an image, pixel_values must exist
  if model_config.IMAGE_PLACEHOLDER in final_model_prompt and pixel_values is None:
    return jsonify({"error": {"message": f"Prompt includes '{model_config.IMAGE_PLACEHOLDER}' but no valid image was processed or provided.", "type": "invalid_request_error"}}), 400
  # Sanity check: if pixel_values exist, prompt must expect an image
  if pixel_values is not None and model_config.IMAGE_PLACEHOLDER not in final_model_prompt:
    # This case should ideally not happen if logic is correct, means <image> placeholder was missed
    app.logger.warning(f"Image processed but '{model_config.IMAGE_PLACEHOLDER}' missing in prompt. Adding it.")
    final_model_prompt += f"\n{model_config.IMAGE_PLACEHOLDER}"


  # --- Prepare generation config ---
  # Mapping OpenAI params to Hugging Face `generate` params
  # Be cautious with defaults if None, as `generate` might interpret None differently than absence
  generation_config = {
    "max_new_tokens": data.get("max_tokens", model_config.DEFAULT_MAX_NEW_TOKENS),
    "num_beams": 1, # Default for greedy, OpenAI doesn't directly expose this for chat
    "do_sample": data.get("do_sample", False) # Default to False if not provided
  }
  if "temperature" in data and data["temperature"] is not None:
    generation_config["temperature"] = data.get("temperature", 0.7) # Common default
    generation_config["do_sample"] = True # Temperature implies sampling
  if "top_p" in data and data["top_p"] is not None:
    generation_config["top_p"] = data.get("top_p", 1.0) # Common default
    generation_config["do_sample"] = True # Top_p implies sampling

  # OpenAI 'n' parameter (number of choices) - model.chat might not support > 1 directly
  num_choices = data.get("n", 1)
  if num_choices > 1:
    app.logger.warning("'n' > 1 (multiple choices) is not fully supported by this endpoint's current model.chat call; will generate 1 choice.")
    # If your model.chat or underlying generate can handle multiple sequences, you'd adjust here.

  # Streaming is not implemented in this example
  if data.get("stream", False):
    return jsonify({"error": {"message": "Streaming is not implemented.", "type": "invalid_request_error"}}), 501


  # --- Perform inference ---
  try:
    start_time = time.time()

    # The `model.chat` function signature:
    # `chat(self, tokenizer, pixel_values, question, generation_config, **kwargs)`
    # Ensure `pixel_values` is None if no image, and `question` is the fully formatted prompt.
    # If your model's chat function has a different signature, adjust this call.
    response_from_model = model.chat(
      tokenizer=tokenizer,
      pixel_values=pixel_values, # This will be None if no image
      question=final_model_prompt,
      generation_config=generation_config
    )

    end_time = time.time()
    processing_time = round(end_time - start_time, 3)
    app.logger.info(f"Model inference took {processing_time} seconds.")

    # --- Format OpenAI like response ---
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created_timestamp = int(time.time())

    # TODO: Implement accurate token counting using the tokenizer
    # prompt_tokens = len(tokenizer.encode(final_model_prompt))
    # completion_tokens = len(tokenizer.encode(response_from_model))
    usage_stats = {
      "prompt_tokens": 0, # Placeholder
      "completion_tokens": len(response_from_model.split()) if isinstance(response_from_model, str) else 0, # Rough estimate
      "total_tokens": 0 # Placeholder
    }

    openai_response = {
      "id": response_id,
      "object": "chat.completion",
      "created": created_timestamp,
      "model": model_config.MODEL_ID_FOR_API,
      "choices": [
        {
          "index": 0,
          "message": {
            "role": "assistant",
            "content": response_from_model
          },
          "finish_reason": "stop" # Or "length" if max_tokens hit (hard to determine without more info)
        }
      ],
      "usage": usage_stats,
      "_processing_time_seconds": processing_time # Custom field for debugging
    }
    return jsonify(openai_response)

  except Exception as e:
    app.logger.error(f"Error during chat completion: {str(e)}", exc_info=True)
    return jsonify({"error": {"message": f"An unexpected error occurred during model inference: {str(e)}", "type": "internal_server_error"}}), 500


# --- Main Execution ---
if __name__ == '__main__':
  initialize_globals()
  # For production, use a Gunicorn or other WSGI server.
  # e.g., gunicorn --workers 1 --bind 0.0.0.0:5000 your_app_file:app
  # Workers = 1 is crucial for single GPU model inference to avoid contention.
  # Consider enabling debug=True only for development.
  app.run(host='0.0.0.0', port=5000, debug=False)

