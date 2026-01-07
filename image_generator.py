import time
import torch
from diffusers import ZImagePipeline
from config import logger, IMAGE_GEN_MODEL_NAME
from device_manager import DeviceManager

class ImageGenerator:
  def __init__(self, device_manager):
    self.pipeline = None
    self.device_manager = device_manager

  def load_resources(self):
    logger.info(f"Loading Z-Image-Turbo pipeline from {IMAGE_GEN_MODEL_NAME}...")
    start_time = time.perf_counter()

    try:
      self.pipeline = ZImagePipeline.from_pretrained(
        IMAGE_GEN_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
      )
      self.pipeline.to(self.device_manager.primary_device)
      logger.info("Z-Image-Turbo pipeline loaded successfully.")
    except Exception as e:
      logger.error(f"Error loading Z-Image-Turbo pipeline: {e}", exc_info=True)
      raise

    end_time = time.perf_counter()
    logger.info(f"Pipeline loading time: {end_time - start_time:.4f} seconds")

  def generate_image(self, prompt, height=1024, width=1024, num_inference_steps=9, guidance_scale=0.0, seed=None):
    logger.info(f"Generating image with prompt: '{prompt}'")
    start_time = time.perf_counter()

    generator = None
    if seed is not None:
      generator = torch.Generator(self.device_manager.primary_device).manual_seed(seed)

    try:
      result = self.pipeline(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
      )
      image = result.images[0]
      end_time = time.perf_counter()
      logger.info(f"Image generation time: {end_time - start_time:.4f} seconds")
      return image
    except Exception as e:
      logger.error(f"Error during image generation: {e}", exc_info=True)
      raise