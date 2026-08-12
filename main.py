import cv2
import numpy as np
import os

def generate_synthetic_image(width=500, height=300):
    """
    Generates a colorful synthetic image for testing.
    The image will have a horizontal gradient from blue to red with green in the middle.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            # Create a smooth gradient from left (blue) to right (red)
            # with green strongest in the middle.
            b = int(255 * (1 - x / width))  # Blue decreases left to right
            g = int(255 * (1 - abs(x / width - 0.5) * 2)) # Green peaks in the middle
            r = int(255 * (x / width))      # Red increases left to right
            img[y, x] = [b, g, r] # OpenCV uses BGR format by default

    # Add a simple rectangle overlay for more detail
    rect_start = (int(width * 0.2), int(height * 0.2))
    rect_end = (int(width * 0.8), int(height * 0.8))
    cv2.rectangle(img, rect_start, rect_end, (0, 255, 255), -1) # Yellow rectangle

    return img

def apply_sepia_tone(image_bgr):
    """
    Applies a sepia tone effect to a BGR image.

    Args:
        image_bgr (numpy.ndarray): The input image in BGR format (uint8).

    Returns:
        numpy.ndarray: The sepia-toned image in BGR format (uint8).
    """
    # Convert BGR to RGB for sepia matrix application (standard matrix expects RGB)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Convert to float for calculations to prevent overflow
    image_float = image_rgb.astype(np.float32)

    # Split channels
    R, G, B = image_float[:, :, 0], image_float[:, :, 1], image_float[:, :, 2]

    # Sepia tone matrix (standard values)
    # R_new = (R * .393) + (G * .769) + (B * .189)
    # G_new = (R * .349) + (G * .686) + (B * .168)
    # B_new = (R * .272) + (G * .534) + (B * .131)

    # Apply the sepia transformation
    sepia_R = (R * 0.393) + (G * 0.769) + (B * 0.189)
    sepia_G = (R * 0.349) + (G * 0.686) + (B * 0.168)
    sepia_B = (R * 0.272) + (G * 0.534) + (B * 0.131)

    # Clip values to ensure they stay within [0, 255]
    sepia_R = np.clip(sepia_R, 0, 255)
    sepia_G = np.clip(sepia_G, 0, 255)
    sepia_B = np.clip(sepia_B, 0, 255)

    # Combine channels back into an RGB image and convert to uint8
    sepia_rgb = np.stack([sepia_R, sepia_G, sepia_B], axis=-1).astype(np.uint8)

    # Convert back to BGR for OpenCV compatibility (e.g., cv2.imwrite)
    sepia_bgr = cv2.cvtColor(sepia_rgb, cv2.COLOR_RGB2BGR)

    return sepia_bgr

if __name__ == "__main__":
    output_filename = "sepia_output.png"

    print("Generating synthetic image...")
    original_image = generate_synthetic_image()

    print("Applying sepia tone effect...")
    sepia_image = apply_sepia_tone(original_image)

    # Ensure both images have the same height before concatenation
    if original_image.shape[0] != sepia_image.shape[0]:
        min_height = min(original_image.shape[0], sepia_image.shape[0])
        original_image = cv2.resize(original_image, (original_image.shape[1], min_height))
        sepia_image = cv2.resize(sepia_image, (sepia_image.shape[1], min_height))

    # Concatenate original and sepia images side-by-side
    print("Combining original and sepia images side-by-side...")
    combined_image = np.hstack((original_image, sepia_image))

    # Save the combined image to a file
    print(f"Saving output image to {output_filename}...")
    cv2.imwrite(output_filename, combined_image)

    if os.path.exists(output_filename):
        print(f"Successfully created {output_filename}")
        print("Script finished.")
    else:
        print(f"Error: Failed to save {output_filename}")