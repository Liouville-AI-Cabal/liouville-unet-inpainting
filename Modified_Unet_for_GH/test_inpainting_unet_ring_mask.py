import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
import segmentation_models_pytorch as smp
from torchvision import transforms

# --- SETUP ---
# Path to your checkpoint
model_path = "/media/cc/2T/Unet/scatterthenblockcheckpoints/checkpoint_epoch_100.pt"

# Load the model
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,
    classes=1,
    activation="sigmoid"
)

# Load the checkpoint
checkpoint = torch.load(model_path)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.cuda()
model.eval()

# 2. The prompt you used during training
prompt = "a photo of ulamsprial pattern"

# 3. Prepare an input image and mask for testing
#    We will use one of the samples from your dataset
#    Change these paths if necessary
#    Please use full paths to the images and masks
# List of image and mask pairs to process
image_paths = [
    "/media/cc/2T/100mTrainingSet/Test/patch_00209_r90.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00209_r180.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00209_r270.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00210_r90.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00210.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00212_r180.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00217_r180.png",
    "/media/cc/2T/100mTrainingSet/Test/patch_00219_r90.png"
]

mask_paths = [
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0006.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0014.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0104.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0209.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0006.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0014.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0104.png",
    "/media/cc/2T/Liouville/dataset/ulam_training_data/masks/sample_0209.png"
]

# Add this function after imports but before the model setup
def split_mask_into_quarters(mask):
    """Split a mask into quarters and return them in processing order (top-left, top-right, bottom-left, bottom-right)"""
    width, height = mask.size
    mid_w, mid_h = width // 2, height // 2
    
    quarters = []
    # Create 4 new masks, each being full image size but only having one quarter active
    for i, (y_start, y_end) in enumerate([(0, mid_h), (0, mid_h), (mid_h, height), (mid_h, height)]):
        for j, (x_start, x_end) in enumerate([(0, mid_w), (mid_w, width)]):
            quarter_mask = Image.new("1", mask.size, 0)
            # Copy the specific quarter from original mask
            region = mask.crop((x_start, y_start, x_end, y_end))
            quarter_mask.paste(region, (x_start, y_start))
            quarters.append(quarter_mask)
    
    return quarters

def split_mask_into_rings(mask):
    """Split a mask into concentric rings, from outer to inner."""
    width, height = mask.size
    center_x, center_y = width // 2, height // 2
    
    # Calculate the maximum distance from center to corner
    max_dist = np.sqrt((width/2)**2 + (height/2)**2)
    # Define ring boundaries as percentages of max_dist
    ring_boundaries = [max_dist, 0.75*max_dist, 0.5*max_dist, 0.25*max_dist, 0]
    
    rings = []
    # Create masks for each ring
    for i in range(len(ring_boundaries)-1):
        outer_radius = ring_boundaries[i]
        inner_radius = ring_boundaries[i+1]
        
        ring_mask = Image.new("1", mask.size, 0)
        draw = ImageDraw.Draw(ring_mask)
        
        # Create a numpy array for distance calculation
        y, x = np.ogrid[-center_y:height-center_y, -center_x:width-center_x]
        distances = np.sqrt(x*x + y*y)
        
        # Convert the numpy mask to PIL Image
        ring_array = ((distances <= outer_radius) & (distances > inner_radius)).astype(np.uint8) * 255
        ring_mask = Image.fromarray(ring_array.astype('uint8')).convert('1')
        
        # Apply the original mask to only keep valid areas
        ring_mask = Image.composite(ring_mask, Image.new('1', mask.size, 0), mask)
        rings.append(ring_mask)
    
    return rings

# --- INFERENCE PROCESS ---
print(f"Loading model from: {model_path}")
# Load the fine-tuned pipeline
# pipe = StableDiffusionInpaintPipeline.from_pretrained(
#     model_path,
#     torch_dtype=torch.float16
# ).to("cuda")

# Process each image-mask pair
for idx, (image_path, mask_path) in enumerate(zip(image_paths, mask_paths)):
    print(f"\nProcessing pair {idx + 1}/{len(mask_paths)}: {os.path.basename(image_path)}")
    
    # Load images in binary mode
    input_image = Image.open(image_path).convert("1")
    input_mask = Image.open(mask_path).convert("1")
    
    # Split the mask into concentric rings instead of quarters
    mask_rings = split_mask_into_rings(input_mask)
    
    # Initialize the progressive result with the original image
    progressive_result = input_image.copy()
    
    # Process each ring sequentially from outer to inner
    for ring_idx, ring_mask in enumerate(mask_rings):
        print(f"Processing ring {ring_idx + 1}/4 (outer to inner)")
        
        # Create masked image using the progressive result
        masked_image = progressive_result.copy()
        masked_image.paste((0), (0, 0), ring_mask)
        
        # Prepare input for the model
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])
        
        # Convert to tensor and add batch dimension
        input_tensor = transform(masked_image).unsqueeze(0)
        mask_tensor = transform(ring_mask).unsqueeze(0)
        
        # Create masked input
        masked_input = input_tensor * (1 - mask_tensor)
        
        # Process with model
        with torch.no_grad():
            masked_input = masked_input.cuda()
            output = model(masked_input)
        
        # Convert output to image
        output_array = output.cpu().squeeze().numpy()
        ring_result = Image.fromarray((output_array >= 0.5).astype(np.uint8) * 255)
        ring_result = ring_result.resize(input_image.size, Image.NEAREST)
        ring_result = ring_result.convert("1")
        
        # Update progressive result only in the masked area
        progressive_result.paste(ring_result, (0, 0), ring_mask)
    
    # The final result is now in progressive_result
    result_binary = progressive_result

    # Create composite result and continue with metrics calculation
    composite_result = Image.new("1", input_image.size, 0)
    composite_result.paste(input_image, (0, 0))
    composite_result.paste(result_binary, (0, 0), input_mask)
    
    # Create numpy arrays for metrics and error map
    original_array = np.array(input_image)
    result_array = np.array(result_binary)
    mask_array = np.array(input_mask)
    
    # Create error map
    error_map = Image.new("1", input_image.size, 0)
    # Mark correct predictions as white
    correct_mask = (original_array == result_array) & (mask_array > 0)
    error_map.paste((255), (0, 0), Image.fromarray(correct_mask))
    
    # Calculate metrics only for the masked region
    masked_original = original_array[mask_array > 0]
    masked_result = result_array[mask_array > 0]
    
    # Calculate confusion matrix
    cm = confusion_matrix(masked_original.flatten(), masked_result.flatten())
    
    # Calculate precision, recall, F1 for both classes (black=0, white=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        masked_original.flatten(),
        masked_result.flatten(),
        labels=[0, 1],
        zero_division=0
    )
    
    # Calculate accuracy
    accuracy = accuracy_score(masked_original.flatten(), masked_result.flatten())
    
    # Format detailed metrics text
    metrics_text = (
        f"Inpainting Performance Analysis\n"
        f"Overall Accuracy: {accuracy:.2f}%\n\n"
        f"Black Pixels (0):\n"
        f"Precision: {precision[0]:.2f}\n"
        f"Recall: {recall[0]:.2f}\n"
        f"F1-Score: {f1[0]:.2f}\n\n"
        f"White Pixels (1):\n"
        f"Precision: {precision[1]:.2f}\n"
        f"Recall: {recall[1]:.2f}\n"
        f"F1-Score: {f1[1]:.2f}\n\n"
        f"Confusion Matrix:\n"
        f"TN: {cm[0,0]} FP: {cm[0,1]}\n"
        f"FN: {cm[1,0]} TP: {cm[1,1]}"
    )
    
    # Create comparison image
    panel_width = input_image.width
    panel_height = input_image.height
    title_area_height = 40
    total_width = panel_width * 5
    total_height = panel_height + title_area_height
    
    comparison_image = Image.new("RGB", (total_width, total_height), "black")
    
    # Paste the images directly - no need for conversion
    y_offset = title_area_height
    comparison_image.paste(input_image, (0, y_offset))
    comparison_image.paste(composite_result, (panel_width, y_offset))  # Use composite_result instead of result_binary
    comparison_image.paste(error_map, (panel_width * 2, y_offset))
    comparison_image.paste(input_image, (panel_width * 3, y_offset))
    
    # Add titles and metrics
    draw = ImageDraw.Draw(comparison_image)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        title_font = ImageFont.truetype("arialbd.ttf", 24)
    except IOError:
        print("Arial font not found. Using default font.")
        font = ImageFont.load_default()
        title_font = font
    
    # Add titles
    panel_titles = ["Masked Input", "Inpainting Result", "Error Map", "Original Image"]
    for i, title in enumerate(panel_titles):
        text_position = (panel_width * i + panel_width // 2, title_area_height // 2)
        draw.text(text_position, title, font=title_font, fill="yellow", anchor="mm")
    
    # Update the drawing code (around line 138)
    draw.text((panel_width * 4 + 20, y_offset + 20), metrics_text, font=font, fill="white")
    
    # Save the result
    output_dir = "ring_mask_test"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"comparison_{os.path.basename(image_path)}")
    comparison_image.save(output_path)
    print(f"Saved comparison result as: {output_path}")

print("\nAll images processed!")
