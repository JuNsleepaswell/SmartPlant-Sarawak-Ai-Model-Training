# =================================================================================
# app.py - A simple web interface to test the Plant Identification Model
# =================================================================================
import torch
import timm
from torchvision import transforms
from PIL import Image
import gradio as gr
import os

# --- 1. CONFIGURATION ---

# Path to your saved model file
MODEL_PATH = r"D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\output\efficientnet output\EfficientNetV2_SoftAdjustment/tf_efficientnetv2_s_2stage_final_model.pth"

# Path to your training data directory to get the class names automatically
DATASET_PATH = r"D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\plant_dataset_split_ratio"

# The name of the model architecture you used 
MODEL_NAME = "tf_efficientnetv2_s"

# The image size your model was trained on
IMG_SIZE = 384

# --- 2. SETUP ---
# Automatically determine the device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load the class names from the training folder structure
try:
    train_dir = os.path.join(DATASET_PATH, 'train')
    class_names = sorted(os.listdir(train_dir))
    num_classes = len(class_names)
    print(f"Successfully loaded {num_classes} class names.")
except FileNotFoundError:
    print(f"❌ ERROR: The directory '{train_dir}' was not found.")
    print("Please update the DATASET_PATH variable to point to your dataset directory.")
    class_names = None 

# --- 3. LOAD THE TRAINED MODEL ---
# Create the model architecture without pre-trained weights
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=num_classes)

# Load your fine-tuned weights from the .pth file
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE)))

# Move the model to the appropriate device (GPU or CPU)
model.to(DEVICE)

# Set the model to evaluation mode
model.eval()
print(f"Model '{MODEL_NAME}' loaded and set to evaluation mode on {DEVICE.upper()}.")

# --- 4. DEFINE IMAGE TRANSFORMATIONS ---
data_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# --- 5. CREATE THE PREDICTION FUNCTION---
# The function now accepts a LIST of images instead of a single image.
def predict(image_list):
    """
    Takes a LIST of (image, metadata) tuples from the Gradio Gallery,
    preprocesses them, averages their prediction probabilities, and returns
    the final top predictions.
    """
    if class_names is None:
        return {"Error": "Class names not loaded. Check server console."}

    if not image_list:
        return {"Info": "Please upload one or more images to get a prediction."}

    batch_of_images = []

    for image_tuple in image_list:
        image = image_tuple[0] 
        transformed_image = data_transforms(image).unsqueeze(0)
        batch_of_images.append(transformed_image)

    batch_tensor = torch.cat(batch_of_images, dim=0).to(DEVICE)

    with torch.no_grad():
        outputs = model(batch_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)

    mean_probabilities = torch.mean(probabilities, dim=0)
    top5_prob, top5_indices = torch.topk(mean_probabilities, 5)

    predictions = {}
    for i in range(top5_prob.size(0)):
        class_name = class_names[top5_indices[i].item()]
        confidence = top5_prob[i].item()
        predictions[class_name.replace('___', ' ').replace('_', ' ')] = confidence

    return predictions


# --- 6. LAUNCH THE GRADIO WEB INTERFACE ---
print("\nLaunching Gradio interface... Go to the URL below.")

iface = gr.Interface(
    fn=predict,
    inputs=gr.Gallery(label="Upload Plant Images (Multiple Allowed)", type="pil"),
    outputs=gr.Label(num_top_classes=5, label="Combined Predictions"),
    title="SmartPlant Sarawak - AI Identification Tool (Multi-Image)",
    description="Upload one or more photos of the same plant (e.g., different angles, different leaves) to get a combined, more accurate prediction. The AI will average its findings across all images.",
    allow_flagging="never"
)

iface.launch(share=False)