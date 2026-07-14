

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from torchvision import transforms
from einops import rearrange, reduce, repeat
from unet_model import UNet
from PIL import Image


# Move model to the appropriate device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Recreate the UNet model with the same parameters as the trained model
unet = UNet(n_channels=3, bilinear=False, t_emb_size=128, max_time_steps=1000)

# Load the model weights
model_path = "/home/andualemwelabo.tulu/Experiment/yolov5/uadapt/unet/best_WCT.pt"  # Path to the saved model
unet.load_state_dict(torch.load(model_path))
unet.to(device)


'''
# Set the model to evaluation mode
unet.eval()

# Load and preprocess the content and style images
image_path_c = 'C:/Users/anduw/Desktop/WCT-ADIN/c_img/aachen_000027_000019_leftImg8bit.png'
# image_path_s = 'C:/Users/anduw/Desktop/Domain_Style/City/real_data/aachen_000027_000019_leftImg8bit.png'

content_image = Image.open(image_path_c)
# style_image = Image.open(image_path_s)

transform = transforms.Compose([
    transforms.Resize((1052, 1924)),
    transforms.ToTensor()
])

content_image = transform(content_image).unsqueeze(0).to(device)
# style_image = transform(style_image).unsqueeze(0).to(device)


# Perform inference
with torch.no_grad():  # Disable gradient calculation for inference

    output_image = unet(content_image, t_emb=None)

# Process the output as needed, e.g., convert to an image format
# Example:
output_image = output_image.squeeze(0).cpu()  # Remove batch dimension and move to CPU

import torchvision.transforms as transforms
from PIL import Image

# Denormalize and convert the tensor to a PIL image
transform = transforms.ToPILImage()
output_pil_image = transform(output_image)

# Display the image
output_pil_image.show()

# Or save it as a file
output_pil_image.save("output_imagesS14.png")

'''

