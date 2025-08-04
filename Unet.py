import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path
import segmentation_models_pytorch as smp
import wandb
from torchmetrics import StructuralSimilarityIndexMeasure

# Initialize wandb
wandb.init(
    project="unet-image-reconstruction",
    config={
        "architecture": "Unet-ResNet34",
        "dataset": "100mTrainingSet",
        "epochs": 50,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "mask_ratio": 0.3,
    }
)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize SSIM metric
ssim_module = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

# Calculate pixel accuracy
def calculate_pixel_accuracy(output, target, threshold=0.5):
    predicted = (output > threshold).float()
    target_binary = (target > threshold).float()
    correct = (predicted == target_binary).float().sum()
    total = torch.numel(target)
    return (correct / total).item() * 100

class MaskingDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_files = [f for f in os.listdir(data_dir) if f.endswith('.png')]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.data_dir / self.image_files[idx]
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        if self.transform:
            image = self.transform(image)
            
        # The original image will serve as both input (with mask) and target
        return image, image.clone()

# Define transforms
transform = transforms.Compose([
    transforms.Resize((512, 512)),  # Resize to match model's expected input
    transforms.ToTensor(),
])

# Create dataset and dataloader
dataset = MaskingDataset('/media/cc/2T/100mTrainingSet/Train', transform=transform)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

# Define U-Net model with ResNet-34 backbone
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,                  # Using grayscale images
    classes=1,                      # Output 1 channel for grayscale prediction
    activation="sigmoid"
)
model = model.to(device)

# Loss function with masking
criterion = nn.MSELoss(reduction='none')
def masked_loss(output, target, mask):
    loss = criterion(output, target)  # Element-wise loss
    loss = loss * (1 - mask)          # Apply mask (0 where masked, 1 where not)
    return loss.mean()

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Function to generate random mask
def generate_mask(batch_size, height, width, mask_ratio=0.3):
    mask = torch.rand(batch_size, 1, height, width) > mask_ratio  # 30% masked by default
    return mask.float().to(device)

# Training loop
def train_epoch(dataloader, model, optimizer):
    model.train()
    total_loss = 0
    total_ssim = 0
    total_accuracy = 0
    num_batches = len(dataloader)
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        
        # Generate mask for the batch
        mask = generate_mask(data.size(0), data.size(2), data.size(3))
        masked_input = data * mask
        
        # Forward pass
        output = model(masked_input)
        loss = masked_loss(output, target, mask)
        
        # Calculate metrics
        ssim = ssim_module(output, target)
        accuracy = calculate_pixel_accuracy(output, target, threshold=0.5)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        total_ssim += ssim.item()
        total_accuracy += accuracy
        
        # Log batch metrics to wandb
        wandb.log({
            "batch_loss": loss.item(),
            "batch_ssim": ssim.item(),
            "batch_accuracy": accuracy,
            "batch": batch_idx + epoch * num_batches
        })
        
        if batch_idx % 10 == 0:
            print(f'Batch [{batch_idx}/{num_batches}], Loss: {loss.item():.4f}, '
                  f'SSIM: {ssim.item():.4f}, Accuracy: {accuracy:.2f}%')
    
    # Calculate epoch averages
    avg_loss = total_loss / num_batches
    avg_ssim = total_ssim / num_batches
    avg_accuracy = total_accuracy / num_batches
    
    return avg_loss, avg_ssim, avg_accuracy

# Training configuration
num_epochs = 50
save_dir = Path('checkpoints')
save_dir.mkdir(exist_ok=True)

# Training loop
for epoch in range(num_epochs):
    avg_loss, avg_ssim, avg_accuracy = train_epoch(dataloader, model, optimizer)
    
    # Log epoch metrics to wandb
    wandb.log({
        "epoch": epoch + 1,
        "epoch_loss": avg_loss,
        "epoch_ssim": avg_ssim,
        "epoch_accuracy": avg_accuracy,
    })
    
    print(f'Epoch [{epoch+1}/{num_epochs}]')
    print(f'Average Loss: {avg_loss:.4f}')
    print(f'Average SSIM: {avg_ssim:.4f}')
    print(f'Average Accuracy: {avg_accuracy:.2f}%')
    
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'ssim': avg_ssim,
            'accuracy': avg_accuracy,
        }
        checkpoint_path = save_dir / f'checkpoint_epoch_{epoch+1}.pt'
        torch.save(checkpoint, checkpoint_path)
        # Log model checkpoint to wandb
        wandb.save(str(checkpoint_path))

print("Training completed!")
wandb.finish()
