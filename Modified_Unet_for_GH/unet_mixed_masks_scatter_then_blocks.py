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
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from datetime import datetime

# Initialize wandb
wandb.init(
    project="unet-image-reconstruction",
    config={
        "architecture": "Unet-ResNet34",
        "dataset": "100mTrainingSet",
        "epochs": 100,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "mask_strategy": "scattered_then_block",
    }
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ssim_module = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

def calculate_pixel_accuracy(output, target, mask, threshold=0.5):
    predicted = (output > threshold).float()
    target_binary = (target > threshold).float()

    # Focus only on masked-out pixels (i.e., where mask == 0)
    masked_region = (1 - mask).bool()

    correct = (predicted == target_binary)[masked_region].float().sum()
    total = masked_region.sum()

    return (correct / total).item() * 100 if total > 0 else 0.0


class MaskingDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_files = [f for f in os.listdir(data_dir) if f.endswith('.png')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.data_dir / self.image_files[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, image.clone()

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

dataset = MaskingDataset('/media/cc/2T/100mTrainingSet/Train', transform=transform)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,
    classes=1,
    activation="sigmoid"
).to(device)

criterion = nn.MSELoss(reduction='none')
def masked_loss(output, target, mask):
    loss = criterion(output, target)
    return (loss * (1 - mask)).mean()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def generate_scattered_mask(batch_size, height, width, mask_ratio=0.3):
    mask = torch.rand(batch_size, 1, height, width) > mask_ratio
    return mask.float().to(device)

def generate_block_mask(batch_size, height, width, block_size=64):
    mask = torch.ones((batch_size, 1, height, width), dtype=torch.float32)
    for i in range(batch_size):
        x = torch.randint(0, width - block_size, (1,))
        y = torch.randint(0, height - block_size, (1,))
        mask[i, :, y:y+block_size, x:x+block_size] = 0
    return mask.to(device)

def train_epoch(dataloader, model, optimizer, epoch, num_epochs):
    model.train()
    total_loss, total_ssim, total_accuracy = 0, 0, 0
    num_batches = len(dataloader)

    use_block_mask = epoch >= (num_epochs // 2)
    mask_type = "block" if use_block_mask else "scattered"

    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        mask = generate_block_mask(data.size(0), data.size(2), data.size(3)) if use_block_mask else                generate_scattered_mask(data.size(0), data.size(2), data.size(3))
        masked_input = data * mask

        output = model(masked_input)
        loss = masked_loss(output, target, mask)

        ssim = ssim_module(output, target)
        accuracy = calculate_pixel_accuracy(output, target, mask)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ssim += ssim.item()
        total_accuracy += accuracy

        wandb.log({
            "batch_loss": loss.item(),
            "batch_ssim": ssim.item(),
            "batch_accuracy": accuracy,
            "mask_type": mask_type,
            "batch": batch_idx + epoch * num_batches
        })

        if batch_idx % 10 == 0:
            print(f'Batch [{batch_idx}/{num_batches}], Loss: {loss.item():.4f}, '
                  f'SSIM: {ssim.item():.4f}, Accuracy: {accuracy:.2f}%, Mask: {mask_type}')

    return total_loss / num_batches, total_ssim / num_batches, total_accuracy / num_batches

num_epochs = 100
save_dir = Path('mixedblockcheckpoints')
save_dir.mkdir(exist_ok=True)

viz_dir = Path('mixed_mask_images')
viz_dir.mkdir(exist_ok=True)

def save_comparison_image(original, masked_input, output, epoch, batch_idx=0, mask_type=''):
    """
    Save a comparison image showing original, masked input, and model output
    Args:
        original: Original image (ground truth)
        masked_input: Input image with mask applied
        output: Model's output
        epoch: Current epoch number
        batch_idx: Which image in batch to visualize (default 0)
        mask_type: Type of mask used (optional)
    """
    plt.figure(figsize=(15, 5))
    
    # Get the mask (where mask == 0 is the inpainting region)
    mask = (masked_input[batch_idx, 0] != 0).cpu().numpy()
    
    # Plot original
    plt.subplot(1, 3, 1)
    plt.imshow(original[batch_idx, 0].cpu().numpy(), cmap='gray')
    plt.title('Original')
    plt.axis('off')
    
    # Plot masked input
    plt.subplot(1, 3, 2)
    plt.imshow(masked_input[batch_idx, 0].cpu().numpy(), cmap='gray')
    plt.title('Masked Input')
    plt.axis('off')
    
    # Create composite reconstruction
    composite = original[batch_idx, 0].cpu().numpy().copy()
    prediction = output[batch_idx, 0].detach().cpu().numpy()
    # Replace only the masked region with the prediction
    composite[~mask] = prediction[~mask]
    
    # Plot composite reconstruction
    plt.subplot(1, 3, 3)
    plt.imshow(composite, cmap='gray')
    plt.title('Reconstruction (masked region only)')
    plt.axis('off')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(viz_dir / f'comparison_epoch_{epoch}_{mask_type}_{timestamp}.png', 
                bbox_inches='tight', dpi=150)
    plt.close()

for epoch in range(num_epochs):
    avg_loss, avg_ssim, avg_accuracy = train_epoch(dataloader, model, optimizer, epoch, num_epochs)

    wandb.log({
        "epoch": epoch + 1,
        "epoch_loss": avg_loss,
        "epoch_ssim": avg_ssim,
        "epoch_accuracy": avg_accuracy,
    })

    print(f'Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f}, SSIM: {avg_ssim:.4f}, Accuracy: {avg_accuracy:.2f}%')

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
        
        # Add visualization code
        model.eval()
        with torch.no_grad():
            # Get a batch of data
            data_iter = iter(dataloader)
            data, target = next(data_iter)
            data, target = data.to(device), target.to(device)
            
            # Generate mask (use both types to compare)
            scattered_mask = generate_scattered_mask(data.size(0), data.size(2), data.size(3))
            block_mask = generate_block_mask(data.size(0), data.size(2), data.size(3))
            
            # Generate and save comparisons for both mask types
            for mask, mask_type in [(scattered_mask, 'scattered'), (block_mask, 'block')]:
                masked_input = data * mask
                output = model(masked_input)
                save_comparison_image(target, masked_input, output, epoch+1, mask_type=mask_type)
        
        model.train()

print("Training completed!")
wandb.finish()
