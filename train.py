import os

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
import hydra
import timm
import wandb
from tqdm import tqdm

from model import *
from loss import DINOLoss
from config import MainConfig
from dataset import train_dataset, test_dataset, knn_train_dataset, knn_test_dataset

# 0. loading configuration
hydra.initialize(version_base=None, config_path="conf")
cfg = hydra.compose(config_name="config")
raw_config = OmegaConf.to_container(cfg, resolve=True)
main_cfg = MainConfig(**raw_config)

# 1. 초기 세팅 (실제로는 torchvision의 vit나 오픈소스 백본 사용)
student_backbone = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, dynamic_img_size=True)
teacher_backbone = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, dynamic_img_size=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

student = MultiCropWrapper(student_backbone, DINOHead(main_cfg.model)).to(device)
teacher = MultiCropWrapper(teacher_backbone, DINOHead(main_cfg.model)).to(device)

# [필수] 선생님은 학생과 똑같은 뇌 구조를 가지지만, 파라미터를 얼려버린다!
teacher.load_state_dict(student.state_dict())
for p in teacher.parameters():
    p.requires_grad = False

# 2. setting loss and optimizer
dino_loss = DINOLoss(main_cfg)
optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.trainer.lr)
momentum_schedule = main_cfg.trainer.momentum_schedule # 선생님의 멘탈 유지력 (초기엔 0.996, 나중엔 1에 가깝게)

# 3. loading dataloader
train_loader = DataLoader(
    dataset= train_dataset,
    batch_size= main_cfg.trainer.batch_size, # Number of samples per batch
    shuffle=True,  # Shuffle data every epoch (recommended for training)
    num_workers=0  # Use 0 for single-process data loading (adjust for performance)
)

test_loader = DataLoader(
    dataset= test_dataset,
    batch_size= main_cfg.trainer.batch_size, # Number of samples per batch
    shuffle=True,  # Shuffle data every epoch (recommended for training)
    num_workers=0  # Use 0 for single-process data loading (adjust for performance)
)

knn_train_loader = DataLoader(
    dataset= knn_train_dataset,
    batch_size= main_cfg.trainer.batch_size, # Number of samples per batch
    shuffle=False,  # Shuffle data every epoch (recommended for training)
    num_workers=0  # Use 0 for single-process data loading (adjust for performance)
)

knn_test_loader = DataLoader(
    dataset= knn_test_dataset,
    batch_size= main_cfg.trainer.batch_size, # Number of samples per batch
    shuffle=False,  # Shuffle data every epoch (recommended for training)
    num_workers=0  # Use 0 for single-process data loading (adjust for performance)
)


os.makedirs("./checkpoints", exist_ok=True)

# Before starting training, there is a loop!
wandb.init(project="DINO-STL10", name="ViT-Tiny-Experiment1")


@torch.no_grad()
def extract_features(model, dataloader):
    """K-NN 평가용 순정 엑기스 추출기 (멀티 크롭 절대 금지!!)"""
    model.eval() 
    
    features_list = []
    labels_list = []

    for images, targets in dataloader:
        # [핵심] images는 리스트가 아니라, 그냥 [Batch, 3, 224, 224] 크기의 텐서 1개여야 함!!
        images = images.to(device) 
        
        # 뼈대(ViT) 통과! (머리통 안 거치고 순정 192차원 벡터만 나옴)
        out = model(images)
        
        features_list.append(out.cpu())
        labels_list.append(targets.clone())

    # 조각난 텐서들 하나로 합체!
    features = torch.cat(features_list, dim=0) 
    labels = torch.cat(labels_list, dim=0)
    
    return features, labels



for epoch in range(cfg.trainer.epochs):
    
    student.train()
    teacher.train()
    
    train_loss_sum = 0.0
    train_pbar = tqdm(train_loader)
    
    for batch_idx, (images, _) in enumerate(train_pbar):
        # images는 Multi-crop augmentation을 거쳐 리스트 형태로 들어옴
        # 예: images = [global_crop1, global_crop2, local_crop1, local_crop2, ...]
        
        # 학생은 글로벌 + 로컬 크롭을 전부 본다
        global_crops = torch.cat(images[:2]).to(device) 
        out_global = student(global_crops)   # 결과: [2*Batch, 65536]
        
        # 2. 48x48 로컬 사진 4장끼리 묶어서 모델에 넣기!
        local_crops = torch.cat(images[2:]).to(device)
        out_local = student(local_crops)     # 결과: [4*Batch, 65536]
        
        # 3. 모델을 통과해서 나온 '65536차원 벡터'는 크기가 똑같으니까 이제 합쳐도 됨!!
        student_output = torch.cat([out_global, out_local]) 
        
        # 선생님은 원래 글로벌 2장(96x96)만 보니까 그대로 둬도 문제없음!
        with torch.no_grad():
            teacher_output = teacher(torch.cat(images[:2]).to(device))
            
        # Loss 계산 및 역전파 (오직 학생만 뇌세포가 찢어지는 고통을 겪음)
        loss = dino_loss(student_output, teacher_output)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # [DINO의 꽃] 선생님 뇌 업데이트 (EMA - 지수 이동 평균)
        # 선생님 가중치 = (0.996 * 기존 선생님) + (0.004 * 방금 똑똑해진 학생)
        with torch.no_grad():
            for param_q, param_k in zip(student.parameters(), teacher.parameters()):
                param_k.data.mul_(momentum_schedule).add_((1 - momentum_schedule) * param_q.detach().data)
                
        train_pbar.set_description(f"Epoch {epoch} | Loss: {loss.item():.4f}")
        train_loss_sum += loss.item()
        
    avg_train_loss = train_loss_sum / len(train_loader)
    
    student.eval()
    teacher.eval()
    
    val_loss_sum = 0.0
    val_pbar = tqdm(test_loader)
    
    with torch.no_grad(): 
        for val_idx, (val_images, _) in enumerate(val_pbar):
            
            val_global_crops = torch.cat(val_images[:2]).to(device)
            val_local_crops = torch.cat(val_images[2:]).to(device)
            
            val_out_global = student(val_global_crops)
            val_out_local = student(val_local_crops)
            
            val_student_out = torch.cat([val_out_global, val_out_local])
            
            val_teacher_images = torch.cat(val_images[:2]).to(device)
            val_teacher_out = teacher(val_teacher_images)
            
            v_loss = dino_loss(val_student_out, val_teacher_out)
            val_loss_sum += v_loss.item()
            
            val_pbar.set_description(f"Epoch {epoch} | Val Loss: {v_loss.item():.4f}")
            
    avg_val_loss = val_loss_sum / len(test_loader)
    
    wandb.log({
        "Train Loss": avg_train_loss,
        "Val Loss": avg_val_loss,
        "Epoch": epoch
    })
    
    print(f"==== TRAIN LOSS:: {avg_train_loss} ====")
    print(f"==== VALIDATION LOSS:: {avg_val_loss} ====")
    
    torch.save({
        'epoch': epoch,
        'student_state_dict': student.state_dict(),
        'teacher_state_dict': teacher.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_train_loss,
    }, "./checkpoints/dino_latest.pth")

    # 꼼수 2: 10 에포크마다 '학생 뇌'만 따로 박제하기 (나중에 k-NN 평가할 때 쓰기 편함!)
    if epoch % 10 == 0:
        torch.save(student.state_dict(), f"./checkpoints/student_epoch_{epoch}.pth")
        
        with torch.no_grad():
            
            train_features, train_labels = extract_features(student_backbone, knn_train_loader)
            test_features, test_labels = extract_features(student_backbone, knn_test_loader)
            
            train_features = F.normalize(train_features, dim=1)
            test_features = F.normalize(test_features, dim=1)
            
            sim_matrix = torch.mm(test_features, train_features.T)
            
            topk_sim, topk_indices = sim_matrix.topk(k=5, dim=1)
            
            knn_labels = train_labels[topk_indices]
            
            predicted_labels, _ = torch.mode(knn_labels, dim=1)
            
            correct = (predicted_labels == test_labels).sum().item()
            knn_accuracy = (correct / len(test_labels)) * 100.0
            
            wandb.log({"k-NN Accuracy": knn_accuracy, "Epoch": epoch})
            print(f"==== 🎯 K-NN ACCURACY: {knn_accuracy:.2f}% ==== ")
        
    
wandb.finish()