from torchvision.datasets import STL10
import torchvision.transforms as transforms

class DINOCropTransform:
    """사진 1장을 받아서 -> 글로벌 2장 + 로컬 4장(총 6장)의 리스트로 뱉어내는 미친 제면기!"""
    def __init__(self, global_size=224, local_size=96, n_local_crops=4):
        # 1. 선생님 & 학생이 같이 볼 [글로벌 크롭] 세팅 (크고 넓게 자름)
        self.global_transform = transforms.Compose([
            transforms.RandomResizedCrop(global_size, scale=(0.4, 1.0)), # 사진의 40~100% 영역을 자름
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        # 2. 학생만 혼자 보고 쩔쩔맬 [로컬 크롭] 세팅 (아주 작고 좁게 자름)
        self.local_transform = transforms.Compose([
            transforms.RandomResizedCrop(local_size, scale=(0.05, 0.4)), # 사진의 5~40% 영역만 쪼잔하게 자름!
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        self.n_local_crops = n_local_crops

    def __call__(self, image):
        # 사진 1장이 들어오면 리스트로 포장해서 뱉는다!
        crops = []
        
        # 글로벌 크롭 2장 생성
        crops.append(self.global_transform(image))
        crops.append(self.global_transform(image))
        
        # 로컬 크롭 4장(혹은 8장) 생성
        for _ in range(self.n_local_crops):
            crops.append(self.local_transform(image))
            
        return crops # 총 6장짜리 리스트 반환! (이게 아까 for문 images에 그대로 꽂힘!)
    
dino_transform = DINOCropTransform()

# Define transformations for test data (only normalization)
knn_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load training dataset
train_dataset = STL10(
    root='./data',      # Directory to store the data
    split='train',         # Specifies training data
    download=True,      # Downloads the dataset if not already present
    transform=dino_transform
)

# Load test dataset
test_dataset = STL10(
    root='./data',
    split='test',        # Specifies test data
    download=True,
    transform=dino_transform
)


knn_train_dataset = STL10(
    root='./data',      # Directory to store the data
    split='train',         # Specifies training data
    download=True,      # Downloads the dataset if not already present
    transform=knn_transform
)

# Load test dataset
knn_test_dataset = STL10(
    root='./data',
    split='test',        # Specifies test data
    download=True,
    transform=knn_transform
)