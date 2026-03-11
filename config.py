from pydantic import BaseModel, Field
import hydra
from omegaconf import DictConfig, OmegaConf


class ModelConfig(BaseModel):
    num_classes: int = Field(ge=1)
    in_dim: int = Field(ge=1, default=768)
    out_dim: int = Field(ge=1)
    hidden_dim: int = Field(ge=1, default=2048)
    bottleneck_dim: int = Field(ge=1, default=256)
    

class TrainerConfig(BaseModel):
    student_temp: float = Field(gt=0, lt=1), 
    teacher_temp: float = Field(gt=0, lt=1), 
    center_momentum: float = Field(gt=0, lt=1),
    momentum_schedule: float = Field(gt=0, lt=1),
    lr: float = Field(gt=0, lt=1)
    batch_size: int = Field(ge=1)
    epochs: int


class MainConfig(BaseModel):
    model: ModelConfig
    trainer: TrainerConfig


if __name__ == "__main__":
    # 1. Hydra 초기화 (config_path는 현재 파일 대비 상대 경로)
    with hydra.initialize(version_base=None, config_path="conf"):
        # 2. 설정을 하나로 합치기 (defaults에 정의된 파일들을 실제로 다 불러옴)
        cfg = hydra.compose(config_name="config")
        
        # 3. OmegaConf 객체를 일반 딕셔너리로 변환
        raw_config = OmegaConf.to_container(cfg, resolve=True)
        
        print(f"DEBUG: raw_config content -> {raw_config}")
        
        # 4. 이제 Pydantic 모델로 검증
        try:
            main_cfg = MainConfig(**raw_config)
            print("✅ Config validation successful!")
            print(f"main_cfg: {main_cfg}")
        except Exception as e:
            print(f"❌ Validation failed: {e}")