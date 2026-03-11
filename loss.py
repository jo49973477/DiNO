import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class DINOLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        print(cfg)
        self.student_temp = cfg.trainer.student_temp
        self.teacher_temp = cfg.trainer.teacher_temp
        self.center_momentum = cfg.trainer.center_momentum
        # 센터링을 위한 과거 평균값 (학습되는 파라미터가 아님! 그냥 기록장치)
        self.register_buffer("center", torch.zeros(1, cfg.model.out_dim))

    def forward(self, student_output, teacher_output):
        """
        student_output: 학생이 뱉은 값 (로컬 + 글로벌 크롭 모두 포함)
        teacher_output: 선생님이 뱉은 값 (오직 글로벌 크롭만 포함)
        """
        # 1. 학생: 적당히 샤프닝 (student_temp) 후 Log Softmax
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(6) # 예: 2개의 글로벌 크롭 기준으로 나눔
        
        # 2. 선생님: 멘탈 조절(센터링) + 빡센 샤프닝 (teacher_temp) 후 Softmax
        # [치명적 주의] 선생님은 절대 미분(Gradient)을 받으면 안 됨!!!
        with torch.no_grad():
            teacher_out = F.softmax((teacher_output - self.center.cuda()) / self.teacher_temp, dim=-1)
            teacher_out = teacher_out.chunk(2)

        total_loss = 0
        n_loss_terms = 0
        
        # 3. 크로스 엔트로피 채점 (Cross-Entropy)
        # 선생님이 글로벌 사진 1번을 봤을 때의 정답을, 학생이 로컬/글로벌 사진 2번을 보고 맞추게 함!
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue # 같은 사진끼리는 채점 안 함! (컨닝 방지)
                # H(t, s) = - t * log(s)
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
                
        total_loss /= n_loss_terms
        
        self.update_center(teacher_output) # 센터링 업데이트
        
        return total_loss


    @torch.no_grad()
    def update_center(self, teacher_output):
        """선생님이 한 가지 대답만 하는 치팅을 막기 위해, 과거 대답의 평균을 구함!"""
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / len(teacher_output)
        # EMA (지수 이동 평균) 방식으로 스무스하게 센터링 업데이트
        self.center = self.center.cuda() * self.center_momentum + batch_center * (1 - self.center_momentum)